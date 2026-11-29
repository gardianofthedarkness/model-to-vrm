"""Body data rectification, local CPU part (plan v8 14.16): labels_v1 + the GPU job's outputs (ts_tasks_job.py) ->
labels_v2. Every rule is about what the scan shows, not a tuned number.

1. Stray fragments. A structure that is one piece in a body (each bone, each solid organ) keeps its largest connected
   piece. Its other pieces take the structure label they touch most (a sliver of L3 marked L4 joins L3); a piece that
   touches no other structure takes the brightness class of its kind (bone -> dense, organ -> lean).
2. Anatomical anchors. A skull label with no C1 and no brain against it is a stray: it becomes dense (a head-only scan
   ends above C1 but its skull holds the brain).
3. Body and field of view (needs the GPU job): body = TotalSegmentator's `body` task (drops the table, wires and
   blankets); outside the scanner's field of view = unknown (255), never "outside".
4. New labels (needs the GPU job): skeletal muscle and torso fat from `tissue_types`, named muscles from
   `thigh_shoulder_muscles`, limb bones from `appendicular_bones`; a named structure from labels_v1 always wins.
This file holds steps 1-2 now; 3-4 are added once the smoke run shows the task outputs."""
import numpy as np
from scipy import ndimage as ndi

MULTI = ('tarsal', 'metatarsal', 'phalanges', 'carpal', 'metacarpal', 'thyroid_gland', 'colon', 'small_bowel', 'duodenum', 'costal_cartilages', 'pulmonary_vein', 'portal_vein_and_splenic_vein', 'kidney_cyst', 'lung_')
ORGANS = ('liver', 'spleen', 'kidney_left', 'kidney_right', 'pancreas', 'gallbladder', 'stomach', 'heart', 'urinary_bladder', 'prostate', 'thyroid_gland', 'brain', 'esophagus', 'trachea', 'adrenal')
DENSE, LEAN = 5, 3

def one_piece_ids(ids):
    return {k: v for k, v in ids.items() if not k.startswith(MULTI)}

def clean_fragments(L, ids):
    """returns the cleaned labels and per-structure voxels moved"""
    L = L.copy(); moved = {}; st = np.ones((3, 3, 3), bool)
    boxes = ndi.find_objects(L)                       # bounding box per label value (index = value - 1)
    for name, k in one_piece_ids(ids).items():
        if k > len(boxes) or boxes[k - 1] is None: continue
        box = tuple(slice(max(0, b.start - 1), b.stop + 1) for b in boxes[k - 1]); V = L[box]
        m = V == k
        lab, n = ndi.label(m, st)
        if n < 2: continue
        sz = np.bincount(lab.ravel()); sz[0] = 0; keep = sz.argmax(); stray = (lab > 0) & (lab != keep)
        slab, sn = ndi.label(stray, st); objs = ndi.find_objects(slab)
        for i, sl in enumerate(objs, 1):
            sl = tuple(slice(max(0, q.start - 1), q.stop + 1) for q in sl); piece = slab[sl] == i
            ring = ndi.binary_dilation(piece, st) & ~piece; nb = V[sl][ring]; nb = nb[(nb >= 10) & (nb != 255) & (nb != k)]
            V[sl][piece] = np.bincount(nb).argmax() if len(nb) else (LEAN if name.startswith(ORGANS) else DENSE)
        moved[name] = int(stray.sum())
    return L, moved

def anchor_rules(L, ids):
    """a skull label is real when it sits on C1 or holds the brain (head-only scans end above C1); otherwise it is a
    stray (on the 222 labels_v1 scans with a skull and no C1: touching brain -> skull >= 227 ml, else <= 89 ml)"""
    L = L.copy(); notes = {}
    sk = L == ids['skull']
    if sk.any() and not (L == ids['vertebrae_C1']).any():
        br = L == ids['brain']
        holds = br.any() and (ndi.binary_dilation(br) & sk).any()
        if not holds: L[sk] = DENSE; notes['skull_without_C1'] = int(sk.sum())
        else: notes['skull_on_brain_no_C1'] = int(sk.sum())
    return L, notes

# ---- steps 3-4: merge with the GPU job's outputs (ts_tasks_v1) -------------------------------------------------------
MUSCLE = 6                                             # skeletal muscle with no named group (tissue_types)
APP = ['patella', 'tibia', 'fibula', 'tarsal', 'metatarsal', 'phalanges_feet', 'ulna', 'radius', 'carpal', 'metacarpal', 'phalanges_hand']
TSM = ['quadriceps_femoris_left', 'quadriceps_femoris_right', 'thigh_medial_compartment_left', 'thigh_medial_compartment_right',
       'thigh_posterior_compartment_left', 'thigh_posterior_compartment_right', 'sartorius_left', 'sartorius_right', 'deltoid',
       'supraspinatus', 'infraspinatus', 'subscapularis', 'coracobrachial', 'trapezius', 'pectoralis_minor', 'serratus_anterior',
       'teres_major', 'triceps_brachii']

def ids_v2(ids):
    """labels_v1 ids kept; 6 = unnamed skeletal muscle; limb bones and the thigh/shoulder muscles get one id per side"""
    v = dict(ids); k = 130
    for n in APP: v[n + '_left'], v[n + '_right'] = k, k + 1; k += 2
    k = 160
    for n in TSM:
        if n.endswith(('_left', '_right')): v[n] = k; k += 1
        else: v[n + '_left'], v[n + '_right'] = k, k + 1; k += 2
    assert k < 255
    return v

def side_of(L, ids):
    """per scan, from its own paired structures: the x direction that points to the patient's left, and the midline x"""
    d = []
    for n in ('hip', 'femur', 'humerus', 'kidney', 'scapula', 'clavicula', 'lung_upper_lobe', 'autochthon', 'iliopsoas', 'gluteus_maximus'):
        l, r = L == ids.get(n + '_left', -1), L == ids.get(n + '_right', -1)
        if l.sum() > 100 and r.sum() > 100: d.append(np.argwhere(l)[:, 0].mean() - np.argwhere(r)[:, 0].mean())
    sign = np.sign(np.median(d)) if d else None
    sp = np.isin(L, [v for k, v in ids.items() if k.startswith('vertebrae') or k == 'sacrum'])
    mid = np.argwhere(sp)[:, 0].mean() if sp.sum() > 100 else np.argwhere((L > 0) & (L != 255))[:, 0].mean()
    return sign, mid

def merge(L, body, fov, tissue, app, tsm, ids):
    """labels_v1 + task outputs -> labels_v2 (before fragment / anchor clean-up); returns labels and notes"""
    v2 = ids_v2(ids); out = L.copy(); notes = {}; struct = (L >= 10) & (L != 255)
    B = body > 0
    table = (L > 0) & ~B & ~struct; out[table] = 0; notes['removed_outside_body_ml'] = round(float(table.sum()) * 3.375e-3, 1)
    hole = B & (L == 0)                                # inside the body but outside labels_v1's body mask: that mask was a brightness
    out[hole] = 4                                      # cut (Otsu), so these voxels are dark = air (lungs it missed, gas); never a copied neighbour label
    notes['air_inside_body_ml'] = round(float(hole.sum()) * 3.375e-3, 1)
    free = (out > 0) & (out < 10)                       # body voxels with no named structure
    out[free & (tissue == 1)] = 1; out[free & (tissue == 2)] = 2; out[free & (tissue == 3)] = MUSCLE
    # where tissue_types is silent (tissue == 0) fat keeps labels_v1's own split (under the skin / other); setting it all
    # to "other" turned 0.2-2 L of fat under the skin into inner fat per scan (found in the B1 pictures: shoulders, legs)
    sign, mid = side_of(L, ids); notes['left_is_high_x'] = None if sign is None else bool(sign > 0)
    X = np.arange(L.shape[0])[:, None, None]
    left = (X > mid) if sign is not None and sign > 0 else (X < mid)
    free = (out > 0) & (out < 10)
    for k, n in enumerate(APP, 1):
        m = free & (app == k); out[m & left] = v2[n + '_left']; out[m & ~left] = v2[n + '_right']
    free = (out > 0) & (out < 10)
    for k, n in enumerate(TSM, 1):
        m = free & (tsm == k)
        if n.endswith(('_left', '_right')): out[m] = v2[n]
        else: out[m & left] = v2[n + '_left']; out[m & ~left] = v2[n + '_right']
    out[~fov] = 255; notes['unknown_ml'] = round(float((~fov).sum()) * 3.375e-3, 1)
    return out, notes, v2

def rectify(L, body, fov, tissue, app, tsm, ids):
    out, notes, v2 = merge(L, body, fov, tissue, app, tsm, ids)
    out, moved = clean_fragments(out, v2); out, an = anchor_rules(out, v2)
    notes['fragments_moved_ml'] = round(sum(moved.values()) * 3.375e-3, 1); notes.update(an)
    return out, notes, v2
