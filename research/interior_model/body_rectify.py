"""Body data rectification, local CPU part (plan v8 14.16): labels_v1 + the GPU job's outputs (ts_tasks_job.py) ->
labels_v2. Every rule is about what the scan shows, not a tuned number.

1. Stray fragments. A structure that is one piece in a body (each bone, each solid organ) keeps its largest connected
   piece. Its other pieces take the structure label they touch most (a sliver of L3 marked L4 joins L3); a piece that
   touches no other structure takes the brightness class of its kind (bone -> dense, organ -> lean).
2. Anatomical anchors. A skull label with no C1 in the scan is a stray (the head hangs on C1): it becomes dense.
3. Body and field of view (needs the GPU job): body = TotalSegmentator's `body` task (drops the table, wires and
   blankets); outside the scanner's field of view = unknown (255), never "outside".
4. New labels (needs the GPU job): skeletal muscle and torso fat from `tissue_types`, named muscles from
   `thigh_shoulder_muscles`, limb bones from `appendicular_bones`; a named structure from labels_v1 always wins.
This file holds steps 1-2 now; 3-4 are added once the smoke run shows the task outputs."""
import numpy as np
from scipy import ndimage as ndi

MULTI = ('thyroid_gland', 'colon', 'small_bowel', 'duodenum', 'costal_cartilages', 'pulmonary_vein', 'portal_vein_and_splenic_vein', 'kidney_cyst', 'lung_')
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
    L = L.copy(); notes = {}
    sk = L == ids['skull']
    if sk.any() and not (L == ids['vertebrae_C1']).any(): L[sk] = DENSE; notes['skull_without_C1'] = int(sk.sum())
    return L, notes
