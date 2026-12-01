"""B1 of the full-body plan (plan v8 14.16): labels_v2 -> body compartments (the classes MARROW-body generates).

Every compartment is a union of named labels; nothing is measured or tuned here. Two rules use connectivity only:
  * gas (class 4) joins what it touches: a lung (that side), the airway, or the gut (viscera). Gas touching none of them
    is room air along the skin edge if it touches the outside (-> outside), else stays "other gas" (counted).
  * Partial labels (plan 14.15): skeletal muscle with no named group in this source (class 6) stays MUSCLE_ANY, a
    set-valued target meaning "one of the muscle compartments, group not given". Calf, forearm and upper-arm-front
    muscles have no label in TotalSegmentator, so in these scans they only exist as MUSCLE_ANY.
Unknown (255) stays unknown. Breast (TotalSegmentator `breasts`, labels_v2t) is its own fat compartment per side; the
trunk teacher's muscles join their groups (erector spinae, transversospinalis, quadratus lumborum -> back; psoas -> iliopsoas).
args: <labels_v2 dir> <out dir> <case,case,... | all> [workers]"""
import os, sys, json, numpy as np
from scipy import ndimage as ndi

SIDED = lambda n, parts: {n + '_left': [p + '_left' for p in parts], n + '_right': [p + '_right' for p in parts]}
GROUPS = [   # (group, {compartment: [label names or name prefixes]})
    ('rigid', {'skull': ['skull'], 'spine': ['vertebrae_C', 'vertebrae_T', 'vertebrae_L', 'spinal_cord'],
               'rib_cage': ['rib_', 'sternum', 'costal_cartilages'], 'pelvis': ['hip_left', 'hip_right', 'sacrum', 'vertebrae_S1'],
               **SIDED('girdle', ['clavicula', 'scapula']), **SIDED('humerus', ['humerus']), **SIDED('forearm_bones', ['ulna', 'radius']),
               **SIDED('hand_bones', ['carpal', 'metacarpal', 'phalanges_hand']), **SIDED('femur', ['femur', 'patella']),
               **SIDED('shank_bones', ['tibia', 'fibula']), **SIDED('foot_bones', ['tarsal', 'metatarsal', 'phalanges_feet'])}),
    ('air', {'lung_left': ['lung_upper_lobe_left', 'lung_lower_lobe_left'],
             'lung_right': ['lung_upper_lobe_right', 'lung_middle_lobe_right', 'lung_lower_lobe_right'], 'airway': ['trachea']}),
    ('organs', {'brain': ['brain'],
                'mediastinum': ['heart', 'atrial_appendage', 'aorta', 'superior_vena_cava', 'brachiocephalic', 'pulmonary_vein', 'esophagus'],
                'viscera': ['liver', 'spleen', 'stomach', 'small_bowel', 'colon', 'duodenum', 'kidney', 'pancreas', 'gallbladder', 'adrenal',
                            'urinary_bladder', 'prostate', 'inferior_vena_cava', 'portal_vein', 'iliac_']}),
    ('muscle', {**SIDED('back_muscle', ['autochthon', 'erector_spinae', 'transversospinalis', 'quadratus_lumborum']),
                **SIDED('iliopsoas', ['iliopsoas', 'psoas_major']),
                **SIDED('gluteal', ['gluteus_maximus', 'gluteus_medius', 'gluteus_minimus']),
                **SIDED('thigh_front', ['quadriceps_femoris', 'sartorius']), **SIDED('thigh_inner', ['thigh_medial_compartment']),
                **SIDED('thigh_back', ['thigh_posterior_compartment']),
                **SIDED('shoulder_muscle', ['deltoid', 'supraspinatus', 'infraspinatus', 'subscapularis', 'teres_major', 'coracobrachial']),
                **SIDED('upper_arm_back', ['triceps_brachii']), **SIDED('trunk_wall_muscle', ['trapezius', 'pectoralis_minor', 'serratus_anterior', 'pectoralis_major',
                                                 'rectus_abdominis', 'latissimus_dorsi', 'external_oblique', 'internal_oblique']),
                'muscle_any': []}),
    ('fat', {'fat_under_skin': [], 'fat_inner': [], **SIDED('breast', ['breast'])}),
    ('rest', {'neck_soft': ['thyroid_gland', 'common_carotid_artery', 'subclavian_artery'], 'other_soft': [], 'dense_other': [], 'other_gas': []}),
]
NAMES = [n for _, g in GROUPS for n in g]; CID = {n: i + 1 for i, n in enumerate(NAMES)}; GROUP = {n: gr for gr, g in GROUPS for n in g}
CLASS_TO = {1: 'fat_under_skin', 2: 'fat_inner', 3: 'other_soft', 5: 'dense_other', 6: 'muscle_any', 4: 'other_gas'}
UNKNOWN = 255

def lut(ids):
    """labels_v2 value -> compartment id; every named label must land somewhere (asserted)"""
    t = np.zeros(256, np.uint8); t[UNKNOWN] = UNKNOWN
    for k, n in CLASS_TO.items(): t[k] = CID[n]
    for name, v in ids.items():
        hit = [c for gr, g in GROUPS for c, pre in g.items() if any(name == p or name.startswith(p) for p in pre)]
        assert len(hit) == 1, (name, hit)
        t[v] = CID[hit[0]]
    return t

def gas_join(C, L):
    """a gas piece that touches a lung, the airway or the gut joins them, voxel by voxel to the nearest of those it can
    reach (one piece of missed lung air spans both lungs); a piece touching none stays other_gas"""
    st = np.ones((3, 3, 3), bool); g = L == 4; lab, n = ndi.label(g, st)
    if n == 0: return C, {}
    order = [CID['lung_left'], CID['lung_right'], CID['airway'], CID['viscera']]
    near = ndi.binary_dilation(g, st) & ~g
    touch = np.zeros(n + 1, bool)
    nb = ndi.maximum_filter(lab, 3)[near]; touch[np.unique(nb[np.isin(C[near], order)])] = True; touch[0] = False
    out = np.zeros(n + 1, bool); out[np.unique(nb[C[near] == 0])] = True; out[0] = False
    C = C.copy(); C[g & ~touch[lab]] = CID['other_gas']
    C[g & ~touch[lab] & out[lab]] = 0                  # room air along the skin edge that the body outline took in
    j = g & touch[lab]
    if j.any():
        box = ndi.find_objects(j.astype(np.uint8))[0]; box = tuple(slice(max(0, s.start - 2), s.stop + 2) for s in box)
        Cb = C[box]; d = np.stack([ndi.distance_transform_edt(Cb != c) if (Cb == c).any() else np.full(Cb.shape, np.inf) for c in order])
        Cb[j[box]] = np.array(order, np.uint8)[d[:, j[box]].argmin(0)]
    vol = {NAMES[c - 1]: round(float((C[g] == c).sum()) * 3.375e-3, 1) for c in order + [CID['other_gas']]}
    vol['outside_air_at_skin'] = round(float((C[g] == 0).sum()) * 3.375e-3, 1)
    return C, vol

def compartments(L, ids):
    C = lut(ids)[L]
    C, gas = gas_join(C, L)
    return C, dict(gas_ml=gas)

def _one(a):
    src, dst, c = a; ids = json.load(open(os.path.join(src, 'label_ids_v2.json')))['ids']
    L = np.load(os.path.join(src, c + '.npz'))['labels']; C, note = compartments(L, ids)
    np.savez_compressed(os.path.join(dst, c + '.npz'), comp=C)
    note['ml'] = {n: round(float((C == i).sum()) * 3.375e-3, 1) for n, i in CID.items() if (C == i).any()}
    return c, note

if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    src, dst, cases = sys.argv[1:4]; W = int(sys.argv[4]) if len(sys.argv) > 4 else 1; os.makedirs(dst, exist_ok=True)
    cases = sorted(f[:-4] for f in os.listdir(src) if f.endswith('.npz')) if cases == 'all' else cases.split(',')
    with ProcessPoolExecutor(W) as ex: R = dict(ex.map(_one, [(src, dst, c) for c in cases]))
    json.dump(dict(ids=CID, groups=GROUP, unknown=UNKNOWN, set_valued={'muscle_any': [n for n in NAMES if GROUP[n] == 'muscle' and n != 'muscle_any']}),
              open(os.path.join(dst, 'compartment_ids.json'), 'w'), indent=1)
    json.dump(R, open(os.path.join(dst, 'notes.json'), 'w'), indent=1); print(len(R), 'scans')
