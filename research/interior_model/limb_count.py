"""C4 step 1 of plan-body-compartments: which limb parts each training scan holds.

From each scan's own labels (labels_v2 cropped form, 1.5 mm; read at 3 mm): for femur and humerus per side, the
bone's length, whether its far end (away from the trunk) meets the scan's edge or its unknown field-of-view block
(cut), and how far the body continues past the far end (cm) among the body voxels whose nearest labelled bone is this
one. Shin, foot, forearm and hand bones have no labels yet, so their tissue lands here: body past the knee or elbow.
Reported, not thresholded: the summary gives counts at several lengths so the go/no-go per part is read off the data.
args: <labels dir> <out json> [workers]"""
import os, sys, json, numpy as np
from scipy import ndimage as ndi

LIMBS = ('femur_left', 'femur_right', 'humerus_left', 'humerus_right')
BONE_WORDS = ('femur', 'humerus', 'hip_', 'sacrum', 'vertebrae', 'rib_', 'scapula', 'clavicula', 'skull', 'sternum', 'costal_cartilages')
MM = 3.0                                                                                  # 1.5 mm labels read every second voxel

def one(a):
    d, case = a; ids = json.load(open(os.path.join(d, 'label_ids_v2.json')))['ids']
    L = np.load(os.path.join(d, case + '.npz'))['labels'][::2, ::2, ::2]
    body = (L != 0) & (L != 255)
    bone_ids = [v for k, v in ids.items() if any(w in k for w in BONE_WORDS)]
    bones = np.isin(L, bone_ids)
    if bones.sum() == 0: return case, dict(limbs={})
    _, near = ndi.distance_transform_edt(~bones, return_indices=True)                  # nearest labelled bone voxel
    nb = L[tuple(near)]                                                                # its label, per voxel
    trunk = np.isin(L, [v for k, v in ids.items() if any(w in k for w in ('vertebrae', 'sacrum', 'rib_', 'sternum'))])
    TC = np.argwhere(trunk).mean(0) if trunk.any() else np.argwhere(body).mean(0)
    edge = np.zeros(L.shape, bool); edge[[0, -1]] = True; edge[:, [0, -1]] = True; edge[:, :, [0, -1]] = True
    stop = ndi.binary_dilation(edge | (L == 255), iterations=1)
    out = {}
    for s in LIMBS:
        b = L == ids[s]
        if b.sum() * MM ** 3 < 5000: continue                                          # under 5 ml: a sliver at the scan's edge
        P = np.argwhere(b).astype(np.float32); c = P.mean(0)
        ax = np.linalg.svd(P - c, full_matrices=False)[2][0]
        if (c - TC) @ ax < 0: ax = -ax                                                  # pointing away from the trunk
        t = (P - c) @ ax; far = np.quantile(t, 0.995)
        far_vox = P[t > np.quantile(t, 0.9)].astype(int)
        cut = bool(stop[tuple(far_vox.T)].any())
        Q = np.argwhere(body & (nb == ids[s])).astype(np.float32); tq = (Q - c) @ ax
        beyond = float(max(0.0, np.quantile(tq, 0.995) - far)) * MM / 10 if len(tq) else 0.0
        out[s] = dict(bone_cm=round(float(far - np.quantile(t, 0.005)) * MM / 10, 1), beyond_cm=round(beyond, 1), bone_cut=cut,
                      up=round(float(ax[2]), 2))
    return case, dict(limbs=out)

if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    d, dst = sys.argv[1:3]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    cases = sorted(f[:-4] for f in os.listdir(d) if f.endswith('.npz'))
    R = {}
    with ProcessPoolExecutor(W) as ex:
        for k, (c, r) in enumerate(ex.map(one, [(d, c) for c in cases], chunksize=4), 1):
            R[c] = r
            if k % 200 == 0: print(k, flush=True)
    S = {}
    for part in LIMBS:
        have = [r['limbs'][part] for r in R.values() if part in r['limbs']]
        b = np.array([h['beyond_cm'] for h in have if not h['bone_cut']])
        S[part] = dict(scans_with_bone=len(have), far_end_in_view=int(len(b)),
                       past_far_end_cm_at_least={str(x): int((b >= x).sum()) for x in (2, 5, 10, 20, 30, 50)},
                       past_far_end_cm_quantiles=np.quantile(b, [.5, .9, .99]).round(1).tolist() if len(b) else [],
                       bone_cm_median=float(np.median([h['bone_cm'] for h in have])) if have else 0)
    json.dump(dict(summary=S, scans=R), open(dst, 'w'), indent=1); print(json.dumps(S, indent=1))
