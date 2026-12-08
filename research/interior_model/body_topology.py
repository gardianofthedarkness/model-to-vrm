"""Topology of each CT scan's body as the scanner saw it: how many separate body pieces, and how many open ends the
body's surface has where the scan's view cuts it (a single trunk cut at top and bottom = a cylinder: 1 piece, 2 ends;
a pelvis cut through both thighs = 3 ends; arms cut by the box add ends). From the cropped label volumes (1.5 mm,
read at 3 mm): body = not outside (0) and not unknown outside the view (255). An end is one connected patch of body
voxels on the volume's top or bottom face or next to its unknown field-of-view block (the volumes are cropped to
the body, so their side walls touch it without a cut).
args: <labels dir> <out json> [workers]"""
import os, sys, json, numpy as np
from scipy import ndimage as ndi

MIN_ML = 50.0; MM = 3.0

def one(a):
    d, case = a
    L = np.load(os.path.join(d, case + '.npz'))['labels'][::2, ::2, ::2]
    body = (L != 0) & (L != 255)
    lab, n = ndi.label(body, np.ones((3, 3, 3), bool)); sz = np.bincount(lab.ravel()); vml = MM ** 3 / 1000
    keep = np.flatnonzero(sz * vml >= MIN_ML); keep = keep[keep > 0]; body = np.isin(lab, keep)
    edge = np.zeros(L.shape, bool); edge[:, :, [0, -1]] = True                               # the volumes are cropped tight to the body, so its side walls are touched without a cut;
    stop = edge | ndi.binary_dilation(L == 255, iterations=1)                                  # a cut is the top / bottom face or the unknown field-of-view block
    cut = body & stop                                                                       # body voxels at the scan's limit
    cl, ne = ndi.label(cut, np.ones((3, 3, 3), bool)); cs = np.bincount(cl.ravel())[1:] * (MM / 10) ** 2   # rough area per end, cm^2 (one voxel layer)
    ends = int((cs >= 4.0).sum())                                                            # patches under 4 cm^2: a touch, not a cut
    z = np.argwhere(cut)[:, 2] if cut.any() else np.zeros(0)
    top = bool((z >= L.shape[2] - 2).any()); bot = bool((z <= 1).any())
    side = bool((cut & ndi.binary_dilation(L == 255, iterations=1) & ~edge).any())
    return case, dict(pieces=int(len(keep)), ends=ends, top_cut=top, bottom_cut=bot, side_cut=side,
                      piece_ml=sorted([round(float(sz[k] * vml)) for k in keep], reverse=True)[:6])

if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    from collections import Counter
    d, dst = sys.argv[1:3]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    cases = sorted(f[:-4] for f in os.listdir(d) if f.endswith('.npz'))
    R = {}
    with ProcessPoolExecutor(W) as ex:
        for k, (c, r) in enumerate(ex.map(one, [(d, c) for c in cases], chunksize=4), 1): R[c] = r
    kinds = Counter((r['pieces'], r['ends']) for r in R.values())
    S = dict(scans=len(R), by_pieces_and_ends={'%d piece(s), %d end(s)' % k: v for k, v in sorted(kinds.items(), key=lambda x: -x[1])},
             closed=sum(r['ends'] == 0 for r in R.values()), one_end=sum(r['ends'] == 1 for r in R.values()),
             cylinder_like=sum(r['pieces'] == 1 and r['ends'] == 2 for r in R.values()),
             top_and_bottom_cut=sum(r['top_cut'] and r['bottom_cut'] for r in R.values()), side_cut=sum(r['side_cut'] for r in R.values()))
    json.dump(dict(summary=S, scans=R), open(dst, 'w'), indent=1); print(json.dumps(S, indent=1))
