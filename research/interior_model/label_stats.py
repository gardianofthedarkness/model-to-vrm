"""H0 data statistics per label over a labels folder (no CT needed): volume, scans present, contact with every other
label (shared face area, mm^2), co-occurrence, side centroid. Used by label_tree.py to place labels the ontology lacks
and to check the tree against the data. args: <labels dir> <out json> [workers] [max scans]"""
import os, sys, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
def one(p):
    L = np.load(p)['labels']; n = np.bincount(L.ravel(), minlength=256)
    pairs = {}
    for ax in range(3):
        a = np.moveaxis(L, ax, 0); u, v = a[:-1].ravel(), a[1:].ravel(); m = u != v
        k = np.minimum(u[m], v[m]).astype(np.int32) * 256 + np.maximum(u[m], v[m])
        c = np.bincount(k, minlength=65536)
        for i in np.nonzero(c)[0]: pairs[int(i)] = pairs.get(int(i), 0) + int(c[i])
    return {int(i): int(n[i]) for i in np.nonzero(n)[0]}, pairs
if __name__ == '__main__':
    src, out = sys.argv[1:3]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 4; M = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    fs = sorted(os.path.join(src, f) for f in os.listdir(src) if f.endswith('.npz'))
    if M: fs = fs[::max(1, len(fs) // M)]
    vol = np.zeros(256); present = np.zeros(256); contact = np.zeros((256, 256)); co = np.zeros((256, 256))
    with ProcessPoolExecutor(W) as ex:
        for n, pairs in ex.map(one, fs, chunksize=4):
            idx = np.array(list(n)); vol[idx] += list(n.values()); present[idx] += 1; co[np.ix_(idx, idx)] += 1
            for k, c in pairs.items(): a, b = divmod(k, 256); contact[a, b] += c; contact[b, a] += c
    json.dump(dict(scans=len(fs), voxel_mm=1.5, volume_ml=(vol * 3.375e-3).round(1).tolist(), present=present.tolist(),
                   contact_mm2=(contact * 2.25).round(0).tolist(), cooccur=co.tolist()), open(out, 'w'))
    print(len(fs), 'scans')
