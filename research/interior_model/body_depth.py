"""plan v9 A11: every token's depth below the skin and its nearest skin point, from the body outline only.

The outline is the scan's labelled tissue at 4 mm, its largest piece, gaps between organs closed slice by slice across
the long axis. The scan's cut faces are not skin: the body is extended past every face it touches (edge padding), so
distances see the skin only. Per token (its 16 mm cell's centre): depth = distance to the skin, foot = the nearest skin point, both in the
units of Scan.cen (100 mm). At generation the same comes from the shell, which is the outline.
usage: python body_depth.py <units dir> <out.npz> [workers]"""
import os, sys, json, numpy as np
from scipy import ndimage

MM = 4.0

def scan_depth(nodes, idx, lot, none, out_label):
    nd = nodes[::2, ::2, ::2]; NT = len(lot)
    tg = np.where(nd == none, -1, lot[np.minimum(nd.astype(np.int64), NT - 1)])
    body = (tg != out_label) & (tg >= 0)
    return outline_depth(body, idx)

def outline_depth(body, idx):
    """depth and nearest skin point per token from a 4 mm body mask on the scan grid (stride 2 of the 2 mm grid).
    Shared by the CT scans (mask from their labels) and characters such as the elf (mask from her mesh solid)."""
    lab, n = ndimage.label(body)
    if n == 0: return np.zeros(len(idx), np.float32), np.zeros((len(idx), 3), np.float32)
    body = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    LA = int(np.argmax(body.shape))
    body = np.stack([ndimage.binary_fill_holes(np.take(body, i, axis=LA)) for i in range(body.shape[LA])], LA); body = ndimage.binary_fill_holes(body)
    P = int(np.ceil(np.max(body.shape) * 0.25)); bp = np.pad(body, P, mode='edge')
    bp = ndimage.gaussian_filter(bp.astype(np.float32), 1.0) > 0.5
    ds, ni = ndimage.distance_transform_edt(bp, return_indices=True)
    c = (idx.astype(np.float64) * 8 + 3.5) / 2 + P                                   # token centre in padded 4 mm voxels
    dep = ndimage.map_coordinates(ds.astype(np.float32), c.T, order=1, mode='nearest') * MM / 100.0
    q = np.clip(np.round(c).astype(int), 0, np.array(bp.shape) - 1)
    foot = (ni[:, q[:, 0], q[:, 1], q[:, 2]].T - P) * MM / 100.0                   # units and origin of Scan.cen
    return dep.astype(np.float32), foot.astype(np.float32)

def _one(a):
    cdir, c = a
    I = json.load(open(os.path.join(cdir, 'index.json'))); NT = len(I['target_leaves'])
    lot = np.full(NT, -1, np.int64)
    for k, l in enumerate(I['leaves']): lot[l] = k
    z = np.load(os.path.join(cdir, c + '.npz'))
    if 'idx' not in z.files: return c, None, None
    d, f = scan_depth(z['nodes'], z['idx'], lot, I['none'], int(lot[I['outside']])); return c, d, f

if __name__ == '__main__':
    from multiprocessing import Pool
    cdir, out = sys.argv[1], sys.argv[2]; nw = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    cs = sorted(f[:-4] for f in os.listdir(cdir) if f.endswith('.npz'))
    R = {}
    with Pool(nw) as p:
        for i, (c, d, f) in enumerate(p.imap_unordered(_one, [(cdir, c) for c in cs])):
            if d is None: continue
            R[c + '|dep'] = d.astype(np.float16); R[c + '|foot'] = f.astype(np.float16)
            if i % 50 == 0: print(i, len(cs), c, 'depth max %.3f m' % d.max(), flush=True)
    np.savez_compressed(out, **R); print('done', len(R) // 2)
