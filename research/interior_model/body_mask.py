"""E2 of plan-em-body-coordinates: windows with a hidden region, for teaching and testing completion past a cut.

A window is cut by a plane across the body's long axis (the scanner's z, the axis every CT is cut along) at a height
drawn between the window's 30th and 70th token percentile; one side is hidden. Hidden means: its shell tokens are
removed, and the cells there that are outside the body (within BAND tokens of the hidden body tokens, inside the scan's
view) are added as generation targets beside the hidden body tokens. So the model can no longer read the body's
extent from which cells it is asked to generate; it must decide body or outside from the visible part, the body
coordinates and the segment frames. The visible side keeps everything.
The added cells get the segment of their nearest hidden body token and their position in that segment's frame.
make(sc, ii, ss, c, rng, grid, nodes, outside, mean, std, bco=None, segs=None) -> (virtual scan, ii, ss, hidden mask over ii)"""
import numpy as np
from scipy.spatial import cKDTree

BAND = 3                                                   # 16 mm tokens of outside kept around the hidden body (48 mm: the skin and air next to it)

class _V:
    pass

def make(sc, ii, ss, c, rng, grid, nodes, outside, mean, std, bco=None, segs=None):
    idx = sc.idx[ii]; z = idx[:, 2]; cut = np.quantile(z, rng.uniform(0.3, 0.7)); up = rng.random() < 0.5
    hid = (z > cut) if up else (z < cut)
    if hid.sum() < 50 or (~hid).sum() < 50: return None
    sidx = sc.idx[ss]; ss2 = ss[~((sidx[:, 2] > cut) if up else (sidx[:, 2] < cut))]
    # outside cells next to the hidden body tokens, beyond the cut, inside the grid, wholly outside the body (not unknown)
    G = np.array(grid.shape[1:]) // 2; H = idx[hid]; lo = np.maximum(H.min(0) - BAND, 0); hi = np.minimum(H.max(0) + BAND + 1, G)
    box = np.zeros(hi - lo, bool); box[tuple((H - lo).T)] = True
    from scipy import ndimage as ndi
    band = ndi.binary_dilation(box, np.ones((3, 3, 3), bool), iterations=BAND)
    body = np.zeros(hi - lo, bool); B = sc.idx[np.all((sc.idx >= lo) & (sc.idx < hi), 1)]; body[tuple((B - lo).T)] = True
    cand = np.argwhere(band & ~body) + lo
    cand = cand[(cand[:, 2] > cut) if up else (cand[:, 2] < cut)]
    if len(cand):
        blk = np.stack([nodes[a * 8:(a + 1) * 8, b * 8:(b + 1) * 8, e * 8:(e + 1) * 8] for a, b, e in cand])   # (n, 8, 8, 8)
        cand = cand[(blk == outside).reshape(len(cand), -1).all(1)]
    v = _V(); v.__dict__.update(sc.__dict__)
    n0 = len(sc.idx); k = len(cand)
    if k:
        o = np.arange(2); a = cand[:, 0, None, None, None] * 2 + o[:, None, None]; b = cand[:, 1, None, None, None] * 2 + o[None, :, None]; e = cand[:, 2, None, None, None] * 2 + o[None, None, :]
        tok = grid[:, a, b, e].transpose(1, 0, 2, 3, 4).reshape(k, -1)                        # (k, 64) channel-major, as the cache's tokens
        near = cKDTree(H).query(cand)[1]; segk = sc.seg[ii][hid][near]
        cen = (cand * 8 + 3.5) * 0.2
        F = {int(r[0]): (r[1:4], r[4:13].reshape(3, 3)) for r in sc.skel}
        sp = np.array([F[s][1] @ (p - F[s][0]) if s in F else np.zeros(3) for s, p in zip(segk, cen)], np.float32)
        v.idx = np.r_[sc.idx, cand]; v.z1 = np.r_[sc.z1, ((tok - mean) / std).astype(np.float32)]
        v.cen = np.r_[sc.cen, (cand * 8 + 3.5) * 2.0 / 100.0]; v.seg = np.r_[sc.seg, segk]; v.segpos = np.r_[sc.segpos, sp]
        v.feat = np.r_[sc.feat, np.zeros((k, sc.feat.shape[1]), np.float32)]
        if getattr(sc, 'pos_b', None) is not None and bco is not None:
            pb = bco(np.where(segk >= len(segs), -1, segk), sp) / 100.0; bad = ~np.isfinite(pb).all(1)
            if bad.any(): pb[bad] = np.nanmedian(sc.pos_b[ii][hid], 0)
            v.pos_b = np.r_[sc.pos_b, pb.astype(np.float32)]
        if hasattr(sc, 'flag'): v.flag = np.r_[sc.flag, np.zeros(k, bool)]
    ii2 = np.r_[ii, np.arange(n0, n0 + k)]; hid2 = np.r_[hid, np.ones(k, bool)]
    return v, ii2, ss2, hid2
