"""C3 of plan-body-compartments: hair and loose cloth laid over a cached body scan (body_cache form, 2 mm grid).

A cover is extra shell outside the skin. The labels never change: a covered voxel's target stays 'outside', so the
generator learns that hair and cloth hold no tissue. Everything is placed relative to the scan's own body and bone
segments, with gravity along -z (the scans are RAS: +z up, -y the back):
  layer   an offset shell around the body near some segments: distance from the skin in (gap, gap + thickness]
  drape   an anchor layer that falls: every anchor voxel extended straight down by a length, kept a gap off the body
          (hair down the back lies on the back; a skirt hangs around the legs). With no gap the air between drape and
          body is cover too (an image-to-3D mesh fuses a skirt and the legs into one solid).
Kinds: hair cap, long hair (back part of the cap, draped), tails (a blob on the back of the cap, draped), tight layer,
sleeves, trouser legs, skirt (a band between waist and hips, draped), cape (back of the shoulders, draped), panels
(patches of that band, draped).
Sizes from measurement (cover_measure.json, the elf's own hair and loose cloth): thickness from her cover's thickness
at its outer surface; gap from the air between her cover and her body, column by column (77% none). Lengths and band
heights from the scan's own extent. Choices without data behind them (listed in docs/hardcoded-numbers.md): the cover's target volume
even between none and the elf's ratio, two tries per kind, each trunk segment in a tight layer with probability 1/2, 1-3 panels of 5-25% of the grid's width,
the back part of the cap = behind the body's middle +- a quarter of its depth, the band 5 voxels high.
Nothing is placed outside the scanner's view: the grid is extended by `pad` tokens per side (from the measured reach),
and an extension voxel is outside only where the scan's box face beside it is outside.
`copy_tokens` gives the covered copy's tokens: body_cache.tokens' features plus one hint number, the share of the
cell's outer surface that is cover (what a character's loose-part mask gives at inference)."""
import numpy as np
from scipy import ndimage as ndi
try:
    import edt as _edt
    import os as _os
    def dist(m): return _edt.edt(np.ascontiguousarray(m), anisotropy=(2.0, 2.0, 2.0), parallel=int(_os.environ.get("EDT_PAR", "4"))).astype(np.float32)
except ImportError:
    def dist(m): return ndi.distance_transform_edt(m, sampling=2.0).astype(np.float32)

F = 8; MM = 2.0

def extend(P, O, N, pad):
    """P (2 mm node grid) padded by pad[a] = (lo, hi) tokens per axis; extension = outside only beside outside face voxels"""
    w = [(int(a) * F, int(b) * F) for a, b in pad]
    Q = np.pad(P, w, mode='edge')
    ext = np.ones(Q.shape, bool); ext[tuple(slice(a, a + n) for (a, _), n in zip(w, P.shape))] = False
    Q[ext & (Q != O)] = N
    return Q

def masks(Q, O, N):
    """body = not outside and not unknown outside the view (an unknown block touching the box, as body_cache.body_masks)"""
    unk = Q == N; lab, n = ndi.label(unk)
    edge = set(np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))) - {0}
    fov = np.isin(lab, list(edge)); body = (Q != O) & ~fov
    return body, ~unk

class Body:
    """what every cover kind needs from one (extended) scan"""
    def __init__(s, P, O, N, pad, idx, seg, segs):
        """P: the cached node grid; pad: extension in tokens per axis (lo, hi); idx: cached token cells (unshifted)"""
        w = [(int(a) * F, int(b) * F) for a, b in pad]; s.pad = np.array(pad)
        s.Q = Q = extend(P, O, N, pad); s.body = np.pad(masks(P, O, N)[0], w)                # body as the cache defined it
        s.known = Q != N; s.free = Q == O; idx = idx.astype(np.int64) + s.pad[:, 0]; s.idx = idx
        s.segs = segs; s.nseg = len(segs); s.d = dist(~s.body)                             # mm from the body
        G = [n // F for n in Q.shape]; S = np.full(G, s.nseg, np.int16); S[tuple(idx.T)] = np.where(seg < 0, s.nseg, seg)
        _, ind = ndi.distance_transform_edt(S == s.nseg, return_indices=True)               # 16 mm cells: segment of the nearest body token
        S = S[tuple(ind)]; s.near = np.repeat(np.repeat(np.repeat(S, F, 0), F, 1), F, 2)
        zb = np.flatnonzero(s.body.any((0, 1))); s.z0, s.z1 = (int(zb[0]), int(zb[-1])) if len(zb) else (0, Q.shape[2] - 1)
        ys = np.flatnonzero(s.body.any((0, 2))); s.ymid, s.ydepth = ((ys[0] + ys[-1]) / 2, ys[-1] - ys[0]) if len(ys) else (Q.shape[1] / 2, 0)
        s.present = {n for k, n in enumerate(segs) if (S == k).any() and (seg == k).any()}
    def region(s, names):
        lut = np.zeros(s.nseg + 1, bool); lut[[s.segs.index(n) for n in names if n in s.segs]] = True; return lut[s.near]
    def has(s, names): return bool(set(names) & s.present)
    def zrange(s, names):
        z = np.flatnonzero((s.region(names) & s.body).any((0, 1))); return (int(z[0]), int(z[-1])) if len(z) else (s.z0, s.z1)
    def layer(s, names, gap, thick, zlo=None, zhi=None):
        m = (s.d > gap) & (s.d <= gap + thick) & s.free
        if zlo is not None: m[:, :, :max(int(zlo), 0)] = False
        if zhi is not None: m[:, :, int(zhi) + 1:] = False
        return m & s.region(names)
    def drape(s, anchor, length_vox, gap):
        """anchor voxels extended straight down by length_vox, kept gap mm off the body; gap 0: enclosed air too"""
        if not anchor.any() or length_vox <= 0: return anchor
        out = np.zeros_like(anchor); last = np.full(anchor.shape[:2], -10 ** 6, np.int64)
        for z in range(int(np.flatnonzero(anchor.any((0, 1)))[-1]), -1, -1):
            last[anchor[:, :, z]] = z; out[:, :, z] = (last >= z) & (last - z <= length_vox)    # only below an anchor voxel
        out &= s.free & (s.d > gap)
        if gap == 0:
            for z in np.flatnonzero(out.any((0, 1))): out[:, :, z] = ndi.binary_fill_holes(out[:, :, z] | s.body[:, :, z]) & s.free[:, :, z]
        return out

def cover_kinds(B):
    """kinds this scan can carry (its segments present)"""
    k = []
    if B.has(['head']): k += ['cap', 'long_hair', 'tails']
    if B.has(['thorax', 'lumbar', 'pelvis']): k += ['tight']
    if B.has(['humerus_left', 'humerus_right']): k += ['sleeves']
    if B.has(['femur_left', 'femur_right']): k += ['trousers']
    if B.has(['pelvis', 'lumbar']): k += ['skirt', 'panels']
    if B.has(['girdle_left', 'girdle_right']) or B.has(['thorax']): k += ['cape']
    return k

def make_cover(B, kind, rng, M):
    """one cover of a kind; M: cover_measure.json (thickness_mm_q, gap_mm_q: deciles)"""
    draw = lambda q: float(np.interp(rng.random(), np.linspace(0, 1, len(q)), q))
    Gp = lambda: draw(M['gap_mm_q'])                                                        # air between cover and body
    T = lambda gap=0.0: max(draw(M['thickness_mm_q']) - gap, MM)                             # measured: reach of the outer surface from the body
    back = lambda m: m & (np.arange(B.Q.shape[1]) < B.ymid + rng.uniform(-0.25, 0.25) * B.ydepth)[None, :, None]
    if kind in ('cap', 'long_hair', 'tails'):
        h0, h1 = B.zrange(['head']); cut = int(h1 - rng.random() * (h1 - h0)); cap = B.layer(['head', 'neck'], 0.0, T(), zlo=cut)
        if kind == 'cap': return cap
        a = back(cap)
        if kind == 'tails':
            pts = np.argwhere(a)
            if not len(pts): return cap
            g = np.zeros(a.shape, bool); g[tuple(pts[rng.integers(len(pts))])] = True
            a = ndi.binary_dilation(g, iterations=int(np.ceil(T() / MM))) & B.free
        g = Gp(); return cap | B.drape(a, int(rng.random() * (cut - B.z0)), g)
    if kind == 'tight':
        names = [n for n in ('thorax', 'lumbar', 'pelvis', 'femur_left', 'femur_right', 'girdle_left', 'girdle_right') if rng.random() < 0.5] or ['pelvis', 'lumbar']
        return B.layer(names, 0.0, MM)
    if kind in ('sleeves', 'trousers'):
        names = ['humerus_left', 'humerus_right'] if kind == 'sleeves' else ['femur_left', 'femur_right']
        gap = Gp(); return B.layer(names, gap, T(gap))
    if kind in ('skirt', 'panels'):
        p0, p1 = B.zrange(['pelvis', 'lumbar']); zb = int(p0 + rng.random() * (p1 - p0))
        band = B.layer(['pelvis', 'lumbar', 'femur_left', 'femur_right'], 0.0, T(), zlo=zb - 2, zhi=zb + 2)
        if kind == 'panels':
            pts = np.argwhere(band)
            if not len(pts): return band
            keep = np.zeros(band.shape, bool)
            for _ in range(1 + rng.integers(3)):
                c = pts[rng.integers(len(pts))]; r = int(rng.uniform(0.05, 0.25) * B.Q.shape[0])
                keep[max(c[0] - r, 0):c[0] + r, max(c[1] - r, 0):c[1] + r] = True
            band &= keep
        return band | B.drape(band, int(rng.random() * (zb - B.z0)), Gp())
    if kind == 'cape':
        g0, g1 = B.zrange(['girdle_left', 'girdle_right', 'thorax'])
        top = back(B.layer(['girdle_left', 'girdle_right', 'thorax', 'neck'], 0.0, T(), zlo=int(g1 - 0.3 * (g1 - g0))))
        return top | B.drape(top, int(rng.random() * (g1 - B.z0)), Gp())
    raise ValueError(kind)

def random_cover(B, rng, M):
    """kinds added one by one (random kind, fresh sizes each time; hair and a skirt, say) until the cover reaches a
    target volume drawn evenly between none and the measured cover volume per body volume (M['cover_per_body'], the
    elf's); a kind that would pass that measured ratio is left out. At most two tries per kind the scan can carry."""
    ks = cover_kinds(B)
    if not ks: return np.zeros(B.Q.shape, bool), []
    nb = B.body.sum(); cap = M['cover_per_body'] * nb; target = rng.random() * cap
    m = np.zeros(B.Q.shape, bool); pick = []
    for _ in range(2 * len(ks)):
        k = str(ks[rng.integers(len(ks))]); t = m | (make_cover(B, k, rng, M) & B.free)
        if t.sum() <= cap: m = t; pick.append(k)
        if m.sum() >= target: break
    return m, pick                                                                         # may be empty: nothing fitted

def copy_tokens(B, cover, old_feat):
    """the copy's tokens: the cached ones (B.idx) plus every cell holding cover. Features as body_cache.tokens (skin
    distance pooled 4^3, share known) plus the hint, the share of the cell's outer surface that is cover. A cached
    token more than one cell from any cover cell keeps its cached features exactly (the units cache's token set comes
    from the leaf labels, which the unit nodes do not fully reproduce); the rest are recomputed on body + cover."""
    sh = B.body | cover; G = [n // F for n in B.Q.shape]
    blk = lambda A: A.reshape(G[0], F, G[1], F, G[2], F).transpose(0, 2, 4, 1, 3, 5)
    cc = blk(cover).reshape(*G, -1).any(-1); occ = cc.copy(); occ[tuple(B.idx.T)] = True; tok = np.argwhere(occ)
    near = ndi.binary_dilation(cc, np.ones((3, 3, 3), bool))[tuple(tok.T)]
    feat = np.zeros((len(tok), old_feat.shape[1] + 1), np.float32); pos = np.full(G, -1, np.int64); pos[tuple(B.idx.T)] = np.arange(len(B.idx))
    j = pos[tuple(tok.T)]; keep = (j >= 0) & ~near; feat[keep, :-1] = old_feat[j[keep]]
    r = ~keep
    if r.any():
        D = (dist(sh) - dist(~sh)) / 10.0; p = F // 4; t = tok[r]
        Dp = blk(D).reshape(*G, 4, p, 4, p, 4, p).mean((4, 6, 8))[tuple(t.T)].reshape(len(t), -1)
        kn = blk(B.known.astype(np.float32)).reshape(*G, -1).mean(-1)[tuple(t.T)]
        surf = sh & ndi.binary_dilation(~sh & B.known)
        hint = (blk(surf & cover).reshape(*G, -1).sum(-1) / np.maximum(blk(surf).reshape(*G, -1).sum(-1), 1))[tuple(t.T)]
        feat[r] = np.c_[Dp, kn, hint]
    shell = ~ndi.minimum_filter(occ, size=3, mode='constant', cval=0)[tuple(tok.T)]
    return tok, feat.astype(np.float16), shell

def token_segments(tok, old_idx, old_seg, skel):
    """segment and frame coordinates per token: the nearest old token's segment (itself where it exists), coordinates
    in that segment's frame (skel rows: id, origin cm, 3 axes, on the same grid as tok), as body_cache.skeleton"""
    from scipy.spatial import cKDTree
    _, j = cKDTree(old_idx).query(tok); seg = old_seg[j].astype(np.int64)
    cen = (tok * F + (F - 1) / 2.0) * MM; segpos = np.zeros((len(tok), 3), np.float32)
    for r in skel:
        k = int(r[0]); o = r[1:4] * 10.0; A = r[4:13].reshape(3, 3); m = seg == k
        segpos[m] = (cen[m] - o) @ A.T / 10.0
    return seg.astype(np.int8), segpos.astype(np.float16)

def covered_copy(B, z, rng, M):
    """one covered copy of a cached scan z (body_cache fields), on B's extended grid: the copy's token fields (idx,
    feat with the hint, shell, seg, segpos, skel moved to the extended grid), the cover mask and the kinds"""
    cover, kinds = random_cover(B, rng, M)
    tok, feat, shell = copy_tokens(B, cover, z['feat'].astype(np.float32))
    skel = z['skel'].astype(np.float32).copy()
    if len(skel): skel[:, 1:4] += B.pad[:, 0] * F * MM / 10.0
    seg, segpos = token_segments(tok, B.idx, z['seg'], skel)
    old = set(map(tuple, B.idx)); assert old <= set(map(tuple, tok)), 'a cached token went missing'
    return dict(idx=tok.astype(np.int16), feat=feat, shell=shell, seg=seg, segpos=segpos, skel=skel, pad=B.pad.astype(np.int16)), cover, kinds
