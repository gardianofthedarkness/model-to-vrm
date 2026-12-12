"""Whole-body first sketch (plan v9 section 4c, flag e of t3_flow_job.py): the whole scan at low resolution in one
window, then fine windows that all see the same (noised) sketch.

A sketch token stands for one block of b x b x b of today's 16 mm tokens (b = 3: 48 mm; b = 4: 64 mm). It holds 64
numbers: the mean of the block's body-token codes (content 'mean'), or the block's codes projected on 64 principal
components (content 'pca', fitted on training scans' blocks; the token holds the 64 coefficients). Either is
normalised per channel over the training scans' sketch tokens, so generating it is like generating any code.

Sketch tokens sit at the mean centre of their body tokens; they take the block's most common bone segment, its mean
segment position and mean depth below the skin. Sketch shell tokens: blocks holding shell tokens, with the mean of
those shell tokens' features.

Union scan: the fine scan's tokens followed by its sketch tokens, as one Scan-like object (`isk` marks sketch tokens),
so a window can mix fine and sketch tokens and body_flow.batch needs no other change."""
import numpy as np

class Union:
    """fine tokens 0..N-1 of a Scan, then its sketch tokens N..N+Ns-1"""
    def __init__(s, sc, sk):
        s.base = sc; s.N = len(sc.idx); s.Ns = len(sk['cen']); s.sk = sk
        s.z1 = np.concatenate([sc.z1, sk['z1']]).astype(np.float32); s.cen = np.concatenate([sc.cen, sk['cen']]).astype(np.float64)
        s.feat = np.concatenate([sc.feat, sk['feat']]).astype(np.float32); s.shell = np.concatenate([sc.shell, sk['shell']])
        s.seg = np.concatenate([sc.seg, sk['seg']]); s.segpos = np.concatenate([sc.segpos, sk['segpos']]).astype(np.float32)
        s.isk = np.r_[np.zeros(s.N, bool), np.ones(s.Ns, bool)]
        if getattr(sc, 'dep', None) is not None: s.dep = np.concatenate([sc.dep, sk['dep']]).astype(np.float32); s.kdep = sc.kdep
        for k in ('skel', 'src', 'age', 'sex', 'case', 'idx', 'flag'): setattr(s, k, getattr(sc, k, None))
        s.sk_ids = np.arange(s.N, s.N + s.Ns); s.sk_shell = s.N + np.flatnonzero(sk['shell'])

def raw_blocks(sc, b):
    """block id per fine token, the block list, and per block: mean centre, majority segment, mean segment position,
    mean depth, shell flag and mean shell features"""
    bb = sc.idx // b; key, bid = np.unique(bb, axis=0, return_inverse=True); bid = bid.ravel(); n = len(key); cnt = np.bincount(bid, minlength=n).astype(np.float64)
    mean = lambda x: np.stack([np.bincount(bid, weights=x[:, i], minlength=n) for i in range(x.shape[1])], 1) / cnt[:, None]
    nseg = int(sc.seg.max()) + 1; sc_ = np.bincount(bid * nseg + sc.seg, minlength=n * nseg).reshape(n, nseg); seg = sc_.argmax(1)
    same = seg[bid] == sc.seg; cs = np.bincount(bid, weights=same, minlength=n)
    segpos = np.stack([np.bincount(bid, weights=sc.segpos[:, i] * same, minlength=n) for i in range(3)], 1) / np.maximum(cs, 1)[:, None]
    sh = sc.shell; ns = np.bincount(bid, weights=sh, minlength=n); shell = ns > 0
    feat = np.stack([np.bincount(bid, weights=sc.feat[:, i] * sh, minlength=n) for i in range(sc.feat.shape[1])], 1) / np.maximum(ns, 1)[:, None]
    dep = np.bincount(bid, weights=sc.dep, minlength=n) / cnt if getattr(sc, 'dep', None) is not None else None
    return bid, key, dict(cen=mean(sc.cen), seg=seg, segpos=segpos.astype(np.float32), shell=shell, feat=feat.astype(np.float32), dep=dep)

def block_codes(sc, b, bid, key):
    """(n blocks, b^3, 64) normalised fine codes of each block's body tokens (zeros where the block has no body token)
    and the matching presence mask"""
    loc = sc.idx % b; lid = (loc[:, 0] * b + loc[:, 1]) * b + loc[:, 2]
    X = np.zeros((len(key), b ** 3, sc.z1.shape[1]), np.float32); M = np.zeros((len(key), b ** 3), bool); X[bid, lid] = sc.z1; M[bid, lid] = True
    return X, M, lid

class Sketcher:
    """content of sketch tokens and its way back to fine codes, fitted on training scans"""
    def __init__(s, b, content, scans, rng, nfit=20000):
        s.b, s.content = b, content; V = []; per = nfit // max(len(scans), 1) + 1      # a few blocks from every training scan
        for sc in scans:
            bid, key, _ = raw_blocks(sc, b); X, M, _ = block_codes(sc, b, bid, key); k = rng.choice(len(key), min(len(key), per), replace=False); V.append(s._raw(X[k], M[k]))
        if content == 'pca':
            A = np.concatenate([v[0] for v in V])
            s.pm = A.mean(0); _, S_, Vt = np.linalg.svd(A - s.pm, full_matrices=False); s.V = Vt[:64].astype(np.float32)
            s.kept = float((S_[:64] ** 2).sum() / (S_ ** 2).sum()); V = [((v[0] - s.pm) @ s.V.T,) for v in V]
        Z = np.concatenate([v[0] for v in V]); s.mu, s.sd = Z.mean(0).astype(np.float32), (Z.std(0) + 1e-6).astype(np.float32)
    def _raw(s, X, M):
        if s.content == 'mean': return (X.sum(1) / np.maximum(M.sum(1), 1)[:, None],)
        Xf = X.copy(); Xf[~M] = 0.0; return (Xf.reshape(len(X), -1),)            # pca: absent tokens are zeros (the codes' mean)
    def tokens(s, sc):
        """the scan's sketch tokens (dict of arrays, z1 normalised) and the block id of every fine token"""
        bid, key, sk = raw_blocks(sc, s.b); X, M, lid = block_codes(sc, s.b, bid, key); z = s._raw(X, M)[0]
        if s.content == 'pca': z = (z - s.pm) @ s.V.T
        sk['z1'] = ((z - s.mu) / s.sd).astype(np.float32); sk['bid'] = bid; sk['lid'] = lid; return sk
    def expand(s, zs, sk):
        """normalised sketch content (Ns, 64) -> normalised fine codes (N, 64) of the scan's body tokens"""
        z = zs * s.sd + s.mu
        if s.content == 'mean': return z[sk['bid']].astype(np.float32)
        x = (z @ s.V + s.pm).reshape(len(z), s.b ** 3, -1); return x[sk['bid'], sk['lid']].astype(np.float32)

def sketch_window(u, W, rng, full=False, drop=False):
    """all sketch tokens of the scan with the sketch shell (thinned at random past W), centred on the scan.
    full (plan v9 4g, flag F): every fine 16 mm shell token of the scan instead of the 48 mm block averages.
    drop (flag G): no shell at all (shell dropout for guidance)"""
    sh = np.zeros(0, np.int64) if drop else np.flatnonzero(u.base.shell) if full else u.sk_shell
    if u.Ns + len(sh) > W: sh = np.sort(rng.choice(sh, max(W - u.Ns, 0), replace=False))
    return u.sk_ids, sh, u.cen[u.sk_ids].mean(0)

def fill_window(u, W, rng, centre=None):
    """W fine tokens around a fine token with their fine shell, plus every sketch token of the scan as context.
    Returns (interior tokens, shell tokens, centre, number of fine tokens)"""
    sc = u.base; c = sc.cen[rng.integers(u.N) if centre is None else centre]; d = np.linalg.norm(sc.cen - c, axis=1)
    win = np.argsort(d, kind='stable')[:W]; r = d[win[-1]]; sh = np.flatnonzero(sc.shell & (d <= r))
    return np.concatenate([win, u.sk_ids]), sh, c, len(win)
