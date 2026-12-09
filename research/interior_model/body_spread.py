"""Spread-out generation (A7 of docs/interior-model-plan-v9.md, section 4b): far-apart anchors first, then the tokens
between them, every window tied to the same anchors instead of to the window before it.

Anchors: blocks of 2 tokens per side (check M2: a lone token decodes worse than a small block), their corners spread
over the body's tokens by farthest-point sampling. Two more kinds of training window beside the plain one:
  anchor pass   the anchor tokens of the whole scan at one noise level, with the scan's shell and skeleton
  fill window   a plain window whose anchor tokens are clean, the rest at one noise level, plus anchors from beyond the
                window as clean context
At generation: one anchor pass for the scan, then fill windows that cover it, each token taken from the window whose
centre is nearest. Token budget of every pass: W, as for a plain window."""
import numpy as np

FRAC = (1 / 64, 1 / 8)                                # share of a scan's tokens that are anchors: every 4th to every 2nd cell per axis (section 4b)
OFF = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])
NB6 = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])

def find(sc, idx):
    """token number of each grid cell idx (n, 3), -1 where the scan has no body token"""
    if not hasattr(sc, '_key'):
        M = int(sc.idx.max()) + 3; k = (sc.idx[:, 0] * M + sc.idx[:, 1]) * M + sc.idx[:, 2]; o = np.argsort(k); sc._key = (M, k[o], o)
    M, ks, o = sc._key; ok = (idx >= 0).all(1) & (idx < M).all(1); q = (idx[:, 0] * M + idx[:, 1]) * M + idx[:, 2]
    p = np.searchsorted(ks, q).clip(0, len(ks) - 1); return np.where(ok & (ks[p] == q), o[p], -1)

def fps(P, n, start):
    """n points of P, each the farthest from those already chosen"""
    d = np.linalg.norm(P - P[start], axis=1); out = [int(start)]
    for _ in range(n - 1):
        j = int(d.argmax()); out.append(j); d = np.minimum(d, np.linalg.norm(P - P[j], axis=1))
    return np.array(out)

def anchors(sc, frac, start, cap):
    """anchor tokens: about frac of the scan's tokens (at most cap), in blocks of 2 per side spread evenly"""
    n = max(1, int(min(frac * len(sc.idx), cap)) // 8); c = fps(sc.cen, n, start)
    t = find(sc, (sc.idx[c][:, None] + OFF[None]).reshape(-1, 3)); return np.unique(t[t >= 0])

def draw_frac(rng): return float(np.exp(rng.uniform(np.log(FRAC[0]), np.log(FRAC[1]))))

def middle(sc): return int(np.argmin(np.linalg.norm(sc.cen - sc.cen.mean(0), axis=1)))

def anchor_pass(sc, W, rng, A):
    """(interior tokens, shell tokens, centre) of the anchor pass: the shell of the whole scan, thinned at random when
    anchors and shell together exceed W"""
    sh = np.flatnonzero(sc.shell)
    if len(A) + len(sh) > W: sh = np.sort(rng.choice(sh, max(W - len(A), 0), replace=False))
    return A, sh, sc.cen[middle(sc)]

def fill(sc, W, rng, A, centre=None, nfar=None):
    """a window around a token with up to nfar anchors from beyond it (nearest first; drawn at random when None), W
    tokens in all. Returns (interior tokens, shell tokens, centre, anchor flag per interior token, tokens of the window
    itself)"""
    c = sc.cen[rng.integers(len(sc.cen)) if centre is None else centre]; d = np.linalg.norm(sc.cen - c, axis=1); order = np.argsort(d, kind='stable')
    isA = np.zeros(len(sc.idx), bool); isA[A] = True; Ad = A[np.argsort(d[A], kind='stable')]
    if nfar is None: nfar = int(rng.integers(0, min(len(A), W // 2) + 1))
    for _ in range(2):                                # the window grows back when fewer anchors lie beyond it than asked for
        win = order[:W - nfar]; inw = np.zeros(len(sc.idx), bool); inw[win] = True; far = Ad[~inw[Ad]][:nfar]; nfar = len(far)
    ii = np.concatenate([win, far]); r = d[win[-1]]
    return ii, np.flatnonzero(sc.shell & (d <= r)), c, isA[ii], len(win)

def cover(sc, W, rng, A, nfar):
    """fill windows covering every token: each new centre is the uncovered token farthest from the centres so far.
    Returns the windows (as fill) and, per token, the window whose centre is nearest among those holding it"""
    N = len(sc.idx); cov = np.zeros(N, bool); wins = []; dmin = np.full(N, np.inf); own = np.full(N, -1); best = np.full(N, np.inf); c = middle(sc)
    while True:
        w = fill(sc, W, rng, A, centre=c, nfar=nfar); wins.append(w); near = w[0][:w[4]]; d = np.linalg.norm(sc.cen - w[2], axis=1)
        b = d[near] < best[near]; own[near[b]] = len(wins) - 1; best[near[b]] = d[near][b]; cov[near] = True; dmin = np.minimum(dmin, d)
        if cov.all(): return wins, own
        c = int(np.argmax(np.where(cov, -1.0, dmin)))

def seams(sc, own):
    """tokens with a face neighbour that another window produced"""
    s = np.zeros(len(own), bool)
    for e in NB6:
        j = find(sc, sc.idx + e); s |= (j >= 0) & (own[np.maximum(j, 0)] != own)
    return s

def rings(sc):
    """depth of every token in token steps from the shell (shell tokens 0), by breadth-first search over face neighbours"""
    dep = np.full(len(sc.idx), -1); fr = np.flatnonzero(sc.shell); dep[fr] = 0; k = 0
    nb = [find(sc, sc.idx + e) for e in NB6]
    while len(fr):
        k += 1; nx = np.unique(np.concatenate([n[fr] for n in nb])); nx = nx[(nx >= 0)]; nx = nx[dep[nx] < 0]; dep[nx] = k; fr = nx
    dep[dep < 0] = k; return dep

def ring_windows(sc, W, rng, A, nfar, ring, todo):
    """fill windows whose centres cover the tokens of one ring still to do: each new centre is the uncovered ring token
    farthest from the centres so far"""
    tgt = np.flatnonzero((ring) & todo); cov = np.zeros(len(sc.idx), bool); dmin = np.full(len(sc.idx), np.inf); out = []
    if not len(tgt): return out
    c = int(tgt[0])
    while True:
        w = fill(sc, W, rng, A, centre=c, nfar=nfar); out.append(w); cov[w[0][:w[4]]] = True; dmin = np.minimum(dmin, np.linalg.norm(sc.cen - w[2], axis=1))
        left = tgt[~cov[tgt]]
        if not len(left): return out
        c = int(left[np.argmax(dmin[left])])
