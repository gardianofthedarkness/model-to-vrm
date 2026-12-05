"""Derived muscle shape (no simulation), for any muscle mesh: r3_muscle_cage.py's maths as a reusable piece.
  M = MuscleShape(P, pen)       P rest vertices of the muscle; pen = the model's pennation angle at optimal length
                                centre line (slice centroids, smoothing spline by GCV), belly vs tendon (Otsu on the
                                cross-section area), fleshy share phi(s)
  b = M.bind(Q)                 any rest points (the mesh, lattice nodes inside the muscle): arc coordinate + offset
  X, info = M.pose(Cx, Rl, a, b) carried centre line Cx (and local rotations Rl), activation a -> positions of the bound
                                points. Force balance per frame (Hill model, Thelen 2003 curves, Millard 2012 tendon strain
                                at max force): fT(e) = cos(pen) (a fL(lam) + fPE(lam)); each slice keeps its volume
                                (axial stretch sig(s) = (1+e) + (lam-1-e) phi(s), cross scale sig^-1/2), sections square to
                                the current centre line."""
import numpy as np
from scipy.optimize import brentq
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Ro
from scipy.interpolate import make_smoothing_spline

E0 = 0.049                                                                             # Millard 2012 default tendon strain at F0
ETOE, KTOE, FTOE, KLIN = 0.609 * E0, 3.0, 0.333, 1.712 / E0                            # Thelen 2003 tendon curve
fT = lambda e: 0.0 if e <= 0 else (FTOE / (np.exp(KTOE) - 1) * (np.exp(KTOE * e / ETOE) - 1) if e <= ETOE else KLIN * (e - ETOE) + FTOE)
fL = lambda l: np.exp(-(l - 1) ** 2 / 0.45)                                            # Thelen 2003 active force-length
fPE = lambda l: 0.0 if l <= 1 else (np.exp(4 * (l - 1) / 0.6) - 1) / (np.exp(4) - 1)   # Thelen 2003 passive


def otsu(x):
    xs = np.sort(np.unique(x)); best = None
    for th in xs[:-1]:
        a, b = x[x <= th], x[x > th]; v = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if best is None or v > best[0]: best = (v, th)
    return best[1]


def at(Cx, ax_, sx):                                                                   # point on a polyline at arc sx
    k = np.clip(np.searchsorted(ax_, sx) - 1, 0, len(ax_) - 2); w = ((sx - ax_[k]) / (ax_[k + 1] - ax_[k]))[:, None]
    return Cx[k] * (1 - w) + Cx[k + 1] * w, k, w


def turn(a_, b_):                                                                      # smallest rotation a -> b, per row
    cx = np.cross(a_, b_); sn = np.linalg.norm(cx, axis=1); cs_ = (a_ * b_).sum(1)
    return Ro.from_rotvec(cx / np.maximum(sn, 1e-12)[:, None] * np.arctan2(sn, cs_)[:, None]).as_matrix()


class MuscleShape:
    def __init__(s, P, pen):
        s.P, s.pen = P, pen
        c0 = P.mean(0); ax = np.linalg.eigh(np.cov((P - c0).T))[1][:, -1]; tt = (P - c0) @ ax
        nb = max(int(np.sqrt(len(P))), 4); bins = np.linspace(tt.min(), tt.max(), nb + 1); kb = np.clip(np.digitize(tt, bins) - 1, 0, nb - 1)
        C = np.array([P[kb == k].mean(0) for k in range(nb) if (kb == k).any()])
        C = np.r_[[c0 + ax * tt.min() + (C[0] - c0 - ax * ((C[0] - c0) @ ax))], C, [c0 + ax * tt.max() + (C[-1] - c0 - ax * ((C[-1] - c0) @ ax))]]
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        C = np.stack([make_smoothing_spline(arc, C[:, d])(arc) for d in range(3)], 1)
        s.arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; s.L0 = s.arc[-1]; s.C = C
        s.tan = np.gradient(C, s.arc, axis=0); s.tan /= np.linalg.norm(s.tan, axis=1, keepdims=True)
        b = s.bind(P); sv, off = b['sv'], b['off']
        sb = np.linspace(0, s.L0, nb + 1); A = np.zeros(nb); e1 = np.linalg.svd(np.eye(3) - np.outer(ax, ax))[0][:, :2]
        for k in range(nb):
            mm = (sv >= sb[k]) & (sv < sb[k + 1])
            if mm.sum() > 4:
                try: A[k] = ConvexHull(off[mm] @ e1).volume
                except Exception: pass
        hi = np.flatnonzero(A > otsu(A)); s.s1, s.s2 = sb[hi[0]], sb[hi[-1] + 1]; s.hb = s.L0 / nb
        s.sg = np.linspace(0, s.L0, 20 * nb + 1)
        s.phi = np.clip(np.minimum((s.sg - s.s1) / s.hb + 0.5, (s.s2 - s.sg) / s.hb + 0.5), 0, 1)
        s.Lb0 = float(np.trapezoid(s.phi, s.sg)); s.Lt0 = s.L0 - s.Lb0

    def bind(s, Q):
        dd = np.linalg.norm(Q[:, None] - s.C[None], axis=2); j = dd.argmin(1)
        sv = np.clip(s.arc[j] + ((Q - s.C[j]) * s.tan[j]).sum(1), 0, s.L0)
        cs, k_, w_ = at(s.C, s.arc, sv); tr = s.tan[k_] * (1 - w_) + s.tan[k_ + 1] * w_; tr /= np.linalg.norm(tr, axis=1, keepdims=True)
        return dict(sv=sv, off=Q - cs, tr=tr)

    def solve(s, Lc, a):
        g = lambda e: fT(e) - np.cos(s.pen) * (a * fL((Lc - s.Lt0 * (1 + e)) / s.Lb0) + fPE((Lc - s.Lt0 * (1 + e)) / s.Lb0))
        hi_ = (Lc - 0.05 * s.Lb0) / s.Lt0 - 1
        return brentq(g, -0.5, hi_) if s.Lt0 > 0 and g(-0.5) < 0 < g(hi_) else 0.0

    def pose(s, Cx, Rl, a, b):
        ac = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Cx, axis=0), axis=1))]; Lc = ac[-1]
        e = max(s.solve(Lc, a), 0.0); lam = (Lc - s.Lt0 * (1 + e)) / s.Lb0
        sig = (1 + e) + (lam - 1 - e) * s.phi; spg = np.r_[0, np.cumsum(0.5 * (sig[1:] + sig[:-1]) * np.diff(s.sg))]
        sp = np.interp(b['sv'], s.sg, spg); sr = np.interp(b['sv'], s.sg, sig); cr = sr ** -0.5
        ct, k2, w2 = at(Cx, ac, sp)
        Rv = Rl[k2] * (1 - w2[:, :, None]) + Rl[k2 + 1] * w2[:, :, None]
        tc = np.gradient(Cx, ac, axis=0); tc /= np.linalg.norm(tc, axis=1, keepdims=True)
        tcv = tc[k2] * (1 - w2) + tc[k2 + 1] * w2; tcv /= np.linalg.norm(tcv, axis=1, keepdims=True)
        tu = s.tan[k2] * (1 - w2) + s.tan[k2 + 1] * w2; tu /= np.linalg.norm(tu, axis=1, keepdims=True)
        U_, _, Vt_ = np.linalg.svd(Rv); Rv = U_ @ Vt_
        tr = b['tr']; Rv = turn(np.einsum('nij,nj->ni', Rv, tu), tcv) @ Rv @ turn(tr, tu)
        off = b['off']; al = (off * tr).sum(1, keepdims=True); oc = (off - al * tr) * cr[:, None] + al * tr * sr[:, None]
        return ct + np.einsum('nij,nj->ni', Rv, oc), dict(L=Lc, e=e, lam=lam)
