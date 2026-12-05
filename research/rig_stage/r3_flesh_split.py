"""Shared pieces of the flesh split (r3_teacher_wavelet.py's method), for any set of points carried by the lattice.
  smooth_carry_weights  harmonic blend of the three bones per lattice node (Laplace on the lattice edges, bone nodes fixed)
  pose_features         joint relative rotations (pelvis->thigh, thigh->shank) + constant, per frame
  bone_inputs           present-and-past bone motion per frame (thigh, shank: acceleration incl. gravity, angular velocity
                        and acceleration, each in its bone's frame), real size
  split(Y, Pf, Uin, ntr) Y (frames, points, 3) in mm of flesh on top of the smooth carry ->
                        offline: pose shape + wavelet-cut dynamic rest (look-ahead, whole clip)
                        live:    pose table fitted on the first ntr frames + damped second-order wobble shapes driven by the
                                 bones, free-running (present and past only)
All cut-offs come from the data (Donoho & Johnstone universal threshold, per-shape noise from the fastest band; wavelet by
Stein's unbiased risk)."""
import numpy as np, pywt, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.spatial.transform import Rotation as Ro


def smooth_carry_weights(X0, T, pin):
    E_ = np.unique(np.sort(np.concatenate([T[:, [a, b]] for a in range(4) for b in range(a + 1, 4)]), axis=1), axis=0)
    A_ = sp.coo_matrix((np.ones(len(E_)), (E_[:, 0], E_[:, 1])), shape=(len(X0),) * 2).tocsr(); A_ = A_ + A_.T
    Lp = sp.diags(np.asarray(A_.sum(1)).ravel()) - A_; fx = pin >= 0; fr = ~fx
    Wb = np.zeros((len(X0), int(pin.max()) + 1)); Wb[fx, pin[fx]] = 1.0
    Wb[fr] = spl.splu(Lp[fr][:, fr].tocsc()).solve(-(Lp[fr][:, fx] @ Wb[fx]))
    return Wb


def carry_nodes(X0, Wb, seg, t):
    Xc = np.zeros_like(X0)
    for k in range(Wb.shape[1]):
        Rk, tk = seg(k, t); Xc += Wb[:, k:k + 1] * (X0 @ Rk.T + tk)
    return Xc


def pose_features(seg, n, fo):
    R = [[seg(k, i / fo)[0] for k in range(3)] for i in range(n)]
    return np.array([np.r_[1.0, (R[i][0].T @ R[i][1]).ravel(), (R[i][1].T @ R[i][2]).ravel()] for i in range(n)])


def bone_inputs(seg, n, fo, s):
    out = []
    for i in range(n):
        u = []
        for k in (1, 2):
            P3 = [seg(k, (i - j) / fo) for j in range(3)]
            acc = (P3[0][1] - 2 * P3[1][1] + P3[2][1]) * fo ** 2 * s
            w0 = Ro.from_matrix(P3[1][0].T @ P3[0][0]).as_rotvec() * fo; w1 = Ro.from_matrix(P3[2][0].T @ P3[1][0]).as_rotvec() * fo
            u += [P3[0][0].T @ (acc - np.array([0, 0, -9.81])), w0, (w0 - w1) * fo]
        out.append(np.concatenate(u))
    return np.array(out)


def _shrink(Y2, n):
    best = None
    for wname in [w for f_ in ('db', 'sym', 'coif') for w in pywt.wavelist(f_)]:
        lev = pywt.dwt_max_level(n, pywt.Wavelet(wname).dec_len)
        if lev < 1: continue
        Cw = pywt.wavedec(Y2, wname, level=lev, mode='symmetric', axis=0)
        sgs = np.median(np.abs(Cw[-1]), axis=0) / 0.6745; t = np.sqrt(2 * np.log(n))
        z = [d / np.maximum(sgs, 1e-30)[None] for d in Cw[1:]]
        risk = Cw[0].shape[0] * len(sgs) + sum((1 - 2 * (np.abs(d) <= t) + np.minimum(d ** 2, t ** 2)).sum() for d in z)
        if best is None or risk < best[0]:
            Ct = [Cw[0]] + [np.sign(d) * np.maximum(np.abs(d) - sgs[None] * t, 0) for d in Cw[1:]]
            best = (risk, wname, Ct, float(np.median(sgs)) * t)
    _, wname, Ct, lam = best
    return pywt.waverec(Ct, wname, mode='symmetric', axis=0)[:n], wname, lam


def ridge_gcv(A, B):
    """Least squares A x = B with a ridge penalty whose strength minimises generalised cross-validation (Golub, Heath &
    Wahba 1979); candidate strengths are A's own squared singular values (and 0). Returns x and the strength."""
    U, sv, Vt = np.linalg.svd(A, full_matrices=False); UB = U.T @ B; n = len(A); best = None
    rB = B - U @ UB; r0 = float((rB ** 2).sum())
    for lam in np.r_[0.0, sv ** 2]:
        f = sv ** 2 / (sv ** 2 + lam); res = r0 + float((((1 - f)[:, None] * UB) ** 2).sum()); g = n * res / (n - f.sum()) ** 2
        if best is None or g < best[0]: best = (g, lam, f)
    _, lam, f = best
    return Vt.T @ ((f / sv)[:, None] * UB), float(lam)


def ridge_block(A, B):
    """Ridge strength chosen on a later block: fit on the first two thirds of the rows, judge on the last third (rows are
    frames in time order, so this scores what the fit does on later, new poses; leaving out single frames does not, as a
    gait cycle repeats). Candidates: A's own squared singular values and 0. Refit on all rows with the chosen strength."""
    m = int(round(2 * len(A) / 3)); U, sv, Vt = np.linalg.svd(A[:m], full_matrices=False); UB = U.T @ B[:m]; best = None
    for lam in np.r_[0.0, sv ** 2]:
        x = Vt.T @ ((sv / (sv ** 2 + lam))[:, None] * UB); e = float(((A[m:] @ x - B[m:]) ** 2).sum())
        if best is None or e < best[0]: best = (e, lam)
    lam = best[1]; U, sv, Vt = np.linalg.svd(A, full_matrices=False)
    return Vt.T @ ((sv / (sv ** 2 + lam))[:, None] * (U.T @ B)), float(lam)


def split(Y, Pf, Uin, ntr):
    n = len(Y); Yr = Y.reshape(n, -1)
    Yp = Pf @ np.linalg.lstsq(Pf, Yr, rcond=None)[0]; Yd = Yr - Yp
    Uq, Sq, Vq = np.linalg.svd(Yd, full_matrices=False); wq = np.linalg.norm(Vq.reshape(len(Sq), -1, 3), axis=2).max(1)
    Xf, wname, lam = _shrink(Uq * Sq * wq, n); Yf = Yp + (Xf / wq) @ Vq
    Bl, lam_pose = ridge_block(Pf[:ntr], Yr[:ntr]); Ypl = Pf @ Bl; tgt = Yf - Ypl
    Ud, Sd, Vd = np.linalg.svd(tgt[:ntr], full_matrices=False); wd = np.linalg.norm(Vd.reshape(len(Sd), -1, 3), axis=2).max(1)
    use = np.flatnonzero(np.abs(Ud * Sd).max(0) * wd > lam); Vd = Vd[use]; Z = tgt @ Vd.T
    Zl = np.zeros_like(Z); Zl[:2] = Z[:2]; stable = 0
    for j in range(Z.shape[1]):
        A = np.c_[Z[1:ntr - 1, j], Z[:ntr - 2, j], Uin[2:ntr], np.ones(ntr - 2)]; cf = ridge_gcv(A, Z[2:ntr, j][:, None])[0][:, 0]
        stable += int(np.all(np.abs(np.roots([1, -cf[0], -cf[1]])) < 1))
        for i in range(2, n): Zl[i, j] = cf[0] * Zl[i - 1, j] + cf[1] * Zl[i - 2, j] + Uin[i] @ cf[2:-1] + cf[-1]
    Yl = Ypl + Zl @ Vd
    te = slice(ntr, n) if ntr < n else slice(0, n)                                            # no unseen frames: report the fit
    e = np.linalg.norm((Yl - Yf).reshape(Y.shape)[te], axis=2); ep = np.linalg.norm((Ypl - Yf).reshape(Y.shape)[te], axis=2)
    ew = np.linalg.norm(((Zl - Z) @ Vd).reshape(Y.shape)[te], axis=2); et_ = np.linalg.norm(((Zl - Z) @ Vd).reshape(Y.shape)[2:ntr], axis=2)
    info = dict(wavelet=wname, threshold_mm=float(lam), wobble_shapes=int(len(use)), stable_shapes=stable, pose_ridge=lam_pose,
                unseen_mm_from_offline=dict(rms=float(np.sqrt((e ** 2).mean())), p99=float(np.percentile(e, 99)), max=float(e.max()),
                pose_table_rms=float(np.sqrt((ep ** 2).mean())), wobble_rms=float(np.sqrt((ew ** 2).mean())), wobble_rms_fitted_frames=float(np.sqrt((et_ ** 2).mean()))))
    return Yf.reshape(Y.shape), Yl.reshape(Y.shape), info
