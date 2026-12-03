"""The old teacher with its small wobble cut by a wavelet transform, computed before rendering.
  shape     the teacher's skin in each bone's own frame, minus the rigid carry: what the flesh does on top of the bones
            (knee crease, bulges, wobble). Lengths at her real size (r3_real_size.py), in mm.
  shrink    every skin coordinate's signal over the clip is wavelet-transformed together; Donoho & Johnstone's universal
            threshold: sigma from the median absolute finest-scale coefficient over all signals (MAD / 0.6745), threshold
            sigma sqrt(2 ln n), soft. The coarse trend (the slow, pose-driven shape) is kept whole; detail coefficients
            below the threshold, the small quick movements, are dropped. The wavelet is the standard one (Daubechies,
            symlet, coiflet) that leaves the fewest coefficients. No set amplitude: the cut-off comes from the signals.
  render    clay, real speed: the old teacher next to the old teacher with the cut applied.
  E:\\splat\\.venv-sim\\Scripts\\python.exe r3_teacher_wavelet.py <lattice> <teacher npz> <clip> <leg transforms> <real_size json> <frames dir>
env: START MAXF EASE (the teacher run's window)"""
import sys, os, json, numpy as np, pywt, pyvista as pv
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r3_bones import drive
LAT, TEA, CLIP, TRF, RSJ, OUTD = sys.argv[1:7]; env = os.environ.get; os.makedirs(OUTD, exist_ok=True)
s = json.load(open(RSJ))['robust_scale']
L = np.load(LAT); X0, T, pin = L['X'].astype(float), L['T'], L['pin']; et, eb, SR = L['emb_t'], L['emb_b'], L['skin_rest'].astype(float)
ins = eb.min(1) >= -0.25; Ft = L['skin_F'][ins[L['skin_F']].all(1)]
bn = np.flatnonzero(pin >= 0); ngrp = np.where(pin >= 0, pin, pin[bn[cKDTree(X0[bn]).query(X0)[1]]])
gsk = ngrp[cKDTree(X0).query(SR)[1]]
seg, NT, fps, K0, note, tend = drive(env('FD', r'E:\figures\elf_pipe\anatomy_dense'), CLIP, TRF, env)
TE = np.load(TEA); tsk = TE['skin'].astype(float); fo = float(TE['fps_out']); n = len(tsk)
# smooth carry: each lattice node blends the three bones' motions by harmonic weights (Laplace's equation on the lattice's
# edges, the bone-fixed nodes held at their own bone). A node owned outright by one bone tears the skin at the knee.
import scipy.sparse as sp, scipy.sparse.linalg as spl
E_ = np.unique(np.sort(np.concatenate([T[:, [a, b]] for a in range(4) for b in range(a + 1, 4)]), axis=1), axis=0)
A_ = sp.coo_matrix((np.ones(len(E_)), (E_[:, 0], E_[:, 1])), shape=(len(X0),) * 2).tocsr(); A_ = A_ + A_.T
Lp = sp.diags(np.asarray(A_.sum(1)).ravel()) - A_; fx = pin >= 0; fr = ~fx
Wb = np.zeros((len(X0), 3)); Wb[fx, pin[fx]] = 1.0
Wb[fr] = spl.splu(Lp[fr][:, fr].tocsc()).solve(-(Lp[fr][:, fx] @ Wb[fx]))
def carried(t):
    Xc = np.zeros_like(X0)
    for k in range(3):
        Rk, tk = seg(k, t); Xc += Wb[:, k:k + 1] * (X0 @ Rk.T + tk)
    return (eb[:, :, None] * Xc[T[et]]).sum(1)
Rs = [[seg(k, i / fo)[0] for k in range(3)] for i in range(n)]
C = np.stack([carried(i / fo) for i in range(n)])
def to_bone(D):                                                                              # world offsets -> bone frames
    o = np.zeros_like(D)
    for i in range(n):
        for k in range(3): mk = gsk == k; o[i, mk] = D[i, mk] @ Rs[i][k]
    return o
def to_world(D):
    o = np.zeros_like(D)
    for i in range(n):
        for k in range(3): mk = gsk == k; o[i, mk] = D[i, mk] @ Rs[i][k].T
    return o
W_ = os.environ.get("FRAME", "world") == "world"                                              # world: no seam where skin changes bone
Y = ((tsk - C) if W_ else to_bone(tsk - C))[:, ins] * s * 1e3                                 # mm at real size, (time, skin, 3)
# cut whole-leg shapes, not single skin points (points cut one by one disagree with their neighbours and ripple):
# the flesh shape's own principal shapes (SVD over the clip, all of them), each signal in mm of the most skin it moves
# pose shape first: what the flesh shape owes to the joints alone (pose-space regression, least squares on the joints'
# relative rotations: pelvis->thigh, thigh->shank, plus a constant). Only the rest, the dynamic part, is wavelet-cut.
Pf = np.array([np.r_[1.0, (Rs[i][0].T @ Rs[i][1]).ravel(), (Rs[i][1].T @ Rs[i][2]).ravel()] for i in range(n)])
Bp = np.linalg.lstsq(Pf, Y.reshape(n, -1), rcond=None)[0]; Yp = (Pf @ Bp).reshape(Y.shape); Yd = Y - Yp
Uq, Sq, Vq = np.linalg.svd(Yd.reshape(n, -1), full_matrices=False)
wq = np.linalg.norm(Vq.reshape(len(Sq), -1, 3), axis=2).max(1); Y2 = Uq * Sq * wq
fams = [w for f_ in ('db', 'sym', 'coif') for w in pywt.wavelist(f_)]
def shrink(wname):
    lev = pywt.dwt_max_level(n, pywt.Wavelet(wname).dec_len)
    if lev < 1: return None
    Cw = pywt.wavedec(Y2, wname, level=lev, mode='symmetric', axis=0)
    # level-dependent (Johnstone & Silverman 1997): each leg shape and each band gets its own noise level from its own
    # coefficients, so a quick oscillation (spread evenly over its band) falls under its band's threshold while a sharp
    # pose change (few large coefficients) stands out; one shared level is set by the many shapes that barely move
    sgs = np.median(np.abs(Cw[-1]), axis=0) / 0.6745                                          # per shape, from its fastest band
    Ct = [Cw[0]] + [np.sign(d) * np.maximum(np.abs(d) - sgs[None] * np.sqrt(2 * np.log(n)), 0) for d in Cw[1:]]
    sig = float(np.median(sgs)); lam = sig * np.sqrt(2 * np.log(n))
    kept = sum(int((np.abs(d) > 0).sum()) for d in Ct); total = sum(d.size for d in Cw)      # coarse part counts: it is kept too
    # Stein's unbiased risk of this cut, in units of each shape's noise: kept coarse coefficients cost 1 each; a detail
    # coefficient costs 1 - 2 [|d| <= lam] + min(d, lam)^2 (Donoho & Johnstone 1995). Lowest risk = best wavelet.
    t = np.sqrt(2 * np.log(n)); z = [d / np.maximum(sgs, 1e-30)[None] for d in Cw[1:]]
    risk = Cw[0].shape[0] * len(sgs) + sum((1 - 2 * (np.abs(d) <= t) + np.minimum(d ** 2, t ** 2)).sum() for d in z)
    return kept, total, sig, lam, Ct, lev, float(risk)
res = {w_: shrink(w_) for w_ in fams}; res = {k: v for k, v in res.items() if v is not None}
best = min(res, key=lambda w_: res[w_][6]); kept, total, sig, lam, Ct, lev, _ = res[best]
Yf = Yp + ((pywt.waverec(Ct, best, mode='symmetric', axis=0)[:n] / wq) @ Vq).reshape(Y.shape)
print('dynamic part (not explained by the pose): median peak %.1f mm, max %.1f mm' % (np.median(np.linalg.norm(Yd, axis=2).max(1)), np.linalg.norm(Yd, axis=2).max()))
cut = np.linalg.norm(Y - Yf, axis=2)                                                          # skin mm removed, per frame and point
# how much the skin moves frame to frame on top of the bones (the wobble's speed), before and after
jig = lambda Z: np.linalg.norm(np.diff(Z, 2, axis=0), axis=2) * fo ** 2 / 1e3                 # m/s^2 of skin on its bone, real size
out = dict(wavelet=best, levels=lev, frames=n, noise_sigma_mm=float(sig), threshold_mm=float(lam), detail_kept_share=kept / total,
           skin_removed_mm=dict(rms=float(np.sqrt((cut ** 2).mean())), median_peak=float(np.median(cut.max(1))), max=float(cut.max())),
           flesh_shape_mm=dict(median_peak=float(np.median(np.linalg.norm(Y, axis=2).max(1))), max=float(np.linalg.norm(Y, axis=2).max())),
           skin_accel_on_bone_ms2=dict(teacher_median=float(np.median(jig(Y))), filtered_median=float(np.median(jig(Yf))),
                                       teacher_p99=float(np.percentile(jig(Y), 99)), filtered_p99=float(np.percentile(jig(Yf), 99))))
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.abspath(OUTD).rstrip('/\\') + '.json', 'w'), indent=1)
Df = np.zeros_like(tsk); Df[:, ins] = Yf / (s * 1e3); Sf = C + (Df if W_ else to_world(Df))
Sf[:, ~ins] = tsk[:, ~ins]
# ---- LIVE=1: the same result with no look-ahead, as a game would run it. Fitted on the first part of the clip only
# (TRAIN share, default 2/3); the rest is unseen and judges it.
#   pose shape  live = joint rotations x a fixed table (pose-space blend shapes, least squares on the fitted frames)
#   wobble      the wavelet-kept dynamic part (offline result minus live pose shape), as its own leg shapes; each shape is a
#               damped second-order response to the bones' present motion: z_i = a1 z_{i-1} + a2 z_{i-2} + b.u_i + c
#               (least squares; u = thigh and shank acceleration incl. gravity and angular velocity and acceleration, each
#               in its own bone's frame, from the current and two past frames only). Shapes kept: those whose kept movement
#               rises above the wavelet threshold (the data's own cut-off). Played free-running on its own output.
LIVE = env('LIVE') == '1'
if LIVE:
    from scipy.spatial.transform import Rotation as Ro
    ntr = int(round(float(env('TRAIN', 2 / 3)) * n))
    Bl = np.linalg.lstsq(Pf[:ntr], Y[:ntr].reshape(ntr, -1), rcond=None)[0]; Ypl = (Pf @ Bl).reshape(Y.shape)
    tgt = (Yf - Ypl).reshape(n, -1); Ud, Sd, Vd = np.linalg.svd(tgt[:ntr], full_matrices=False)
    wd = np.linalg.norm(Vd.reshape(len(Sd), -1, 3), axis=2).max(1); pk = np.abs(Ud * Sd).max(0) * wd
    use = np.flatnonzero(pk > lam); Vd = Vd[use]; Z = tgt @ Vd.T                                 # shape coordinates over the clip
    def kin(i):
        u = []
        for k in (1, 2):
            P3 = [seg(k, (i - j) / fo) for j in range(3)]
            acc = (P3[0][1] - 2 * P3[1][1] + P3[2][1]) * fo ** 2 * s; R0 = P3[0][0]
            w0 = Ro.from_matrix(P3[1][0].T @ P3[0][0]).as_rotvec() * fo; w1 = Ro.from_matrix(P3[2][0].T @ P3[1][0]).as_rotvec() * fo
            u += [R0.T @ (acc - np.array([0, 0, -9.81])), w0, (w0 - w1) * fo]
        return np.concatenate(u)
    Uin = np.array([kin(i) for i in range(n)])
    Zl = np.zeros_like(Z); Zl[:2] = Z[:2]; stable = []
    for j in range(Z.shape[1]):
        A = np.c_[Z[1:ntr - 1, j], Z[:ntr - 2, j], Uin[2:ntr], np.ones(ntr - 2)]; cf = np.linalg.lstsq(A, Z[2:ntr, j], rcond=None)[0]
        stable.append(bool(np.all(np.abs(np.roots([1, -cf[0], -cf[1]])) < 1)))
        for i in range(2, n): Zl[i, j] = cf[0] * Zl[i - 1, j] + cf[1] * Zl[i - 2, j] + Uin[i] @ cf[2:-1] + cf[-1]
    Yl = Ypl + (Zl @ Vd).reshape(Y.shape)
    te = slice(ntr, n); e_l = np.linalg.norm(Yl[te] - Yf[te], axis=2); e_t = np.linalg.norm(Y[te] - Yf[te], axis=2)
    e_p = np.linalg.norm(Ypl[te] - Yf[te], axis=2)
    live = dict(fitted_frames=ntr, unseen_frames=n - ntr, wobble_shapes=int(len(use)), stable_shapes=int(sum(stable)),
                pose_blend_shapes=int(Pf.shape[1]), inputs_per_frame=int(Uin.shape[1]),
                unseen_mm_from_offline=dict(live_rms=float(np.sqrt((e_l ** 2).mean())), live_max=float(e_l.max()),
                                            pose_only_rms=float(np.sqrt((e_p ** 2).mean())), teacher_rms=float(np.sqrt((e_t ** 2).mean()))),
                unseen_skin_accel_ms2=dict(teacher_median=float(np.median(jig(Y[te]))), offline_median=float(np.median(jig(Yf[te]))),
                                           live_median=float(np.median(jig(Yl[te]))), live_p99=float(np.percentile(jig(Yl[te]), 99))))
    print(json.dumps(live, indent=1)); json.dump(live, open(os.path.abspath(OUTD) + '_live.json', 'w'), indent=1)
    Dl = np.zeros_like(tsk); Dl[:, ins] = Yl / (s * 1e3); Sl = C + Dl; Sl[:, ~ins] = tsk[:, ~ins]
NP = 3 if LIVE else 2
pv.OFF_SCREEN = True; pl = pv.Plotter(off_screen=True, shape=(1, NP), window_size=(500 * NP, 900), border=False)
fT = np.c_[np.full(len(Ft), 3), Ft].ravel(); meshes = []
for k, ttl in enumerate(('Old teacher', 'Wobble cut, whole clip (look-ahead)', 'Live: present and past only')[:NP] if LIVE else ('Old teacher', 'Old teacher, small wobble cut (wavelet)')):
    pl.subplot(0, k); m = pv.PolyData(tsk[0].copy(), fT); meshes.append(m)
    pl.add_mesh(m, color='#d9d4cc', smooth_shading=True, specular=0.25, specular_power=20); pl.add_text(ttl, font_size=11, position='upper_left')
ext = float(np.ptp(SR, 0).max()); seli = (SR[:, 2] > np.median(SR[:, 2])) & ins
for i in range(n):
    meshes[0].points = tsk[i]; meshes[1].points = Sf[i]
    if LIVE: meshes[2].points = Sl[i]
    for k in range(NP):
        pl.subplot(0, k); c = np.asarray(meshes[k].points)[seli].mean(0)
        pl.camera.focal_point = c; pl.camera.position = c + 1.6 * ext * np.array([1.0, 0, 0]); pl.camera.up = (0, 0, 1)
    pl.add_text('%.2f s, real speed' % (i / fo) + ('   (live: never seen in fitting)' if LIVE and i >= ntr else ''), font_size=9, position='lower_right', name='clock'); pl.screenshot(os.path.join(OUTD, 'f%05d.png' % i))
pl.close(); print('wrote %d frames' % n)
