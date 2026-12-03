"""Bone drive shared by the R3 simulations (same as r3_uipc.py's): per bone group (0 pelvis, 1 thigh, 2 shank) a rotation
and translation over time, from an ARDY clip with its calibrated leg transforms, or a held knee (KNEE = flexion in degrees),
or a vertical drop that stops dead (DROP = speed in m/s), for ring-down tests.
  drive(FD, clip, trf, env) -> seg(k, t) -> (R, t), clip length NT, fps, ease-in K0 (clip frames), note"""
import os, numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.interpolate import CubicSpline


def drive(FD, CLIP, TRF, env):
    R_ = np.load(os.path.join(FD, 'muscle_repair.npz')); Va, OBa = R_['V'], R_['obj']
    an = [str(x) for x in np.load(os.path.join(FD, 'atlas_warp.npz'))['names']]; nid = {n: i for i, n in enumerate(an)}
    KNEE, DROP = env('KNEE'), env('DROP'); EASE = float(env('EASE', 1.0))
    if DROP is not None:
        # all bones move down at DROP m/s (reached smoothly over RAMP s), then stop within one clip frame and hold for HOLD s
        fps = float(env('DROP_FPS', 240)); RAMP = float(env('RAMP', 0.1)); MOVE = float(env('MOVE', 0.15)); HOLD = float(env('HOLD', 0.6))
        v = float(DROP); NT = int(round((MOVE + HOLD) * fps)) + 1; tt_ = np.arange(NT) / fps
        vel = np.where(tt_ < MOVE, v * np.clip(tt_ / RAMP, 0, 1), 0.0); z = -np.concatenate([[0], np.cumsum(0.5 * (vel[1:] + vel[:-1]) / fps)])
        Rg = np.tile(np.eye(3), (NT, 3, 1, 1)); tg = np.zeros((NT, 3, 3)); tg[:, :, 2] = z[:, None]; EASE = 0.0
        note = 'drop at %.2f m/s, stop at %.3f s, hold %.2f s' % (v, MOVE, HOLD)
        tt = np.arange(NT) / fps; sp = [CubicSpline(tt, tg[:, k]) for k in range(3)]                    # (interp only for sub-frames)
        lin = lambda k, ts: np.array([np.interp(ts, tt, tg[:, k, c]) for c in range(3)])
        def seg(k, ts): return np.eye(3), lin(k, min(max(ts, 0.0), tt[-1]))
        return seg, NT, fps, 0.0, note, tt[-1]
    if KNEE is None:                                                                  # ARDY clip
        C = np.load(CLIP); M = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float); fps = float(C['fps']); J = C['posed_joints'] @ M.T
        SD = os.path.dirname(os.path.dirname(CLIP)); sn = open(os.path.join(SD, 'soma77_names.txt')).read().split('\n'); si = {n: i for i, n in enumerate(sn)}
        J0 = np.load(os.path.join(SD, 'soma77_neutral.npy')).reshape(-1, 3) @ M.T
        Rh = np.array([M @ g @ M.T for g in C['global_rot_mats'][:, si['Hips']]]); TR = np.load(TRF)
        fem, tal = Va[OBa == nid['Femur.l']], Va[OBa == nid['Talus.l']]; sc = (fem[:, 2].max() - tal[:, 2].mean()) / (J0[si['LeftLeg'], 2] - J0[si['LeftFoot'], 2])
        c0 = 0.5 * (Va[OBa == nid['Hip bone.l']].mean(0) + Va[OBa == nid['Hip bone.r']].mean(0)); Hd = sc * (J[:, si['Hips']] - J[0, si['Hips']])
        F0 = int(env('START', 0)); NT = min(len(Rh) - F0, int(env('MAXF', 10 ** 9))); Rg = np.zeros((NT, 3, 3, 3)); tg = np.zeros((NT, 3, 3))
        Rh, Hd = Rh[F0:], Hd[F0:] - Hd[F0]; TR = {k: TR[k][F0:] for k in ('thigh_R', 'thigh_t', 'shank_R', 'shank_t')}
        for t in range(NT):
            Rp, tp = Rh[t], c0 - Rh[t] @ c0 + Hd[t]
            for k, (Rr, tr) in enumerate(((np.eye(3), np.zeros(3)), (TR['thigh_R'][t], TR['thigh_t'][t]), (TR['shank_R'][t], TR['shank_t'][t]))):
                Rg[t, k] = Rp @ Rr; tg[t, k] = Rp @ tr + tp
        note = 'clip %s from frame %d, %d frames' % (os.path.basename(CLIP), F0, NT)
    else:                                                                             # held knee, as r3_uipc.py
        def long_axis(P_):
            a_ = np.linalg.svd(P_ - P_.mean(0), full_matrices=False)[2][0]; return -a_ if a_[2] > 0 else a_
        fem, tib, pat = Va[OBa == nid['Femur.l']], Va[OBa == nid['Tibia.l']], Va[OBa == nid['Patella.l']]
        af, at = long_axis(fem), long_axis(tib); sf = (fem - fem.mean(0)) @ af; dist = fem[sf > np.quantile(sf, 0.92)]; kc = dist.mean(0)
        dd = dist - kc; dd -= np.outer(dd @ af, af); ml = np.linalg.svd(dd, full_matrices=False)[2][0]
        th0 = np.degrees(np.arccos(np.clip(af @ at, -1, 1))); dth = np.radians(float(KNEE) - th0)
        td = tib[np.argmax((tib - tib.mean(0)) @ at)]; ant = pat.mean(0) - kc; ant -= (ant @ ml) * ml
        sgn = 1.0 if ((Rot.from_rotvec(0.1 * ml).apply(td - kc) + kc - td) @ ant) < 0 else -1.0
        fps = 30.0; RAMP = float(env('RAMP', 0.5)); NT = int(round((RAMP + float(env('HOLD', 0.8))) * fps)) + 1
        Rg = np.tile(np.eye(3), (NT, 3, 1, 1)); tg = np.zeros((NT, 3, 3))
        for t in range(NT):
            u = min(t / fps / RAMP, 1.0); Rk_ = Rot.from_rotvec(sgn * dth * u * u * (3 - 2 * u) * ml).as_matrix(); Rg[t, 2] = Rk_; tg[t, 2] = kc - Rk_ @ kc
        note = 'held knee: rest %.1f deg, to %.1f deg over %.2f s' % (th0, float(KNEE), RAMP); EASE = float(env('EASE', 0.0))
    tt = np.arange(NT) / fps; sl = [Slerp(tt, Rot.from_matrix(Rg[:, k])) for k in range(3)]; sp = [CubicSpline(tt, tg[:, k]) for k in range(3)]

    def seg(k, ts):
        tc = min(max(ts, 0.0), tt[-1]); Rk, tk = sl[k](tc).as_matrix(), sp[k](tc)
        if ts < 0:                                                                   # ease in from rest
            w = max(1 + ts / EASE, 0.0); Rk = Rot.from_rotvec(w * Rot.from_matrix(Rk).as_rotvec()).as_matrix(); tk = w * tk
        return Rk, tk
    return seg, NT, fps, EASE * fps, note, tt[-1]
