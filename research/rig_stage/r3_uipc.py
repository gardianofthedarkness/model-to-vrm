"""R3 teacher on libuipc (IPC: one global Newton solve per step, no inverted elements, contact built in), on the embedded
lattice of r3_lattice.py.  Same tissue settings and bone drive as r3_sim.py (Newton VBD), which could not hold the soft
flesh under a stiff skin layer.
  tissues   stable neo-Hookean per tet: shear modulus = sum over the cube's soft-tissue fractions (fat.mu, muscle.passive.mu_cross
            from e-mat.json; air and bone add none) plus the skin layer in cubes the skin passes through (skin.matrix_mu x
            thickness / cube size, thickness 1.67 mm); lambda from the bulk ratio K/G (muscle.solver.K_over_G unless KG is set).
            Fascia sheets (kind 'fascia') add 2 C1 (Bonaldi 2023, 0.79 MPa) x thickness / cube size where they cross.
            One mass density per object in libuipc: the soft-tissue mean of fat and muscle densities.
  bones     soft position constraints (libuipc's penalty drive) on the bone and cut-face nodes, aimed each step at the
            calibrated ARDY placement (pelvis in the world, thigh and shank on it); one second easing in from rest.
  gravity   as its change from rest per bone group, m (g - R(t) g) on every free node (the scanned shape already carries its
            weight), through libuipc's finite-element external force.
  contact   libuipc's own (lattice surface vs itself), d_hat = a fifth of the cube size.
  effort    EFFORT=<a>|clip: working muscle held stiffer for the run (see the fixed-effort block); otherwise, with an
            activation npz from r0_clip_activations.py, active tension along the fibres as nodal forces (bunches the belly).
  damping   libuipc has no material damping; BDF1's own dissipation grows with frequency like Kelvin-Voigt viscosity
            (damping ratio ~ omega dt / 2), so the step is set from the measured thigh wobble: zeta 0.12-0.16 at ~14 Hz in
            landing (Zhang 2019) -> dt = 2 zeta / omega ~ 1/314 s; 10 steps per 30 fps frame (300 Hz) gives zeta 0.147 at 14 Hz.
  E:\\splat\\.venv-uipc\\Scripts\\python.exe r3_uipc.py <lattice npz> <ARDY clip> <leg_transforms npz> <e-mat.json> <out dir> [activation npz]
env: NSUB (steps per clip frame, 10 = 300 Hz) | START clip frame | MAXF clip frames | INTEGRATOR (bdf1 default: its damping stands in for tissue viscosity, see above) | PRECOND diag|mas | EASE ease-in seconds | KG bulk/shear | SKIN=0 | CONTACT=0 | STRENGTH soft-constraint rate"""
import sys, os, json, time, numpy as np, uipc
from uipc import Engine, World, Scene, Animation, view, Logger
Logger.set_level(Logger.Warn)                                                     # the per-step info log costs time
from uipc.geometry import tetmesh, label_surface, label_triangle_orient, flip_inward_triangles
from uipc.constitution import StableNeoHookean, ElasticModuli, SoftPositionConstraint, FiniteElementExternalForce
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.interpolate import CubicSpline
LAT, CLIP, TRF, EMAT, OUT = sys.argv[1:6]; ACT = sys.argv[6] if len(sys.argv) > 6 else None; os.makedirs(OUT, exist_ok=True); env = os.environ.get
NSUB = int(env('NSUB', 10)); USE_SKIN = env('SKIN', '1') != '0'
def say(*a): print('R3U', *a, flush=True)
P = {p['id']: p['value'] for p in json.load(open(EMAT))['params']}
MU_F, RHO_F, MU_M, RHO_M = P['fat.mu'], P['fat.density'], P['muscle.passive.mu_cross'], P['muscle.density']; KG = float(env('KG', P['muscle.solver.K_over_G']))
Lt = np.load(LAT); X0, T, frac, pin = Lt['X'].astype(np.float64), Lt['T'].astype(np.int32), Lt['frac'].astype(np.float64), Lt['pin'].copy(); H = float(Lt['H'])
names, kind = [str(s) for s in Lt['region_names']], [str(s) for s in Lt['region_kind']]
mus = [r for r, k in enumerate(kind) if k == 'muscle']; fat = kind.index('fat'); FMs = frac[:, mus].sum(1); soft = FMs + frac[:, fat]
Dm0 = np.stack([X0[T[:, 1]] - X0[T[:, 0]], X0[T[:, 2]] - X0[T[:, 0]], X0[T[:, 3]] - X0[T[:, 0]]], 2); vol = np.abs(np.linalg.det(Dm0)) / 6
nsoft = np.zeros(len(X0)); np.add.at(nsoft, T.ravel(), np.repeat(soft * vol, 4))
lone = (nsoft <= 0) & (pin < 0); bn = np.flatnonzero(pin >= 0)
if lone.any(): pin[lone] = pin[bn[cKDTree(X0[bn]).query(X0[lone])[1]]]
inside = frac.sum(1); skin_cube = ((inside > 0) & (inside < 1)).astype(np.float64)
SKIN_MU = P['skin.matrix_mu'] * min(float(env('SKIN_T', 1.67e-3)) / H, 1.0) if USE_SKIN else 0.0
# fascia sheets (kind 'fascia' in the label grid): isotropic stand-in for the fascia lata's two-family HGO law, shear modulus
# 2 C1 at the middle of Bonaldi et al. 2023's donor range (C1 0.11-0.68 MPa) = 0.79 MPa, times sheet thickness / cube size
# (fascia.thickness_lata from e-mat.json)
FASCIA_MU = 2 * 0.5 * (0.11e6 + 0.68e6) * min(P['fascia.thickness_lata'] / H, 1.0)
fascia_tet = Lt['fascia_tet'].astype(np.float64) if 'fascia_tet' in Lt.files else np.zeros(len(T))
mu = np.maximum(frac[:, fat] * MU_F + FMs * MU_M, 1e-3 * MU_F) + SKIN_MU * skin_cube + FASCIA_MU * fascia_tet; lam = KG * mu - 2 * mu / 3
rho = float((frac[:, fat] * RHO_F * vol).sum() + (FMs * RHO_M * vol).sum()) / float((soft * vol).sum())
mass = np.zeros(len(X0)); np.add.at(mass, T.ravel(), np.repeat(rho * vol / 4, 4))                  # what libuipc lumps (whole cube)
say('lattice %d nodes %d tets (cube %.2f mm); driven %d (%d inside bone cubes); skin cubes %d at %.0f Pa; fascia tets %d at %.0f Pa; K/G %.1f; density %.0f'
    % (len(X0), len(T), 1e3 * H, (pin >= 0).sum(), lone.sum(), int(skin_cube.sum()), SKIN_MU, int(fascia_tet.sum()), FASCIA_MU, KG, rho))
# ---- bone drive (as r3_sim.py)
FD = env('FD', r'E:\figures\elf_pipe\anatomy_dense'); R_ = np.load(os.path.join(FD, 'muscle_repair.npz')); Va, OBa = R_['V'], R_['obj']
an = [str(x) for x in np.load(os.path.join(FD, 'atlas_warp.npz'))['names']]; nid = {n: i for i, n in enumerate(an)}
KNEE = env('KNEE')
if KNEE is None:                                                                  # ARDY clip
    C = np.load(CLIP); M = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float); fps = float(C['fps']); J = C['posed_joints'] @ M.T
    SD = os.path.dirname(os.path.dirname(CLIP)); sn = open(os.path.join(SD, 'soma77_names.txt')).read().split('\n'); si = {n: i for i, n in enumerate(sn)}
    J0 = np.load(os.path.join(SD, 'soma77_neutral.npy')).reshape(-1, 3) @ M.T
    Rh = np.array([M @ g @ M.T for g in C['global_rot_mats'][:, si['Hips']]]); TR = np.load(TRF)
    fem, tal = Va[OBa == nid['Femur.l']], Va[OBa == nid['Talus.l']]; sc = (fem[:, 2].max() - tal[:, 2].mean()) / (J0[si['LeftLeg'], 2] - J0[si['LeftFoot'], 2])
    c0 = 0.5 * (Va[OBa == nid['Hip bone.l']].mean(0) + Va[OBa == nid['Hip bone.r']].mean(0)); Hd = sc * (J[:, si['Hips']] - J[0, si['Hips']])
    F0 = int(env('START', 0)); NT = min(len(Rh) - F0, int(env('MAXF', 10 ** 9))); Rg = np.zeros((NT, 3, 3, 3)); tg = np.zeros((NT, 3, 3))
    Rh, Hd = Rh[F0:], Hd[F0:] - Hd[F0]; TR = {k: TR[k][F0:] for k in ('thigh_R', 'thigh_t', 'shank_R', 'shank_t')}      # start the clip at frame F0
    for t in range(NT):
        Rp, tp = Rh[t], c0 - Rh[t] @ c0 + Hd[t]
        for k, (Rr, tr) in enumerate(((np.eye(3), np.zeros(3)), (TR['thigh_R'][t], TR['thigh_t'][t]), (TR['shank_R'][t], TR['shank_t'][t]))):
            Rg[t, k] = Rp @ Rr; tg[t, k] = Rp @ tr + tp
else:                                                                             # held knee (KNEE = flexion in degrees): pelvis and thigh still,
    # the shank turns about the knee's condylar axis to the requested flexion over RAMP seconds (smoothstep), then holds.
    # Axes from the bones themselves: femur and tibia long axes (first principal axis); condylar axis = widest direction of
    # the distal femur across the long axis; flexion = angle between the two long axes; the turn's sign moves the tibia
    # away from the patella (backwards).
    def long_axis(P_):
        a_ = np.linalg.svd(P_ - P_.mean(0), full_matrices=False)[2][0]; return -a_ if a_[2] > 0 else a_     # pointing down the leg
    fem, tib, pat = Va[OBa == nid['Femur.l']], Va[OBa == nid['Tibia.l']], Va[OBa == nid['Patella.l']]
    af, at = long_axis(fem), long_axis(tib); sf = (fem - fem.mean(0)) @ af; dist = fem[sf > np.quantile(sf, 0.92)]; kc = dist.mean(0)
    dd = dist - kc; dd -= np.outer(dd @ af, af); ml = np.linalg.svd(dd, full_matrices=False)[2][0]
    th0 = np.degrees(np.arccos(np.clip(af @ at, -1, 1))); dth = np.radians(float(KNEE) - th0)
    td = tib[np.argmax((tib - tib.mean(0)) @ at)]; ant = pat.mean(0) - kc; ant -= (ant @ ml) * ml
    sgn = 1.0 if ((Rot.from_rotvec(0.1 * ml).apply(td - kc) + kc - td) @ ant) < 0 else -1.0
    fps = 30.0; RAMP = float(env('RAMP', 0.5)); F0 = 0; NT = int(round((RAMP + float(env('HOLD', 0.8))) * fps)) + 1
    Rg = np.tile(np.eye(3), (NT, 3, 1, 1)); tg = np.zeros((NT, 3, 3))
    for t in range(NT):
        u = min(t / fps / RAMP, 1.0); Rk_ = Rot.from_rotvec(sgn * dth * u * u * (3 - 2 * u) * ml).as_matrix(); Rg[t, 2] = Rk_; tg[t, 2] = kc - Rk_ @ kc
    say('held knee: rest flexion %.1f deg (from the bones), turning to %.1f deg over %.2f s, %d clip frames' % (th0, float(KNEE), RAMP, NT))
    os.environ.setdefault('EASE', '0')
tt = np.arange(NT) / fps; sl = [Slerp(tt, Rot.from_matrix(Rg[:, k])) for k in range(3)]; sp = [CubicSpline(tt, tg[:, k]) for k in range(3)]
pidx = np.flatnonzero(pin >= 0); pg = pin[pidx]; ngrp = np.where(pin >= 0, pin, pin[bn[cKDTree(X0[bn]).query(X0)[1]]]); free = pin < 0
def seg(k, ts):
    tc = min(max(ts, 0.0), tt[-1]); Rk, tk = sl[k](tc).as_matrix(), sp[k](tc)
    if ts < 0:                                                                   # ease in from rest
        w = max(1 + ts / EASE, 0.0); Rk = Rot.from_rotvec(w * Rot.from_matrix(Rk).as_rotvec()).as_matrix(); tk = w * tk
    return Rk, tk
EASE = float(env('EASE', 1.0)); G = np.array([0, 0, -9.81]); dt = 1.0 / fps / NSUB; K0 = EASE * fps          # K0: ease-in length in clip frames
# ---- fixed effort (EFFORT): working muscle is stiffer, held for the whole run (libuipc reads stiffness only at init).
# Shear stiffness rises linearly with effort (Bouillard et al. 2011, elastography vs torque, r2 > 0.97); slope from
# muscle.active.mu_ratio_20pctMVC (Bensamoun 2008: x2.58 at 20 % MVC).  EFFORT=<a> sets every muscle to effort a;
# EFFORT=clip uses each muscle's mean R2 effort over the run window (activation npz).  No fibre forces are applied then:
# ARDY prescribes the bones, so the muscle's pull has nothing to move and only bunched the belly.
EFFORT = env('EFFORT')
if EFFORT is not None:
    RATIO = P['muscle.active.mu_ratio_20pctMVC']
    if EFFORT == 'clip':
        A_ = np.load(ACT); anm = [str(x) for x in A_['names']]; ta_ = np.arange(len(A_['activation'])) / float(A_['fps']); w_ = (ta_ >= F0 / fps) & (ta_ < (F0 + NT) / fps)
        from r3_effort_map import myo_columns
        a_r = np.array([A_['activation'][w_][:, cs].mean() if cs else 0.0 for cs in myo_columns([names[r] for r in mus], anm)])
    elif EFFORT.endswith('.json'):                                                # the 1-D fixed-knee model (r3_quad_1d.py), row of this KNEE
        row = next(r_ for r_ in json.load(open(EFFORT))['rows'] if abs(r_['knee_deg'] - float(KNEE)) < 1e-6)['muscles']; anm = list(row)
        from r3_effort_map import myo_columns
        a_r = np.array([np.mean([row[anm[c]]['activation'] for c in cs]) if cs else 0.0 for cs in myo_columns([names[r] for r in mus], anm)])
    else: a_r = np.full(len(mus), float(EFFORT))
    gain = 1 + (RATIO - 1) * a_r / 0.2
    mu = np.maximum(frac[:, fat] * MU_F + frac[:, mus] @ (MU_M * gain), 1e-3 * MU_F) + SKIN_MU * skin_cube + FASCIA_MU * fascia_tet; lam = KG * mu - 2 * mu / 3
    say('fixed effort %s: muscle stiffness gain %.2f-%.2f (mean effort %.3f)' % (EFFORT, gain.min(), gain.max(), a_r.mean())); ACT = None
# ---- scene
cfg =Scene.default_config(); cfg['dt'] = dt; cfg['gravity'] = [[0.0], [0.0], [0.0]]; cfg['integrator']['type'] = env('INTEGRATOR', 'bdf1'); cfg['linear_system']['fem_preconditioner'] = env('PRECOND', 'diag')
cfg['contact']['d_hat'] = H / 5; cfg['contact']['enable'] = 0 if env('CONTACT') == '0' else 1
ws = os.path.join(OUT, 'uipc_ws'); os.makedirs(ws, exist_ok=True)
eng = Engine('cuda', ws, Engine.default_config() | {'extras': {'gui': {'enable': False}}}); world = World(eng); scene = Scene(cfg)
scene.contact_tabular().default_model(0.0, 1e9)
# ---- active strain (ACTSTRAIN=<r3_quad_1d json>, needs KNEE): effort as a change of the muscle's REST shape, held for the run
# (the "corrected B" of reverse-causation.md section 6, as active strain: Nardinocchi & Teresi 2007; Ambrosi & Pezzuto 2012).
# Per quadriceps tet, F_a = s f f^T + s^(-1/2) (I - f f^T) (volume kept), s = 1 + fraction x (1-D fibre ratio - 1), f its fibre;
# other tets F_a = I.  libuipc takes one rest position per node, so the rest shape is the compatible one closest to F_a Dm:
# least squares over every tet's edges (weighted by volume), bone and cut-face nodes kept where they are.  The run then
# starts from the scanned shape with this rest shape, so the muscle pulls toward it implicitly (no explicit force).
ACTS = env('ACTSTRAIN'); Yrest = None
if ACTS is not None:
    import scipy.sparse as sps, scipy.sparse.linalg as spl
    from r3_effort_map import myo_columns
    row2 = next(r_ for r_ in json.load(open(ACTS))['rows'] if abs(r_['knee_deg'] - float(KNEE)) < 1e-6)['muscles']; QN2 = list(row2)
    s_mus = {r: row2[QN2[c[0]]]['fibre_ratio'] for c, r in zip(myo_columns([names[r] for r in mus], QN2), mus) if c}
    dom2 = Lt['dom']; fb = Lt['fib'].astype(np.float64); fb /= np.maximum(np.linalg.norm(fb, axis=1, keepdims=True), 1e-12)
    st_ = np.ones(len(T))
    for r, sr in s_mus.items():
        mk = dom2 == r; st_[mk] = 1 + frac[mk, r] * (sr - 1)
    ff = np.einsum('ti,tj->tij', fb, fb); Fa = st_[:, None, None] * ff + (1 / np.sqrt(st_))[:, None, None] * (np.eye(3)[None] - ff)
    Gt = Fa @ Dm0                                                                 # target rest edges (columns), per tet
    nt = len(T); rows = np.repeat(np.arange(3 * nt), 2); cols = np.stack([T[:, 1:].ravel(), np.repeat(T[:, 0], 3)], 1).ravel()
    vals = np.tile([1.0, -1.0], 3 * nt); A = sps.csr_matrix((vals, (rows, cols)), shape=(3 * nt, len(X0))); w = np.repeat(vol, 3)
    fixed = pin >= 0; fr_ = np.flatnonzero(~fixed); Af, Ac = A[:, fr_], A[:, np.flatnonzero(fixed)]
    Nm = (Af.T.multiply(w) @ Af).tocsc(); lu = spl.splu(Nm); Yrest = X0.copy()
    for c in range(3):
        b = Gt[:, c, :].ravel() - Ac @ X0[fixed, c]; Yrest[fr_, c] = lu.solve(Af.T @ (w * b))
    Dy = np.stack([Yrest[T[:, 1]] - Yrest[T[:, 0]], Yrest[T[:, 2]] - Yrest[T[:, 0]], Yrest[T[:, 3]] - Yrest[T[:, 0]]], 2)
    lam_rest = np.linalg.norm(np.einsum('tij,tjk,tk->ti', Dy, np.linalg.inv(Dm0), fb), axis=1)
    for r, sr in s_mus.items():
        mk = (dom2 == r) & (frac[:, r] > 0); wr = vol[mk] * frac[mk, r]
        say('active strain %s: target fibre ratio %.4f, compatible rest shape gives %.4f' % (names[r], sr, float((wr * lam_rest[mk]).sum() / wr.sum())))
    say('rest shape: %d inverted rest tets, max node shift %.2f mm' % (int((np.linalg.det(Dy) <= 0).sum()), 1e3 * float(np.linalg.norm(Yrest - X0, axis=1).max())))
m = tetmesh(X0, T); label_surface(m); label_triangle_orient(m); m = flip_inward_triangles(m)
StableNeoHookean().apply_to(m, ElasticModuli.lame(float(lam.mean()), float(mu.mean())) if hasattr(ElasticModuli, 'lame') else ElasticModuli.youngs_poisson(1e4, 0.45), rho)
view(m.tetrahedra().find('mu'))[:] = mu.reshape(-1, 1) if view(m.tetrahedra().find('mu')).ndim == 2 else mu
view(m.tetrahedra().find('lambda'))[:] = lam.reshape(-1, 1) if view(m.tetrahedra().find('lambda')).ndim == 2 else lam
SoftPositionConstraint().apply_to(m, float(env('STRENGTH', 100.0))); FiniteElementExternalForce().apply_to(m, np.zeros(3))
isc = view(m.vertices().find('is_constrained')); isc[:] = (pin >= 0).astype(isc.dtype).reshape(isc.shape)
obj = scene.objects().create('thigh')
if Yrest is None: obj.geometries().create(m)
else:
    mr = tetmesh(Yrest, T); label_surface(mr); label_triangle_orient(mr); mr = flip_inward_triangles(mr)       # the rest geometry needs the same material
    StableNeoHookean().apply_to(mr, ElasticModuli.lame(float(lam.mean()), float(mu.mean())), rho)
    for a_, v_ in (('mu', mu), ('lambda', lam)): vw = view(mr.tetrahedra().find(a_)); vw[:] = v_.reshape(vw.shape)
    obj.geometries().create(m, mr)
# ---- muscle effort: active tension along the fibres, as nodal forces (libuipc ignores material changes during a run).
# Per muscle tet: first Piola stress P = a * sigma_max * fl(lambda) * share * (n (x) f0), n = F f0 / lambda the deformed
# fibre, lambda its stretch, fl = exp(-((lambda - 1) / w)^2) with w = muscle.active.fl_halfwidth and the rest pose taken as
# optimal length; sigma_max = muscle.active.sigma_max; a = the tet's fraction-weighted R2 effort of its muscles.
if ACT is not None:
    A_ = np.load(ACT); anm = [str(x) for x in A_['names']]; act = A_['activation']; ta_ = np.arange(len(act)) / float(A_['fps']) - F0 / fps
    from r3_effort_map import myo_columns
    mcols = myo_columns([names[r] for r in mus], anm)
    SMAX, WFL = P['muscle.active.sigma_max'], P['muscle.active.fl_halfwidth']
    mt = np.flatnonzero(FMs > 0); f0 = Lt['fib'].astype(np.float64)[mt]; f0 /= np.maximum(np.linalg.norm(f0, axis=1, keepdims=True), 1e-12)
    Dinv_m = np.linalg.inv(Dm0[mt]); V0m = vol[mt]; share = (FMs / np.maximum(soft, 1e-12))[mt]; Wm = frac[mt][:, mus] / FMs[mt, None]; Tm = T[mt]
    say('active tension on %d muscle tets, sigma_max %.0f Pa, fl half-width %.2f' % (len(mt), SMAX, WFL))
def tet_effort(ts):
    a_m = np.array([np.mean([np.interp(ts, ta_, act[:, c]) for c in cs]) if cs else 0.0 for cs in mcols]); return Wm @ a_m
def active_forces(q, ts):
    a = tet_effort(ts); Ds = np.stack([q[Tm[:, 1]] - q[Tm[:, 0]], q[Tm[:, 2]] - q[Tm[:, 0]], q[Tm[:, 3]] - q[Tm[:, 0]]], 2); Fd = Ds @ Dinv_m
    fd = np.einsum('tij,tj->ti', Fd, f0); lam_ = np.linalg.norm(fd, axis=1); n_ = fd / lam_[:, None]
    s_ = a * SMAX * np.exp(-((lam_ - 1) / WFL) ** 2) * share
    Pk = s_[:, None, None] * n_[:, :, None] * f0[:, None, :]                       # first Piola (n x f0)
    Hm = -V0m[:, None, None] * Pk @ np.transpose(Dinv_m, (0, 2, 1))                 # forces on nodes 1..3 as columns
    out = np.zeros((len(X0), 3))
    for j in range(3): np.add.at(out, Tm[:, j + 1], Hm[:, :, j])
    np.add.at(out, Tm[:, 0], -Hm.sum(2)); out[pin >= 0] = 0.0; return out
# ---- fibre-length target (LENTARGET=<r3_quad_1d json>, needs KNEE): the "corrected B" of reverse-causation.md section 6.
# Per quadriceps muscle, a soft target on its mean fibre stretch (volume x fraction weighted over the tets it dominates):
# at effort onset (RAMP + SETTLE s) the passive mean stretch is recorded, and the target becomes that times the 1-D model's
# fibre ratio (working / resting fibre length at this knee angle), reached over EFF_RAMP s.  Energy 1/2 k V_m (mean - target)^2,
# so each tet gets fibre stress k (mean - target) x its fraction (no extra tension on top: the 1-D force is already in the
# target).  k = the 1-D tendon stiffness (stress per unit fibre strain), but no more than the explicit-step limit for the
# muscle's lowest stretch mode, rho L^2 / (6 dt^2) (omega dt = 1; L = muscle length along its fibres): libuipc takes this
# force explicitly.  Below the tendon value the target is held less stiffly, so the achieved stretch is reported.
LEN = env('LENTARGET'); QSTAT = None
if KNEE is not None:
    from r3_effort_map import myo_columns
    QN = ['vaslat_l', 'vasmed_l', 'vasint_l', 'recfem_l']; dom_ = Lt['dom']; QSTAT = []
    for c, r in zip(myo_columns([names[r] for r in mus], QN), mus):
        if not c: continue
        S = np.flatnonzero((dom_ == r) & (frac[:, r] > 0)); f_ = Lt['fib'].astype(np.float64)[S]; f_ /= np.maximum(np.linalg.norm(f_, axis=1, keepdims=True), 1e-12)
        w = vol[S] * frac[S, r]; mf = (f_ * w[:, None]).sum(0); mf /= np.linalg.norm(mf); pr = X0[T[S]].mean(1) @ mf; Lm = float(np.quantile(pr, 0.98) - np.quantile(pr, 0.02))
        QSTAT.append(dict(name=names[r], myo=QN[c[0]], S=S, f0=f_, w=w, W=float(w.sum()), Dinv=np.linalg.inv(Dm0[S]), L=Lm))
    def mean_stretch(q, Q):
        Ds = np.stack([q[T[Q['S'], 1]] - q[T[Q['S'], 0]], q[T[Q['S'], 2]] - q[T[Q['S'], 0]], q[T[Q['S'], 3]] - q[T[Q['S'], 0]]], 2) @ Q['Dinv']
        fd = np.einsum('tij,tj->ti', Ds, Q['f0']); l_ = np.linalg.norm(fd, axis=1); return float((Q['w'] * l_).sum() / Q['W']), fd / l_[:, None]
    T_ON = RAMP + float(env('SETTLE', 0.3)); T_ER = float(env('EFF_RAMP', 0.2))
    if LEN is not None:
        row1 = next(r_ for r_ in json.load(open(LEN))['rows'] if abs(r_['knee_deg'] - float(KNEE)) < 1e-6)['muscles']
        for Q in QSTAT:
            Q['ratio'] = row1[Q['myo']]['fibre_ratio']; Q['k'] = min(row1[Q['myo']]['k_stress_Pa'], rho * Q['L'] ** 2 / (6 * dt ** 2)); Q['k_tendon'] = row1[Q['myo']]['k_stress_Pa']
            say('length target %s: fibre ratio %.4f, k %.3g Pa (tendon %.3g, step limit %.3g), %d tets, L %.1f mm' % (Q['name'], Q['ratio'], Q['k'], Q['k_tendon'], rho * Q['L'] ** 2 / (6 * dt ** 2), len(Q['S']), 1e3 * Q['L']))
def len_forces(q, ts):
    out = np.zeros((len(X0), 3))
    if LEN is None or ts < T_ON: return out
    for Q in QSTAT:
        lb, n_ = mean_stretch(q, Q)
        if 'passive' not in Q: Q['passive'] = lb
        u = min((ts - T_ON) / T_ER, 1.0) if T_ER > 0 else 1.0; Q['target'] = Q['passive'] * (1 + u * (Q['ratio'] - 1))
        s_ = Q['k'] * (lb - Q['target']) * frac[Q['S'], names.index(Q['name'])]
        Pk = s_[:, None, None] * n_[:, :, None] * Q['f0'][:, None, :]; Hm = -vol[Q['S']][:, None, None] * Pk @ np.transpose(Q['Dinv'], (0, 2, 1)); Tm_ = T[Q['S']]
        for j in range(3): np.add.at(out, Tm_[:, j + 1], Hm[:, :, j])
        np.add.at(out, Tm_[:, 0], -Hm.sum(2))
    out[pin >= 0] = 0.0; return out
step_box = [0]
def animate(info):
    s = step_box[0]; ts = (s + 1) * dt - K0 / fps
    geo = info.geo_slots()[0].geometry()
    aim = view(geo.vertices().find('aim_position')); out = X0.copy()
    for k in range(3):
        Rk, tk = seg(k, ts); mk = pin == k; out[mk] = X0[mk] @ Rk.T + tk
    aim[:] = out.reshape(aim.shape)
    ef = view(geo.vertices().find('external_force')); f = np.zeros_like(X0)
    for k in range(3):
        Rk, _ = seg(k, ts); mk = free & (ngrp == k); f[mk] = mass[mk, None] * (G - Rk @ G)[None]
    if ACT is not None and ts >= 0: f += active_forces(view(geo.positions()).reshape(-1, 3), ts)
    if LEN is not None: f += len_forces(view(geo.positions()).reshape(-1, 3).astype(np.float64), ts)
    ef[:] = f.reshape(ef.shape)
    step_box[0] += 1
scene.animator().insert(obj, animate)
t0 = time.time(); world.init(scene); say('init %.1f s, valid %s' % (time.time() - t0, world.is_valid()))
if not world.is_valid(): sys.exit(1)
et, eb = Lt['emb_t'], Lt['emb_b']; dom = Lt['dom']
COMP = {'quadriceps': ('Rectus femoris', 'Vastus'), 'hamstrings': ('biceps femoris', 'Semitendinosus', 'Semimembranosus'), 'adductors': ('Adductor', 'Gracilis'),
        'gluteals': ('Gluteus',), 'calf': ('gastrocnemius', 'Soleus')}
CARRY = {'quadriceps': 1, 'hamstrings': 1, 'adductors': 1, 'gluteals': 0, 'calf': 2}
cnodes = {c: np.setdiff1d(np.unique(T[np.isin(dom, [r for r in mus if any(k.lower() in names[r].lower() for k in keys)])]), pidx) for c, keys in COMP.items()}
frames, rows, comp_rel, qs, qrow = [], [], [], [], []; SAVEQ = env('SAVEQ') == '1'; out_every = int(env("OUTEVERY", NSUB // 2)); tstep = []
for s in range(1, int(round((K0 + NT) * NSUB))):
    t1 = time.time(); world.advance(); world.retrieve(); tstep.append(time.time() - t1)
    if s % int(env('LOGEVERY', 20)) == 0: say('step %d: %.2f s per step (last 20)' % (s, float(np.mean(tstep[-20:]))))
    ts = s * dt - K0 / fps
    if s % out_every or ts < 0: continue
    q = view(scene.geometries().find(obj.geometries().ids()[0])[0].geometry().positions()).reshape(-1, 3).astype(np.float64)
    frames.append((eb[:, :, None] * q[T[et]]).sum(1).astype(np.float32)); rel = {}
    if SAVEQ: qs.append(q.astype(np.float32))
    if QSTAT is not None:
        aimq = np.zeros_like(X0)
        for k in range(3):
            Rk, tk = seg(k, ts); mk = pin == k; aimq[mk] = X0[mk] @ Rk.T + tk
        qrow.append(dict(t=round(ts, 4), drift_mm=round(1e3 * float(np.linalg.norm(q[pin >= 0] - aimq[pin >= 0], axis=1).max()), 3),
                         **{Q['myo']: dict(mean_stretch=round(mean_stretch(q, Q)[0], 5), target=round(Q.get('target', float('nan')), 5)) for Q in QSTAT}))
    for c, nd in cnodes.items():
        Rk, tk = seg(CARRY[c], ts); rel[c] = (q[nd].mean(0) - tk) @ Rk - X0[nd].mean(0)
    comp_rel.append(rel)
    if len(frames) % 30 == 1:
        Ds = np.stack([q[T[:, 1]] - q[T[:, 0]], q[T[:, 2]] - q[T[:, 0]], q[T[:, 3]] - q[T[:, 0]]], 2); Jd = np.linalg.det(Ds @ np.linalg.inv(Dm0))
        r = dict(t=round(ts, 3), inverted=int((Jd <= 0).sum()), volume=float((Jd * vol).sum() / vol.sum()), comp_mm={c: round(1e3 * float(np.linalg.norm(v)), 2) for c, v in rel.items()},
                 step_s_median=round(float(np.median(tstep[-out_every * 30:])), 3), elapsed_s=round(time.time() - t0, 1))
        rows.append(r); say(json.dumps(r))
FR = np.array(frames); CR = {c: np.array([r[c] for r in comp_rel]) for c in COMP}
np.savez_compressed(os.path.join(OUT, 'r3_uipc.npz'), **({'q': np.array(qs)} if SAVEQ else {}), skin=FR, F=Lt['skin_F'], rest=Lt['skin_rest'], fps_out=fps * NSUB / out_every, **{'comp_' + c: v for c, v in CR.items()})
json.dump(dict(lattice=LAT, nodes=int(len(X0)), tets=int(len(T)), dt=dt, K_over_G=KG, skin_mu_eff=SKIN_MU, density=rho, step_s_median=float(np.median(tstep)), rows=rows, knee=KNEE, quad=qrow,
               quad_setup=[{k_: v for k_, v in Q.items() if k_ in ('name', 'myo', 'L', 'ratio', 'k', 'k_tendon', 'passive')} for Q in (QSTAT or [])]),
          open(os.path.join(OUT, 'r3_uipc.json'), 'w'), indent=1)
say('done: %d output frames, %.0f s, %.2f s per step' % (len(FR), time.time() - t0, float(np.median(tstep))))
