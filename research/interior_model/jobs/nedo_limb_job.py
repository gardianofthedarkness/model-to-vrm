# /// script
# dependencies = ["huggingface_hub>=1.0", "warp-lang>=1.10", "trimesh>=4", "pyyaml"]
# ///
"""Zero-shot test of NVIDIA's released NeDO solver (cloth-trained checkpoint, Apache-2.0) on a layered limb:
pinned bone core, muscle, fat. No training. Answers: does a cloth-trained learned solver already handle
volumetric, nearly incompressible, layered tissue moved by a bone, with and without a contracting muscle?

Limb: cylinder radius 5 cm, length 30 cm, horizontal along x, held by its bone (radius 1.25 cm, pinned).
Muscle 1.25-4 cm, fat 4-5 cm. Tet mesh: Kuhn-split cubes of CELL m clipped to the cylinder.
Materials: relaxed muscle shear modulus 3.2 kPa, contracted 13.7 kPa (Fougeron 2020); fat Young's modulus
20 kPa (median hypodermis, arXiv 2201.12258); density 1000 kg/m3; damping_rate 8 and dt 1/120 as in NeDO's
own layered-beam example. Poisson ratio is global in NeDO: run at 0.30, 0.45, 0.49.
Scenarios (2 s each): sag (bone still), swing (bone swings 40 deg about the proximal end, 1 Hz),
swing+contract (same, muscle rest shape shortens along the fibres by up to 25% keeping volume, and stiffens).
Muscle activation is put in as a time-varying rest shape and stiffness: the network only ever sees the gradient.

Per check step (every 24 steps) from the SAME start state: NeDO at 5/10/20/30/60 iterations vs a converged
reference (L-BFGS on the same energy, gradient-only line search), distance in mm and gradient ratio.
Sag also: final shape at 10/30/100 iterations vs the static equilibrium (the test VBD failed: sag depended on
the iteration count).

env: NUS (0.3,0.45,0.49) CELL (0.00625) OUT (nedo_limb_v1) SMOKE (0) NEDO_SHA (pinned commit)
args: <private HF dataset repo for results>; without it results stay in ./OUT
"""
import os, sys, json, time, math, copy, subprocess
T0 = time.time()
def log(*a): print('N %6.0fs' % (time.time() - T0), *a, flush=True)

SMOKE = os.environ.get('SMOKE', '0') == '1'
NUS = [float(v) for v in os.environ.get('NUS', '0.3,0.45,0.49').split(',')]
CELL = float(os.environ.get('CELL', '0.0125' if SMOKE else '0.00625'))
OUT = os.environ.get('OUT', 'nedo_limb_v1')
SHA = os.environ.get('NEDO_SHA', '')
REPO = sys.argv[1] if len(sys.argv) > 1 else None
NEDO = os.environ.get('NEDO_DIR', os.path.abspath('nedo_src'))

if not os.path.isdir(NEDO):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/zhojyu/nedo.git', NEDO], check=True)
    if SHA: subprocess.run(['git', '-C', NEDO, 'checkout', '-q', SHA], check=True)
nedo_sha = subprocess.run(['git', '-C', NEDO, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
try:
    import warp  # noqa
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'warp-lang>=1.10', 'trimesh', 'pyyaml'], check=True)
sys.path.insert(0, NEDO)

import numpy as np, torch
from nedo.config import TetMaterial, PhysicsConfig, SolverConfig, inference_weights, load_checkpoint
from nedo.model import TetModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import Control, State

dev = torch.device('cuda')
gpu = torch.cuda.get_device_name(0)
log('nedo', nedo_sha[:10], 'gpu', gpu, 'cell', CELL, 'nus', NUS, 'smoke', SMOKE)

# ---------- layered limb mesh ----------
R, LEN, RB, RM = 0.05, 0.30, 0.0125, 0.04
def kuhn(nx, ny, nz, h, origin):
    ids = np.arange((nx + 1) * (ny + 1) * (nz + 1)).reshape(nx + 1, ny + 1, nz + 1)
    g = np.stack(np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing='ij'), -1).reshape(-1, 3)
    rest = g * h + origin
    c = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij'), -1).reshape(-1, 3)
    tets = []
    for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        cur = c.copy(); corners = [c]
        for ax in order:
            cur = cur.copy(); cur[:, ax] += 1; corners.append(cur)
        tets.append(np.stack([ids[k[:, 0], k[:, 1], k[:, 2]] for k in corners], 1))
    tets = np.concatenate(tets)
    e = rest[tets[:, 1:]] - rest[tets[:, :1]]
    flip = np.linalg.det(e) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return rest, tets
nr, nl = int(round(2 * R / CELL)), int(round(LEN / CELL))
rest, tets = kuhn(nl, nr, nr, CELL, np.array([0.0, -R, -R]))          # x = limb axis
cen = rest[tets].mean(1)
rc = np.hypot(cen[:, 1], cen[:, 2])
tets = tets[rc <= R]
used = np.unique(tets); remap = -np.ones(len(rest), int); remap[used] = np.arange(len(used))
rest = rest[used]; tets = remap[tets]
cen = rest[tets].mean(1); rc = np.hypot(cen[:, 1], cen[:, 2])
rv = np.hypot(rest[:, 1], rest[:, 2])
pin = rv <= RB + 1e-9
layer = np.where(rc <= RB + CELL * 0.5, 0, np.where(rc <= RM, 1, 2))   # 0 bone, 1 muscle, 2 fat
log('mesh: %d vertices, %d tets, %d pinned, layers bone/muscle/fat %s' % (len(rest), len(tets), pin.sum(), np.bincount(layer, minlength=3).tolist()))

MU_RELAX, MU_CONTRACT, E_FAT, SHORTEN, THETA, PERIOD = 3200.0, 13700.0, 20000.0, 0.25, math.radians(40), 1.0
DT, STEPS, CHECK = 1 / 120, (24 if SMOKE else 240), (12 if SMOKE else 24)
BUDGETS = [5, 10, 20] if SMOKE else [5, 10, 20, 30, 60]
SAG_BUDGETS = [10, 30] if SMOKE else [10, 30, 100]
MAIN_BUDGET = 20

ck = os.path.join(NEDO, 'checkpoints', '2026-12-05.pt')
weights = inference_weights(load_checkpoint(ck))
network = LearnedOptimizer(**weights['config']['network']).to(dev).eval()
network.load_state_dict(weights['network'])

def build(nu):
    e_muscle = 2 * MU_RELAX * (1 + nu)
    scale = np.where(layer == 2, 1.0, e_muscle / E_FAT).astype(np.float32)
    mat = TetMaterial(density=1000.0, young_modulus=E_FAT, poisson_ratio=nu)
    phys = PhysicsConfig(dt=DT, gravity=9.81, damping_rate=8.0, body_contact_stiffness=0.0, cloth_contact_stiffness=0.0)
    scfg = SolverConfig(iterations=MAIN_BUDGET, cuda_graph=False, reuse_contacts=True, dat=False)
    t = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
    model = TetModelBuilder(t(rest), t(tets, torch.long), pinned=t(pin, torch.bool), tet_stiffness_scale=t(scale)).build(mat, phys, filter_rings=2)
    solver = Solver(model, network, torch.empty((0, 3), dtype=torch.long, device=dev), config=scfg, prescribe_pins=True)
    en = solver.energy
    base = dict(dm=en._dm_inv.clone(), vol=model.tet_volume.clone(), scale=t(scale))
    return model, solver, base

rest_t = torch.as_tensor(rest, dtype=torch.float32, device=dev)
pin_idx = torch.as_tensor(np.flatnonzero(pin), device=dev)
free_t = torch.as_tensor(~pin, device=dev)
musc_t = torch.as_tensor(layer == 1, device=dev)
EMPTY = torch.empty((0, 3), device=dev)

def bone_angle(scn, t):
    if scn == 'sag': return 0.0
    ramp = min(1.0, t / 0.25); ramp = ramp * ramp * (3 - 2 * ramp)
    return THETA * ramp * math.sin(2 * math.pi * t / PERIOD)
def activation(scn, t): return 0.5 * (1 - math.cos(2 * math.pi * t / PERIOD)) if scn == 'swing_contract' else 0.0

def pins_at(scn, t):
    a = bone_angle(scn, t); c, s = math.cos(a), math.sin(a)
    p = rest_t[pin_idx]
    x, y = p[:, 0], p[:, 1]
    return torch.stack((c * x - s * y, s * x + c * y, p[:, 2]), 1)        # swing in the vertical plane about x=0

def set_activation(solver, base, a):
    en = solver.energy
    s = 1 - SHORTEN * a; w = 1 / math.sqrt(s)
    sinv = torch.diag(torch.tensor([1 / s, 1 / w, 1 / w], device=dev))
    dm = base['dm'].clone(); dm[musc_t] = dm[musc_t] @ sinv
    en._dm_inv.copy_(dm)
    sc = base['scale'].clone(); sc[musc_t] = sc[musc_t] * (1 + (MU_CONTRACT / MU_RELAX - 1) * a)
    en._volume.copy_(base['vol'] * sc)

def control(scn, t): return Control(EMPTY, EMPTY, pins_at(scn, t))

def run_iters(solver, state, ctl, k):
    solver.prepare(state, ctl)
    for _ in range(k):
        r = solver.iterate(state, ctl, compute_energy=False); solver.accept(state, r)

def grad_free(solver, st, x):
    g = solver.energy.gradient(x, st.inertial, st.positions, None, cloth_pairs=st.collision_snapshot.contacts)
    g = g.clone(); g[~free_t] = 0; return g

TETS = None
def E64(solver, st, z, static=False):
    """NeDO's incremental potential in float64 (same terms: inertia, gravity, Stable Neo-Hookean tets), free vertices z."""
    en, model = solver.energy, solver.model
    x = st.candidate.double().clone(); x[free_t] = z
    m = model.vertex_mass.double(); y = st.inertial.double(); h = model.config.dt
    e = (0.0 if static else 0.5 / (h * h) * (m[:, None] * (x - y) ** 2).sum()) + model.config.gravity * (m * x[:, 1]).sum()
    tt = model.tets
    ds = torch.stack([x[tt[:, k]] - x[tt[:, 0]] for k in (1, 2, 3)], 2)
    F = ds @ en._dm_inv.double()
    mu, lam = en.mu, en.lam
    I = (F * F).sum((1, 2)); J = torch.linalg.det(F)
    return e + (en._volume.double() * (0.5 * mu * (I - 3) + 0.5 * lam * (J - 1 - mu / lam) ** 2 - 0.5 * mu * mu / lam)).sum()

def g64(solver, st, z, static=False):
    z = z.detach().requires_grad_(True)
    with torch.enable_grad():
        e = E64(solver, st, z, static); g, = torch.autograd.grad(e, z)
    return e.detach(), g

def reference(solver, st, iters=30, tol=1e-8, static=False):
    """Newton-CG in float64 on the same energy from the prepared state; pins held. Returns positions, |g|/|g0|, iterations."""
    z = st.candidate.double()[free_t].clone()
    e, g = g64(solver, st, z, static); g0 = max(g.norm().item(), 1e-300)
    for it in range(iters):
        if g.norm().item() <= tol * g0: break
        zz = z.detach().requires_grad_(True)
        with torch.enable_grad():
            gg, = torch.autograd.grad(E64(solver, st, zz, static), zz, create_graph=True)
        hv = lambda v: torch.autograd.grad(gg, zz, v, retain_graph=True)[0]
        d = torch.zeros_like(z); r = -g.clone(); p = r.clone(); rr = (r * r).sum()
        for _ in range(200):                      # CG, stop on negative curvature
            hp = hv(p); php = (p * hp).sum()
            if php <= 0: break
            a = rr / php; d = d + a * p; r = r - a * hp; rn = (r * r).sum()
            if rn.sqrt() <= min(0.5, g.norm().sqrt().item()) * g.norm(): break
            p = r + (rn / rr) * p; rr = rn
        if (d * g).sum() >= 0 or not torch.isfinite(d).all(): d = -g
        t = 1.0; gd = (g * d).sum().item()
        for _ in range(40):
            en_, _ = g64(solver, st, z + t * d, static)
            if en_.item() <= e.item() + 1e-4 * t * gd: break
            t *= 0.5
        step_len = (t * d).abs().max().item(); z = (z + t * d).detach(); e, g = g64(solver, st, z, static)
        if step_len < 1e-9: break                 # moves below a nanometre: converged to float64 noise
    x = st.candidate.clone(); x[free_t] = z.float()
    return x, g.norm().item() / g0, it

def check_energy_match(solver, st):
    z = st.candidate.double()[free_t] + 1e-3 * torch.randn_like(st.candidate.double()[free_t])
    _, g = g64(solver, st, z)
    x = st.candidate.clone(); x[free_t] = z.float()
    gn = grad_free(solver, st, x)[free_t].double()
    return ((g - gn).norm() / g.norm()).item()

def dist_mm(a, b):
    d = (a - b)[free_t].norm(dim=1) * 1000
    return float(d.mean()), float(d.max())

def gratio(solver, st, x, g0):
    return g64(solver, st, x.double()[free_t])[1].norm().item() / g0

results = dict(nedo_commit=nedo_sha, gpu=gpu, cell=CELL, vertices=len(rest), tets=len(tets), pinned=int(pin.sum()),
               dt=DT, steps=STEPS, budgets=BUDGETS, materials=dict(mu_relaxed=MU_RELAX, mu_contracted=MU_CONTRACT, e_fat=E_FAT,
               shorten=SHORTEN, swing_deg=math.degrees(THETA), period=PERIOD), runs=[])
os.makedirs(OUT, exist_ok=True)
surf_saved = {}

for nu in NUS:
    model, solver, base = build(nu)
    faces = model.faces.cpu().numpy()
    for scn in ['sag', 'swing', 'swing_contract']:
        run = dict(nu=nu, scenario=scn, checks=[], nan=None)
        state = State(rest_t.clone(), torch.zeros_like(rest_t))
        frames = []; it_ms = []
        for step in range(1, STEPS + 1):
            t = step * DT; set_activation(solver, base, activation(scn, t)); ctl = control(scn, t)
            if step % CHECK == 0:
                ref_st = copy.deepcopy(state); solver.prepare(ref_st, ctl)
                g0 = g64(solver, ref_st, ref_st.candidate.double()[free_t])[1].norm().item()
                if step == CHECK: run['energy_match_rel'] = check_energy_match(solver, ref_st); log('energy copy vs NeDO gradient, relative difference %.2e' % run['energy_match_rel'])
                xr, rel, nit = reference(solver, ref_st)
                moved = dist_mm(xr, state.positions)[0]
                row = dict(step=step, t=round(t, 4), ref_rel_grad=rel, ref_iters=nit, step_motion_mm=moved, budgets={})
                for k in BUDGETS:
                    st = copy.deepcopy(state); run_iters(solver, st, ctl, k)
                    mean, mx = dist_mm(st.candidate, xr)
                    row['budgets'][k] = dict(mean_mm=mean, max_mm=mx, rel_grad=gratio(solver, ref_st, st.candidate, g0),
                                             nan=bool(not torch.isfinite(st.candidate).all()))
                run['checks'].append(row)
                log('nu %.2f %-14s step %3d  motion %.3f mm  ref %.1e/%d  ' % (nu, scn, step, moved, rel, nit) +
                    ' '.join('k%d %.3f/%.3f' % (k, v['mean_mm'], v['max_mm']) for k, v in row['budgets'].items()))
            torch.cuda.synchronize(); ts = time.time()
            solver.prepare(state, ctl)
            for _ in range(MAIN_BUDGET):
                r = solver.iterate(state, ctl, compute_energy=False); solver.accept(state, r)
            torch.cuda.synchronize(); it_ms.append((time.time() - ts) * 1000 / MAIN_BUDGET)
            solver.finish(state)
            if not torch.isfinite(state.positions).all(): run['nan'] = step; log('NaN at step', step); break
            if step % 4 == 0: frames.append(state.positions.cpu().numpy().astype(np.float32))
        run['ms_per_iteration_median'] = float(np.median(it_ms))
        np.savez_compressed(os.path.join(OUT, 'roll_nu%.2f_%s.npz' % (nu, scn)), positions=np.stack(frames) if frames else np.zeros((0, len(rest), 3)),
                            faces=faces, layer_v=np.where(pin, 0, 1), dt=DT * 4, rest=rest.astype(np.float32))
        if scn == 'sag':                          # iteration-count dependence vs static equilibrium
            st = State(rest_t.clone(), torch.zeros_like(rest_t)); ctl = control('sag', 0.0); set_activation(solver, base, 0.0)
            solver.prepare(st, ctl); xr, rel, outer = reference(solver, st, iters=60, static=True)   # static equilibrium: gravity + tissue only
            st.positions = xr.clone()
            static = st.positions.clone()
            sag = {}
            for k in SAG_BUDGETS:
                s2 = State(rest_t.clone(), torch.zeros_like(rest_t))
                for step in range(1, STEPS + 1):
                    run_iters(solver, s2, ctl, k); solver.finish(s2)
                    if not torch.isfinite(s2.positions).all(): break
                yd = (s2.positions - rest_t)[free_t][:, 1] * 1000
                mean, mx = dist_mm(s2.positions, static)
                sag[k] = dict(mean_sag_mm=float(-yd.mean()), max_sag_mm=float(-yd.min()), vs_static_mean_mm=mean, vs_static_max_mm=mx,
                              nan=bool(not torch.isfinite(s2.positions).all()))
            ys = (static - rest_t)[free_t][:, 1] * 1000
            run['static'] = dict(mean_sag_mm=float(-ys.mean()), max_sag_mm=float(-ys.min()), outer=outer)
            run['sag_by_budget'] = sag
            log('nu %.2f static sag mean %.3f max %.3f mm | ' % (nu, -ys.mean(), -ys.min()) +
                ' '.join('k%d %.3f/%.3f (off %.3f)' % (k, v['mean_sag_mm'], v['max_sag_mm'], v['vs_static_max_mm']) for k, v in sag.items()))
        results['runs'].append(run)
        json.dump(results, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
    del model, solver; torch.cuda.empty_cache()

results['minutes'] = (time.time() - T0) / 60
json.dump(results, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
log('done in %.1f min' % results['minutes'])
if REPO:
    from huggingface_hub import HfApi
    HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=REPO, repo_type='dataset', commit_message='NeDO zero-shot layered limb test')
    log('uploaded to', REPO, OUT)
