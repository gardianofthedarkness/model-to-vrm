"""The whole leg with no simulation: bones move as the published model moves them, muscles take their derived shape, and
everything else (fat, skin, any muscle without a derived shape) is passive: it envelops whatever is inside.
  1. Bones: pelvis and thigh from the drive; shin and kneecap from the OpenSim model's knee and kneecap curves (r3_osim),
     the model's bones fitted to the elf's.
  2. Smooth carry: harmonic blend of the four bones over the lattice (the kneecap gets its own share: lattice nodes pinned
     to the shank group that lie on the kneecap).
  3. Muscles with a model counterpart: derived shape (r3_muscle_shape), centre line carried by the smooth blend, its
     shank-side share handed to the bodies the model's muscle path attaches to there.
  4. Envelope: the lattice displacement on top of the smooth carry is fixed where the inside is known (bone nodes: none;
     nodes of shaped muscles: what the muscle's shape map gives there) and harmonic elsewhere (Laplace on the lattice:
     the passive fill). Skin and passive muscles ride the lattice.
Muscle matching: the model muscle whose name abbreviates the elf muscle's anatomical name (several parts, e.g. gluteus
maximus 1-3: the one whose rest path, placed on the elf, lies closest along it); none: the muscle stays passive.
  E:\\splat\\.venv-sim\\Scripts\\python.exe r3_leg_envelope.py <lattice> <real_size json> <osim> <frames dir>
env: MUSCLES (all | atlas names joined by ';') KNEE RAMP HOLD FD GEOM PANELS (effort | skin) PANELS (effort | skin | contact) VIEW (front | side | back) NORENDER"""
import sys, os, json, numpy as np, pyvista as pv, trimesh, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r3_bones import drive
import r3_flesh_split as fs, r3_osim as ro
from r3_muscle_shape import MuscleShape
LAT, RSJ, OSIM, OUTD = sys.argv[1:5]; env = os.environ.get; os.makedirs(OUTD, exist_ok=True)
s = json.load(open(RSJ))['robust_scale']
L = np.load(LAT); X0, T, pin = L['X'].astype(float), L['T'], L['pin']; et, eb, SR = L['emb_t'], L['emb_b'], L['skin_rest'].astype(float)
ins = eb.min(1) >= -0.25; Ft = L['skin_F'][ins[L['skin_F']].all(1)]
rn = [str(x) for x in L['region_names']]; rk = [str(x) for x in L['region_kind']]; SD = rn[0][-1]
FD = env('FD', r'E:\figures\elf_pipe\anatomy_dense')
seg0, NT, fps, _, note, tend = drive(FD, 'none', 'none', env); print(note)
R = np.load(os.path.join(FD, 'muscle_repair.npz')); an = [str(x) for x in np.load(os.path.join(FD, 'atlas_warp.npz'))['names']]
V, OB = R['V'].astype(float), R['obj']
def part(F, names):
    f_ = F[np.isin(OB[F], [an.index(x) for x in names]).all(1)]; uu, ii = np.unique(f_, return_inverse=True); return V[uu], ii.reshape(-1, 3)
def samples(F, names, n=20000):
    v_, f_ = part(F, names); return trimesh.sample.sample_surface(trimesh.Trimesh(v_, f_, process=False), n)[0]
# ---- 1. bones: the published model's chain on the elf
Mo = ro.Model(OSIM); KC = 'knee_angle_' + SD; FEM, TIB, PAT = 'femur_' + SD, 'tibia_' + SD, 'patella_' + SD
BODY = {'pelvis': ['Hip bone.' + SD], FEM: ['Femur.' + SD], TIB: ['Tibia.' + SD, 'Fibula.' + SD], PAT: ['Patella.' + SD]}
GRP = {'pelvis': 0, FEM: 1, TIB: 2, PAT: 3}
np.random.seed(0); BS = {b: samples(R['F_bone'], n_) for b, n_ in BODY.items()}
regs, ferr, MS = ro.fit_bodies(Mo, env('GEOM', os.path.join(os.path.dirname(OSIM), '..', 'osim_geom')), BS, children=[(FEM, TIB, KC), (FEM, PAT, KC)])
Pl = ro.Placed(Mo, regs); q0, qerr = Pl.rest_coord(FEM, TIB, KC, MS[TIB])
print('model bones on the elf: fit %s mm, scales %s; rest knee %.1f deg' % ({b: round(e * s * 1e3, 1) for b, e in ferr.items()},
      {b: round(v * s, 3) for b, v in Pl.s.items()}, np.degrees(q0)))
Dk = Pl.motion(FEM, TIB, {KC: q0 + 1e-4}, {KC: q0}); ak = Ro.from_matrix(Dk[:3, :3]).as_rotvec(); ak /= np.linalg.norm(ak)
def qk(t):
    lo, hi = Mo.coords[KC]['range']; return float(np.clip(q0 + Ro.from_matrix(seg0(1, t)[0].T @ seg0(2, t)[0]).as_rotvec() @ ak, lo, hi))
def seg(k, t):
    if k < 2: return seg0(k, t)
    R1, t1 = seg0(1, t); D = Pl.motion(FEM, (TIB, PAT)[k - 2], {KC: qk(t)}, {KC: q0}); return R1 @ D[:3, :3], R1 @ D[:3, 3] + t1
def group(body): return GRP[ro.nearest_placed(Pl, body)]
# ---- 2. smooth carry over four bones: shank-pinned lattice nodes on the kneecap become kneecap nodes
pin4 = pin.copy(); sh = np.flatnonzero(pin == 2)
dp = cKDTree(BS[PAT]).query(X0[sh])[0]; dt = cKDTree(BS[TIB]).query(X0[sh])[0]; pin4[sh[dp < dt]] = 3
print('lattice nodes on the kneecap: %d (of %d shank nodes)' % ((pin4 == 3).sum(), len(sh)))
Wb = fs.smooth_carry_weights(X0, T, pin4); Wold = fs.smooth_carry_weights(X0, T, pin)
grid = pv.UnstructuredGrid(np.c_[np.full(len(T), 4), T].ravel(), np.full(len(T), pv.CellType.TETRA, dtype=np.uint8), X0)
def embed(Q):
    cell = grid.find_containing_cell(Q); o = cell < 0
    if o.any(): cell[o] = grid.find_closest_cell(Q[o])
    Tc = X0[T[cell]]; B = np.linalg.solve(np.stack([Tc[:, 1] - Tc[:, 0], Tc[:, 2] - Tc[:, 0], Tc[:, 3] - Tc[:, 0]], 2), (Q - Tc[:, 0])[:, :, None])[:, :, 0]
    B = np.clip(np.c_[1 - B.sum(1), B], 0, None); B /= B.sum(1, keepdims=True); return T[cell], B
# ---- 3. muscles
names = [r for r, k in zip(rn, rk) if k == 'muscle'] if env('MUSCLES', 'all') == 'all' else env('MUSCLES').split(';')
def rest_path(mn):
    m_ = Mo.muscles[mn]
    def place(b, L_):
        E_, sc = ro.placed_frame(Pl, b); return np.array([(E_ @ np.r_[sc * l, 1])[:3] for l in L_])
    def wrap(nm):
        b, w = Mo.wrap_object(nm); E_, sc = ro.placed_frame(Pl, b); H = w['H'].copy(); H[:3, 3] *= sc; return E_ @ H, w['r'] * sc
    return Mo.path(mn, place, wrap)
side = [m for m in Mo.muscles if m.endswith('_' + SD)]
paths = {m: rest_path(m) for m in side}
def polyline_dist(Q, Pp):
    a_, b_ = Pp[:-1], Pp[1:]; d_ = b_ - a_; f_ = np.clip(((Q[:, None] - a_[None]) * d_[None]).sum(2) / np.maximum((d_ ** 2).sum(1), 1e-30)[None], 0, 1)
    return np.linalg.norm(Q[:, None] - (a_[None] + f_[:, :, None] * d_[None]), axis=2).min(1)
import re
def abbreviates(short, full):
    """OpenSim names abbreviate the anatomical name: prefixes of its words, in any order (recfem = REctus FEMoris, bflh =
    Biceps Femoris Long Head); a trailing part label (digits or a capitalised word: glmax2, addmagDist) names a part."""
    base = re.sub(r'(\d+|[A-Z][a-z]*)$', '', short.rsplit('_', 1)[0]).lower()
    words = re.findall(r'[a-z]+', full.lower().rsplit('.', 1)[0])
    def go(rest, used):
        if not rest: return True
        return any(go(rest[k:], used | {i}) for i, w in enumerate(words) if i not in used
                   for k in range(len(rest), 0, -1) if w.startswith(rest[:k]))
    return bool(base) and go(base, frozenset())
mus = []
for nm in names:
    Pm, Fm = part(R['F_muscle'], [nm]); tree = cKDTree(Pm); Sh = MuscleShape(Pm, 0.0); cands = []
    if np.einsum('ij,ij->i', Pm[Fm[:, 0]], np.cross(Pm[Fm[:, 1]], Pm[Fm[:, 2]])).sum() < 0: Fm = Fm[:, ::-1].copy()   # outward faces
    for mn in paths:                                                    # among name matches, the part whose path lies along it
        if abbreviates(mn, nm):
            Pp = paths[mn][0]; ps = np.concatenate([np.linspace(Pp[i_], Pp[i_ + 1], 8) for i_ in range(len(Pp) - 1)])
            cands.append((0.5 * (polyline_dist(Sh.C, Pp).mean() + tree.query(ps)[0].mean()), mn))
    mus.append(dict(name=nm, P=Pm, F=Fm, osim=min(cands)[1] if cands else None))
for ent in mus:
    nm, Pm, best = ent['name'], ent['P'], (None, ent['osim']) if ent['osim'] else None
    if best:
        mel = next(x for x in Mo.muscles[best[1]]['el'].iter('pennation_angle_at_optimal'))
        ent['shape'] = MuscleShape(Pm, float(mel.text)); Sh = ent['shape']
        Pp, kn = paths[best[1]]; ap = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pp, axis=0), axis=1))]
        jn = np.argmin(np.stack([polyline_dist(Sh.C, Pp[i_:i_ + 2]) for i_ in range(len(Pp) - 1)], 1), 1)
        a_, d_ = Pp[jn], Pp[jn + 1] - Pp[jn]; aC = ap[jn] + np.clip(((Sh.C - a_) * d_).sum(1) / (d_ ** 2).sum(1), 0, 1) * np.linalg.norm(d_, axis=1)
        tc, bc = embed(Sh.C); Wc = (bc[:, :, None] * Wb[tc]).sum(1)
        pb = [group(p_['body']) for p_ in Mo.muscles[best[1]]['points']]; ks = [i_ for i_, g_ in enumerate(pb) if g_ >= 2]
        if ks:                                                            # shank-side share -> the path's shank-side bodies
            shs = Wc[:, 2] + Wc[:, 3]; Wc[:, 2:] = 0; aK = ap[kn[ks]]
            for g_ in sorted({pb[i_] for i_ in ks}): Wc[:, g_] = shs * np.interp(aC, aK, [1.0 if pb[i_] == g_ else 0.0 for i_ in ks])
        ent['Wc'] = Wc; ent['bm'] = Sh.bind(Pm)
    print('%-34s -> %s' % (nm, ent['osim'] or 'passive'))
# lattice nodes of each shaped muscle: nodes of the tets it dominates, a node shared by several going to the one with most
# volume around it
fr = L['frac'].astype(float); own = np.zeros((len(X0), len(rn)))
for c in range(4): np.add.at(own, T[:, c], fr)
shaped = [m for m in mus if 'shape' in m]; ri = {m['name']: rn.index(m['name']) for m in shaped if m['name'] in rn}
cand = np.array([ri[m['name']] for m in shaped if m['name'] in ri]); fixed = np.zeros(len(X0), int) - 1
if len(cand):
    best_r = cand[own[:, cand].argmax(1)]; isdom = own[np.arange(len(X0)), best_r] >= own.max(1)
    for m in shaped:
        if m['name'] in ri:
            nd = np.flatnonzero(isdom & (best_r == ri[m['name']]) & (pin4 < 0)); m['nodes'] = nd; m['bn'] = m['shape'].bind(X0[nd]); fixed[nd] = 1
            print('   %s: %d lattice nodes' % (m['name'], len(nd)))
# ---- 4. envelope: harmonic displacement over the lattice, fixed on bone nodes (zero) and shaped-muscle nodes
E_ = np.unique(np.sort(np.concatenate([T[:, [a, b]] for a in range(4) for b in range(a + 1, 4)]), axis=1), axis=0)
A_ = sp.coo_matrix((np.ones(len(E_)), (E_[:, 0], E_[:, 1])), shape=(len(X0),) * 2).tocsr(); A_ = A_ + A_.T
Lp = sp.diags(np.asarray(A_.sum(1)).ravel()) - A_; fx = (pin4 >= 0) | (fixed >= 0); fr_ = ~fx
LU = spl.splu(Lp[fr_][:, fr_].tocsc()); Lfc = Lp[fr_][:, fx]
def carry_pts(W_, Q, t):
    return sum(W_[:, k:k + 1] * (Q @ seg(k, t)[0].T + seg(k, t)[1]) for k in range(W_.shape[1]))
def frame(t, a):
    Cn = fs.carry_nodes(X0, Wb, seg, t); D = np.zeros_like(X0); out = {}
    for m in mus:
        if 'shape' not in m: continue
        Rs = [seg(k, t) for k in range(4)]; Wc = m['Wc']
        Cx = sum(Wc[:, k:k + 1] * (m['shape'].C @ Rs[k][0].T + Rs[k][1]) for k in range(4))
        Mx = sum(Wc[:, k, None, None] * Rs[k][0][None] for k in range(4)); U_, _, Vt_ = np.linalg.svd(Mx); Rl = U_ @ Vt_
        Xm, inf = m['shape'].pose(Cx, Rl, a, m['bm']); out[m['name']] = (Xm, inf)
        if len(m.get('nodes', [])): D[m['nodes']] = m['shape'].pose(Cx, Rl, a, m['bn'])[0] - Cn[m['nodes']]
    D[fr_] = LU.solve(-(Lfc @ D[fx]))
    return Cn + D, out
ts = np.r_[np.arange(NT) / fps, (np.arange(int(round(float(env('RAMP', 0.5)) * fps)) + 1)[::-1]) / fps][::int(env('STEP', 1))]; n = len(ts)
skin_e = (et, eb); vol = lambda X, F: abs(np.einsum('ij,ij->i', X[F[:, 0]], np.cross(X[F[:, 1]], X[F[:, 2]])).sum()) / 6
pas = [(m, embed(m['P'])) for m in mus if 'shape' not in m]
PAN = env('PANELS', 'effort'); acts = (1.0, 1.0) if PAN in ('skin', 'contact') else (0.01, 1.0)
res = [[frame(t, a) for t in ts] for a in acts]
# report: skin change from the old three-bone carry, muscle volumes
sk = lambda Xn: (eb[:, :, None] * Xn[T[et]]).sum(1)
dsk = [np.linalg.norm(sk(res[1][i][0]) - sk(fs.carry_nodes(X0, Wold, seg, t)), axis=1) * s * 1e3 for i, t in enumerate(ts)]
print('skin moved from the old three-bone carry: median %.1f mm, p99 %.1f mm, max %.1f mm' % (np.median(np.concatenate(dsk)), np.percentile(np.concatenate(dsk), 99), max(d.max() for d in dsk)))
for m in shaped:
    vv = np.array([vol(r[1][m['name']][0], m['F']) for r in res[1]]) / vol(m['P'], m['F']); print('   %s volume %.3f..%.3f' % (m['name'], vv.min(), vv.max()))
for m in shaped:
    if len(m.get('nodes', [])):
        dm = max(np.linalg.norm(r[0][m['nodes']] - fs.carry_nodes(X0, Wb, seg, t)[m['nodes']], axis=1).max() for r, t in zip(res[1][::10], ts[::10]))
        print('   %s: its lattice nodes move up to %.1f mm off the smooth carry' % (m['name'], dm * s * 1e3))
def muscle_now(m, Xn, out):
    return out[m['name']][0] if 'shape' in m else (m['pb'][1][:, :, None] * Xn[m['pb'][0]]).sum(1)
import warp as wp
wp.config.quiet = True; wp.init()
@wp.kernel
def _closest(mid: wp.uint64, Q: wp.array(dtype=wp.vec3), rch: float, sgn: wp.array(dtype=float), cp: wp.array(dtype=wp.vec3)):
    i = wp.tid(); q = wp.mesh_query_point_sign_winding_number(mid, Q[i], rch)
    if q.result:
        sgn[i] = q.sign; cp[i] = wp.mesh_eval_position(mid, q.face, q.u, q.v)
    else:
        sgn[i] = 1.0; cp[i] = Q[i]
_WM = {}
def penetration(Xn, out, Sk=None):
    """Per skin vertex: how deep it lies inside a muscle (0 if outside), which muscle, and the closest point on that muscle's
    surface. Inside/outside by generalised winding number (Jacobson et al. 2013), closest point by BVH: NVIDIA Warp's mesh query."""
    Sk = sk(Xn) if Sk is None else Sk; depth = np.zeros(len(Sk)); who = np.full(len(Sk), -1); near = Sk.copy()
    for j_, m in enumerate(mus):
        X_ = muscle_now(m, Xn, out); lo, hi = X_.min(0), X_.max(0); c_ = np.flatnonzero(((Sk >= lo) & (Sk <= hi)).all(1))
        if not len(c_): continue
        if j_ not in _WM:
            pts = wp.array(X_.astype(np.float32), dtype=wp.vec3); _WM[j_] = (pts, wp.Mesh(points=pts, indices=wp.array(m['F'].astype(np.int32).ravel(), dtype=int)))
        pts, wm = _WM[j_]; pts.assign(X_.astype(np.float32)); wm.refit()
        Q = wp.array(Sk[c_].astype(np.float32), dtype=wp.vec3); sg_ = wp.zeros(len(c_), dtype=float); cp = wp.zeros(len(c_), dtype=wp.vec3)
        wp.launch(_closest, dim=len(c_), inputs=[wm.id, Q, float(np.linalg.norm(hi - lo)), sg_, cp])
        inn = sg_.numpy() < 0
        if not inn.any(): continue
        c_ = c_[inn]; cp_ = cp.numpy()[inn].astype(float); d_ = np.linalg.norm(cp_ - Sk[c_], axis=1)
        dpt = d_ > depth[c_]
        if dpt.any(): k_ = c_[dpt]; depth[k_] = d_[dpt]; who[k_] = j_; near[k_] = cp_[dpt]
    return depth, who, near
for m in mus:
    if 'shape' not in m: m['pb'] = embed(m['P'])
# ---- 5. the skin is an elastic sheet on the fat: where a muscle pushes into it (deeper than the atlas already has it at
# rest), it is pushed back out to the muscle's surface and the push spreads over the sheet as a membrane on an elastic
# foundation, (L + diag(1/h^2)) u = 0: L the skin's own Laplacian (1/edge length^2 weights), h the fat under each skin
# vertex at rest (distance to the nearest muscle or bone), so a push fades over about one fat thickness.
SE = np.unique(np.sort(np.r_[L['skin_F'][:, [0, 1]], L['skin_F'][:, [1, 2]], L['skin_F'][:, [2, 0]]], axis=1), axis=0)
wl = 1.0 / np.maximum(np.linalg.norm(SR[SE[:, 0]] - SR[SE[:, 1]], axis=1), 1e-9) ** 2
Ws = sp.coo_matrix((wl, (SE[:, 0], SE[:, 1])), shape=(len(SR),) * 2).tocsr(); Ws = Ws + Ws.T; Ls = sp.diags(np.asarray(Ws.sum(1)).ravel()) - Ws
inner = np.concatenate([m['P'] for m in mus] + [v_ for v_ in BS.values()]); hfat = np.maximum(cKDTree(inner).query(SR)[0], 1e-6)
Ks = (Ls + sp.diags(1.0 / hfat ** 2)).tocsr()
print('fat under the skin at rest: median %.1f mm, 5-95%% %.1f..%.1f mm' % (np.median(hfat) * s * 1e3, *(np.percentile(hfat, [5, 95]) * s * 1e3)))
dep0 = penetration(res[0][0][0], res[0][0][1])[0]
# the other way round: muscle that pokes out through the skin. Only muscle the skin encloses at rest counts (winding number
# of the whole skin, robust in the knee crease); if such a vertex ends up outside, its closest skin face is pushed out along
# its normal (faces turned away from the leg, majority sign) by the distance. Faces on the skin's cut edge never take part.
@wp.kernel
def _side(mid: wp.uint64, Q: wp.array(dtype=wp.vec3), rch: float, d: wp.array(dtype=float), f: wp.array(dtype=int), nr: wp.array(dtype=wp.vec3)):
    i = wp.tid(); q = wp.mesh_query_point_sign_winding_number(mid, Q[i], rch)
    if q.result:
        cp = wp.mesh_eval_position(mid, q.face, q.u, q.v); d[i] = q.sign * wp.length(Q[i] - cp); f[i] = q.face; nr[i] = wp.mesh_eval_face_normal(mid, q.face)
    else:
        d[i] = -1.0e9; f[i] = -1
_fn = np.cross(SR[Ft[:, 1]] - SR[Ft[:, 0]], SR[Ft[:, 2]] - SR[Ft[:, 0]])
FtO = Ft if (np.einsum('ij,ij->i', _fn, SR[Ft].mean(1) - SR[ins].mean(0)) > 0).mean() > 0.5 else Ft[:, ::-1].copy()
_SKP = wp.array(SR.astype(np.float32), dtype=wp.vec3); _SKM = wp.Mesh(points=_SKP, indices=wp.array(FtO.astype(np.int32).ravel(), dtype=int))
def poke(Xn, out, Skin):
    """Per muscle: how far each muscle vertex lies outside the skin (negative = inside), and the skin face and normal."""
    _SKP.assign(Skin.astype(np.float32)); _SKM.refit(); lo, hi = Skin[np.unique(FtO)].min(0), Skin[np.unique(FtO)].max(0); res_ = []
    for m in mus:
        X_ = muscle_now(m, Xn, out); n_ = len(X_); Q = wp.array(X_.astype(np.float32), dtype=wp.vec3)
        d_, f_, nr_ = wp.zeros(n_, dtype=float), wp.zeros(n_, dtype=int), wp.zeros(n_, dtype=wp.vec3)
        wp.launch(_side, dim=n_, inputs=[_SKM.id, Q, float(np.linalg.norm(hi - lo)), d_, f_, nr_]); res_.append((d_.numpy(), f_.numpy(), nr_.numpy().astype(float)))
    return res_
_ed = np.sort(np.r_[FtO[:, [0, 1]], FtO[:, [1, 2]], FtO[:, [2, 0]]], axis=1); _u, _c = np.unique(_ed, axis=0, return_counts=True)
_bv = np.zeros(len(SR), bool); _bv[_u[_c == 1].ravel()] = True; edgeF = _bv[FtO].any(1)       # faces touching the cut edge
pk0 = [np.where(d_ < 0, 0.0, np.inf) for d_, _, _ in poke(res[0][0][0], res[0][0][1], sk(res[0][0][0]))]   # enclosed at rest: 0; others never count
print('muscle vertices enclosed by the skin at rest: %d of %d' % (sum((p_ == 0).sum() for p_ in pk0), sum(len(p_) for p_ in pk0)))
print('skin already inside a muscle at rest (atlas): %d vertices, deepest %.1f mm (kept as they are)' % ((dep0 > 0).sum(), dep0.max() * s * 1e3))
KsLU, _GC = spl.splu(Ks.tocsc()), {}
def gcols(c):
    """Columns of Ks^-1 for skin vertices c (factorised once, cached): u = G lam is the sheet with forces only at c, so
    Ks u = 0 at every free vertex, and G[c] lam = u[c] puts the pushed vertices where they must be."""
    miss = [i for i in c if i not in _GC]
    if miss:
        E = np.zeros((Ks.shape[0], len(miss))); E[miss, np.arange(len(miss))] = 1; Y = KsLU.solve(E)
        for j, i in enumerate(miss): _GC[i] = Y[:, j]
    return np.stack([_GC[i] for i in c], 1)
# ---- skin anchored by the fat: each skin vertex is tied to its closest point on the inner surface at rest (a muscle face,
# or a bone), keeping its rest offset in that surface's own frame; the sheet resists stretching. Energy
#   u' Ls u + sum_i (1/h_i^2) |Sk_i + u_i - target_i|^2   ->   (Ls + diag(1/h^2)) u = diag(1/h^2) (target - Sk)
# (u: skin displacement from the smooth carry Sk), the same matrix as before, factorised once: one solve per frame.
@wp.kernel
def _bind(mid: wp.uint64, Q: wp.array(dtype=wp.vec3), rch: float, d: wp.array(dtype=float), f: wp.array(dtype=int), uu: wp.array(dtype=float), vv: wp.array(dtype=float)):
    i = wp.tid(); q = wp.mesh_query_point_no_sign(mid, Q[i], rch)
    if q.result:
        d[i] = wp.length(Q[i] - wp.mesh_eval_position(mid, q.face, q.u, q.v)); f[i] = q.face; uu[i] = q.u; vv[i] = q.v
    else:
        d[i] = 1.0e9; f[i] = -1
def face_frames(V, F, fi, u_, v_):
    A, B, C = V[F[fi, 0]], V[F[fi, 1]], V[F[fi, 2]]; p_ = u_[:, None] * A + v_[:, None] * B + (1 - u_ - v_)[:, None] * C
    e1 = B - A; e1 /= np.linalg.norm(e1, axis=1, keepdims=True); n_ = np.cross(B - A, C - A); n_ /= np.linalg.norm(n_, axis=1, keepdims=True)
    return p_, np.stack([e1, np.cross(n_, e1), n_], 1)                                       # rows: e1, e2, n
X00, o00, t00 = res[0][0][0], res[0][0][1], ts[0]; Sk0 = sk(X00); best = np.full(len(Sk0), np.inf); anc = [None] * len(Sk0)
Q0 = wp.array(Sk0.astype(np.float32), dtype=wp.vec3); BIND = []
for j_, m in enumerate(mus):
    X_ = muscle_now(m, X00, o00); M_ = wp.Mesh(points=wp.array(X_.astype(np.float32), dtype=wp.vec3), indices=wp.array(m['F'].astype(np.int32).ravel(), dtype=int))
    d_, f_, u_, v_ = wp.zeros(len(Sk0), dtype=float), wp.zeros(len(Sk0), dtype=int), wp.zeros(len(Sk0), dtype=float), wp.zeros(len(Sk0), dtype=float)
    wp.launch(_bind, dim=len(Sk0), inputs=[M_.id, Q0, float(np.ptp(Sk0, 0).max()), d_, f_, u_, v_]); BIND.append((d_.numpy(), f_.numpy(), u_.numpy(), v_.numpy()))
DM = np.array([b_[0] for b_ in BIND]); BB = {b: cKDTree(P_).query(Sk0) for b, P_ in BS.items()}
DB = np.array([BB[b][0] for b in BS]); allD = np.r_[DM, DB]; own = allD.argmin(0); hA = np.maximum(allD.min(0), 1e-9)
OFF = np.zeros_like(Sk0); ownM = own < len(mus)
for j_, m in enumerate(mus):
    w_ = np.flatnonzero(own == j_)
    if not len(w_): continue
    p_, Fr = face_frames(muscle_now(m, X00, o00), m['F'], BIND[j_][1][w_], BIND[j_][2][w_], BIND[j_][3][w_]); OFF[w_] = np.einsum('nij,nj->ni', Fr, Sk0[w_] - p_)
print('skin anchored: %d vertices to muscle faces, %d to bones; fat (anchor distance) median %.1f mm'
      % (ownM.sum(), (~ownM).sum(), np.median(hA) * s * 1e3))
Wf = 1.0 / hfat ** 2
def skin_contact(Xn, out, t):
    tgt = Sk0.copy()
    for j_, m in enumerate(mus):
        w_ = np.flatnonzero(own == j_)
        if not len(w_): continue
        p_, Fr = face_frames(muscle_now(m, Xn, out), m['F'], BIND[j_][1][w_], BIND[j_][2][w_], BIND[j_][3][w_]); tgt[w_] = p_ + np.einsum('nji,nj->ni', Fr, OFF[w_])
    for bi_, b in enumerate(BS):
        w_ = np.flatnonzero(own == len(mus) + bi_)
        if not len(w_): continue
        R0, T0 = seg(GRP[b], t00); R1, T1 = seg(GRP[b], t); tgt[w_] = (Sk0[w_] - T0) @ R0 @ R1.T + T1
    Sk = sk(Xn); U = KsLU.solve(Wf[:, None] * (tgt - Sk)); return Sk + U, 0, 1
SKN, stat = [], []
for k in range(2):
    row = []
    for i, t in enumerate(ts):
        if PAN == 'contact' and k == 0: row.append(sk(res[k][i][0])); continue      # left panel: the skin before the push-out
        Sc, nf, rd = skin_contact(*res[k][i], t); row.append(Sc); stat.append((nf, rd))
    SKN.append(row)
i_b = int(np.argmax([qk(t) for t in ts]))
for ai in (0, 1):
    before = penetration(res[ai][i_b][0], res[ai][i_b][1])[0]; after = penetration(res[ai][i_b][0], res[ai][i_b][1], SKN[ai][i_b])[0]
    print('bent knee, %s: skin deeper in muscles than at rest: before %d vertices (%.1f mm), after %d (%.1f mm)' % (('relaxed', 'working')[ai],
          (before > dep0).sum(), (before - dep0).max() * s * 1e3, (after > dep0 + 1e-9).sum(), max((after - dep0).max(), 0) * s * 1e3))
cmax = max((penetration(res[1][i_b][0], res[1][i_b][1], SKN[0][i_b])[0] - dep0).max(), 1e-9) * s * 1e3
for ai in (0, 1):
    kb_ = np.concatenate([np.nan_to_num(np.maximum(d_ - p0, 0), posinf=0) for (d_, _, _), p0 in zip(poke(res[ai][i_b][0], res[ai][i_b][1], sk(res[ai][i_b][0])), pk0)])
    ka_ = np.concatenate([np.nan_to_num(np.maximum(d_ - p0, 0), posinf=0) for (d_, _, _), p0 in zip(poke(res[ai][i_b][0], res[ai][i_b][1], SKN[ai][i_b]), pk0)])
    print('bent knee, %s: muscle further out of the skin than at rest: before %d vertices (%.1f mm), after %d (%.1f mm)' % (('relaxed', 'working')[ai],
          (kb_ > 0).sum(), kb_.max() * s * 1e3, (ka_ > 0).sum(), ka_.max() * s * 1e3))
json.dump({m['name']: m['osim'] for m in mus}, open(OUTD.rstrip('/\\') + '_match.json', 'w'), indent=1)
if env('DUMP'):                                                       # bent-knee state for offline inspection
    Xb, ob = res[1][i_b]; np.savez(env('DUMP'), SR=SR, Ft=Ft, before=SKN[0][i_b], after=SKN[1][i_b], dep0=dep0, s=s,
        pb=penetration(Xb, ob, SKN[0][i_b])[0], pa=penetration(Xb, ob, SKN[1][i_b])[0],
        MV=np.array([muscle_now(m, Xb, ob) for m in mus], dtype=object), MF=np.array([m['F'] for m in mus], dtype=object),
        MN=np.array([m['name'] for m in mus]),
        kb=np.array([np.nan_to_num(np.maximum(d_ - p0, 0), posinf=0) for (d_, _, _), p0 in zip(poke(Xb, ob, SKN[0][i_b]), pk0)], dtype=object),
        ka=np.array([np.nan_to_num(np.maximum(d_ - p0, 0), posinf=0) for (d_, _, _), p0 in zip(poke(Xb, ob, SKN[1][i_b]), pk0)], dtype=object))
if env('DUMPSEQ'):                                                    # frames up to the bent knee, working panel, for r3_skin_ipc.py
    Fm = np.concatenate([m['F'] + o_ for m, o_ in zip(mus, np.cumsum([0] + [len(m['P']) for m in mus[:-1]]))])
    bpart = [(GRP[b], *part(R['F_bone'], [e_])) for b, nms in BODY.items() for e_ in nms]
    Fb = np.concatenate([f_ + o_ for (_, _, f_), o_ in zip(bpart, np.cumsum([0] + [len(v_) for _, v_, _ in bpart[:-1]]))])
    MS = np.array([np.concatenate([muscle_now(m, res[1][i][0], res[1][i][1]) for m in mus]) for i in range(i_b + 1)])
    BSq = []
    for i in range(i_b + 1):
        BSq.append(np.concatenate([v_ @ seg(g, ts[i])[0].T + seg(g, ts[i])[1] for g, v_, _ in bpart]))
    np.savez_compressed(env('DUMPSEQ'), s=s, t=ts[:i_b + 1], skinF=FtO, skin_carry=np.array([sk(res[1][i][0]) for i in range(i_b + 1)]),
        skin_target=np.array(SKN[1][:i_b + 1]), hfat=hfat, muscles=MS, muscleF=Fm, bones=np.array(BSq), boneF=Fb)
    print('dumped %d frames to %s' % (i_b + 1, env('DUMPSEQ')))
if env('NORENDER'): sys.exit(0)
# ---- render: bones, shaped muscles (red), passive muscles (paler), glass skin
bones = []
for b, nms in BODY.items():
    for e_ in nms:
        v_, f_ = part(R['F_bone'], [e_]); bones.append((GRP[b], pv.PolyData(v_, np.c_[np.full(len(f_), 3), f_].ravel()), v_.copy()))
pv.OFF_SCREEN = True; pl = pv.Plotter(off_screen=True, shape=(1, 2), window_size=(1200, 900), border=False)
fT_ = np.c_[np.full(len(Ft), 3), Ft].ravel(); panels = []
ttl = {'skin': ('Old skin: blend of three bones', 'Skin envelops the inside (full effort)'),
       'contact': ('Before: skin cut by the muscles', 'After: skin pushed out, stretches')}.get(PAN, ('Relaxed', 'Working (full effort)'))
for k in range(2):
    pl.subplot(0, k); skm = pv.PolyData(SR.copy(), fT_); ms_ = []
    skm.point_data['pen'] = np.zeros(len(SR))                  # mm of skin inside a muscle beyond rest: pale = none, magenta = deepest
    from matplotlib.colors import LinearSegmentedColormap
    pl.add_mesh(skm, scalars='pen', clim=[0, cmax], cmap=LinearSegmentedColormap.from_list('pen', ['#e8e4de', '#ffd400', '#ff00c8']), show_scalar_bar=(k == 1),
                scalar_bar_args=dict(title='skin inside muscle (mm)'), opacity=1.0 if PAN == 'contact' else 0.18, smooth_shading=True)   # solid skin: red showing = muscle through skin
    for m in mus:
        mm_ = pv.PolyData(m['P'].copy(), np.c_[np.full(len(m['F']), 3), m['F']].ravel()); ms_.append(mm_)
        pl.add_mesh(mm_, color='#b0574b' if 'shape' in m else '#d9a49a', smooth_shading=True, specular=0.2, specular_power=15)
    bs = [b_.copy() for _, b_, _ in bones]
    for b_ in bs: pl.add_mesh(b_, color='#ece4d0', smooth_shading=True, specular=0.3, specular_power=20)
    pl.add_text(ttl[k], font_size=11, position='upper_left'); panels.append((skm, ms_, bs))
ext = float(np.ptp(SR, 0).max()); Pf_ = bones[1][2]; fc = Pf_.mean(0); fa = np.linalg.eigh(np.cov((Pf_ - fc).T))[1][:, -1]
fwd = BS[PAT].mean(0) - fc; fwd -= (fwd @ fa) * fa; fwd /= np.linalg.norm(fwd)                  # the kneecap's side = front
vdir = np.cross(fa, fwd) if env('VIEW') == 'side' else (-fwd if env('VIEW') == 'back' else fwd)
vdir = vdir / np.linalg.norm(vdir) + np.array([0, 0, 0.0]); foc = np.r_[SR[ins].mean(0)]
bi = np.flatnonzero(penetration(res[1][i_b][0], res[1][i_b][1], SKN[0][i_b])[0] > dep0)
if len(bi):
    rel = SR[bi] - SR[ins].mean(0); print('where (rest leg): %.0f%% behind the leg (away from the kneecap), height %.0f..%.0f%% of the leg from the top'
          % (100 * ((rel @ fwd) < 0).mean(), *(100 * np.percentile((SR[ins][:, 2].max() - SR[bi][:, 2]) / np.ptp(SR[ins][:, 2]), [5, 95]))))
for i, t in enumerate(ts):
    for k in range(2):
        skm, ms_, bs = panels[k]; Xn, out = res[k][i]
        if PAN == 'skin' and k == 0: Xn = fs.carry_nodes(X0, Wold, seg, t)
        skm.points = SKN[k][i] if not (PAN == 'skin' and k == 0) else sk(Xn)
        skm.point_data['pen'][:] = np.maximum(penetration(Xn, out, np.asarray(skm.points))[0] - dep0, 0) * s * 1e3
        for m, mm_ in zip(mus, ms_):
            if 'shape' in m: mm_.points = out[m['name']][0]
        for (m, (tm, bm)), mm_ in zip(pas, [mm_ for m, mm_ in zip(mus, ms_) if 'shape' not in m]):
            mm_.points = (bm[:, :, None] * Xn[tm]).sum(1)
        for (g, _, P0), bb in zip(bones, bs):
            Rg, tg = seg(g, t); bb.points = P0 @ Rg.T + tg
        pl.subplot(0, k); Rf, tf = seg(1, t); c = Rf @ foc + tf
        pl.camera.focal_point = c; pl.camera.position = c + 1.5 * ext * (Rf @ vdir); pl.camera.up = (0, 0, 1)
    pl.add_text('knee %.0f deg' % np.degrees(qk(t)), font_size=9, position='lower_right', name='clock')
    pl.screenshot(os.path.join(OUTD, 'f%05d.png' % i))
pl.close(); print('wrote %d frames' % n)
