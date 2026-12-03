"""R3 step 1: the elf's left thigh as an embedded lattice (McAdams et al. 2011, "Efficient elasticity for character skinning
with contact and collisions": a regular grid around the skin, materials per cell, the skin embedded).  Built from the GPU
label grid (research/muscle_engine/epack_grid.py: every 0.77 mm cell labelled bone / muscle / fat / outside), so no
conforming tet mesh is needed and thin muscles still count through their volume fraction.

  lattice  cubes of K x K x K label cells (K: compute budget, argument); a cube is kept if any of its cells is inside the
           skin.  Each cube is split into 6 tetrahedra along its main diagonal (Freudenthal / Kuhn), so neighbouring cubes
           share faces.
  material every tet carries its cube's volume fraction of each region (bones, each muscle, fat); the solver mixes the
           tissue laws by these fractions.  Regions of kind 'fascia' (thin sheets, e.g. from the tissue model) mark the cubes
           they cross (fascia_tet); the solver adds the sheet's stiffness there, as it does for the skin.
  input    any label grid in epack_grid.py's format (lab, origin, h, region_names, region_kind with kinds bone / muscle /
           fat / fascia): the atlas route today, the tissue model's output when it is ready.
  fibres   per muscle: the tangent of its rest tube's centre line (slices along the long axis, as r0_flesh.py) at the point
           nearest the tet; each tet keeps the fibre of the muscle with the largest fraction in it.
  bones    a node whose own label cell is bone rides with that bone's group (pelvis: hip bone; thigh: femur; shank: tibia,
           fibula, patella).  Nodes on the faces where the box cuts the body (top, bottom, midline) ride with the group of
           the nearest bone, as the cap in elf_leg_flesh.py.
  skin     the leg's own skin (joined into one surface) embedded: each vertex keeps the tet holding it and its barycentric
           weights.
Writes <out>/r3_lattice_K<K>.npz.
  E:\\splat\\.venv-sim\\Scripts\\python.exe r3_lattice.py <grid_thigh_l.npz> <anatomy_dense dir> <model dir> <out dir> [K]"""
import sys, os, json, time, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'muscle_engine'))
from epack_members import build
GR, FD, MD, OUT = sys.argv[1:5]; K = int(sys.argv[5]) if len(sys.argv) > 5 else 4; os.makedirs(OUT, exist_ok=True)
def say(*a): print('R3L', *a, flush=True)
t0 = time.time()
G = np.load(GR); L = G['lab'].astype(np.int32); h = float(G['h']); o = G['origin']; names = [str(s) for s in G['region_names']]; kind = [str(s) for s in G['region_kind']]
NR = len(names); H = K * h
n = np.ceil(np.array(L.shape) / K).astype(int); Lp = np.full(n * K, -1, np.int32); Lp[:L.shape[0], :L.shape[1], :L.shape[2]] = L
# fractions per cube
cube = Lp.reshape(n[0], K, n[1], K, n[2], K).transpose(0, 2, 4, 1, 3, 5).reshape(-1, K ** 3)
inside = (cube >= 0).any(1); ci = np.flatnonzero(inside); cl = cube[ci]
# thin sheets (kind 'fascia', e.g. from the tissue model): a cube counts as crossed by a sheet if any of its label cells is one
sheet = np.array([k == 'fascia' for k in kind]); fascia_cube = sheet[np.maximum(cl, 0)].any(1) & (cl >= 0).any(1) if sheet.any() else np.zeros(len(ci), bool)
frac = np.zeros((len(ci), NR), np.float32)
for r in range(NR): frac[:, r] = (cl == r).sum(1) / K ** 3
cx, cy, cz = np.unravel_index(ci, n)
say('label grid %s at %.2f mm -> %s cubes of %.2f mm, %d inside the skin' % (list(L.shape), 1e3 * h, n.tolist(), 1e3 * H, len(ci)))
# nodes and Kuhn tets
corner = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
cid = lambda a, b, c: (a * (n[1] + 1) + b) * (n[2] + 1) + c
C8 = np.stack([cid(cx + i, cy + j, cz + k) for i, j, k in corner], 1)            # corner order: index = 4 i + 2 j + k
paths = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]       # the 6 monotone paths from (0,0,0) to (1,1,1)
def ix(v): return 4 * v[0] + 2 * v[1] + v[2]
TL = []
for p in paths:
    v = [0, 0, 0]; seq = [ix(v)]
    for ax in p: v[ax] = 1; seq.append(ix(v))
    TL.append(seq)
Tg = np.concatenate([C8[:, s] for s in TL]); cube_of = np.tile(np.arange(len(ci)), 6)
used, Tn = np.unique(Tg, return_inverse=True); Tn = Tn.reshape(-1, 4)
ii, jj, kk = np.unravel_index(used, n + 1); X = o + H * np.stack([ii, jj, kk], 1).astype(np.float64)
D = np.stack([X[Tn[:, 1]] - X[Tn[:, 0]], X[Tn[:, 2]] - X[Tn[:, 0]], X[Tn[:, 3]] - X[Tn[:, 0]]], 2); det = np.linalg.det(D)
Tn = np.where((det < 0)[:, None], Tn[:, [0, 2, 1, 3]], Tn)
say('%d nodes, %d tets (6 per cube)' % (len(X), len(Tn)))
# bones and cut faces
B = build(FD, MD); V, OB, nid = B['V'], B['OB'], B['nid']
GROUP = {'Hip bone.l': 0, 'Femur.l': 1, 'Tibia.l': 2, 'Fibula.l': 2, 'Patella.l': 2}
lab_at = lambda P: Lp[tuple(np.clip(np.floor((P - o) / h).astype(int), 0, np.array(Lp.shape) - 1).T)]
nl = lab_at(X + 1e-9); pin = np.full(len(X), -1)
for r, nm in enumerate(names):
    if kind[r] == 'bone' and nm in GROUP: pin[nl == r] = GROUP[nm]
bpts = np.concatenate([V[OB == nid[b]] for b in GROUP]); bgrp = np.concatenate([np.full((OB == nid[b]).sum(), g) for b, g in GROUP.items()])
lo_i, hi_i = np.zeros(3), n.astype(float)
onface = np.zeros(len(X), bool)
for ax_ in range(3):
    for side, val in ((0, 0), (1, n[ax_])):
        if (ax_ == 0 and ((B['side'] > 0 and side == 1) or (B['side'] < 0 and side == 0))): continue      # the outer x face is outside the body
        onface |= np.stack([ii, jj, kk], 1)[:, ax_] == val
near_body = np.zeros(len(X), bool); near_body[np.unique(Tn[frac[cube_of].sum(1) > 0])] = True
cut = onface & near_body & (pin < 0); pin[cut] = bgrp[cKDTree(bpts).query(X[cut])[1]]
say('bone nodes %d (pelvis %d, thigh %d, shank %d), cut-face nodes %d' % ((pin >= 0).sum() - cut.sum(), *[(pin == g).sum() for g in range(3)], cut.sum()))
# fibres: centre-line tangent of each muscle's rest tube
mus_idx = [r for r in range(NR) if kind[r] == 'muscle']; S = B['S']; cen_pts, cen_tan, cen_mus = [], [], []
for r in mus_idx:
    P = S[nid[names[r]]][0]; c = P.mean(0); ax = np.linalg.svd(P - c, full_matrices=False)[2][0]; s = (P - c) @ ax
    nb = max(3, int(round((s.max() - s.min()) / (2 * B['thick'][names[r]])))); e = np.linspace(s.min(), s.max() + 1e-9, nb + 1); b_ = np.clip(np.digitize(s, e) - 1, 0, nb - 1)
    cen = np.array([P[b_ == j].mean(0) for j in range(nb) if (b_ == j).any()]); tan = np.gradient(cen, axis=0); tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    cen_pts.append(cen); cen_tan.append(tan); cen_mus.append(np.full(len(cen), r))
cen_pts, cen_tan, cen_mus = np.concatenate(cen_pts), np.concatenate(cen_tan), np.concatenate(cen_mus)
ftet = frac[cube_of]; mfrac = ftet[:, mus_idx]; dom = np.where(mfrac.max(1) > 0, np.array(mus_idx)[mfrac.argmax(1)], -1)
tc = X[Tn].mean(1); fib = np.zeros((len(Tn), 3), np.float32)
for r in mus_idx:
    m = dom == r
    if m.any(): k_ = np.flatnonzero(cen_mus == r); fib[m] = cen_tan[k_[cKDTree(cen_pts[k_]).query(tc[m])[1]]]
# skin embedding (joined skin)
SP, SG = B['SP'], B['SG']; SP, wi = np.unique(SP.round(7), axis=0, return_inverse=True); SG = wi.ravel()[SG]
g = np.floor((SP - o) / H).astype(int); key = {c: i for i, c in enumerate(zip(cx, cy, cz))}
emb_t = np.full(len(SP), -1); emb_b = np.zeros((len(SP), 4))
Dinv = np.linalg.inv(np.stack([X[Tn[:, 1]] - X[Tn[:, 0]], X[Tn[:, 2]] - X[Tn[:, 0]], X[Tn[:, 3]] - X[Tn[:, 0]]], 2))
tets_of_cube = np.stack([np.arange(len(ci)) + k * len(ci) for k in range(6)], 1)
miss = 0
for v in range(len(SP)):
    c = key.get(tuple(g[v]))
    if c is None: miss += 1; continue
    best = None
    for t in tets_of_cube[c]:
        l = Dinv[t] @ (SP[v] - X[Tn[t, 0]]); bb = np.r_[1 - l.sum(), l]
        if best is None or bb.min() > best[1].min(): best = (t, bb)
    emb_t[v], emb_b[v] = best
if miss:                                                                          # vertices in a cube that was not kept: nearest tet
    mv = np.flatnonzero(emb_t < 0); tt = cKDTree(tc).query(SP[mv])[1]
    for v, t in zip(mv, tt): l = Dinv[t] @ (SP[v] - X[Tn[t, 0]]); emb_t[v], emb_b[v] = t, np.r_[1 - l.sum(), l]
vol = np.abs(np.linalg.det(np.stack([X[Tn[:, 1]] - X[Tn[:, 0]], X[Tn[:, 2]] - X[Tn[:, 0]], X[Tn[:, 3]] - X[Tn[:, 0]]], 2))) / 6
vreg = (ftet * vol[:, None]).sum(0) * 1e6
say('skin %d vertices embedded (%d outside kept cubes); fibres on %d muscle tets; region volumes cm3: %s' % (len(SP), miss, (dom >= 0).sum(),
    {names[r]: round(float(vreg[r]), 1) for r in np.argsort(-vreg)[:8]}))
fn = os.path.join(OUT, 'r3_lattice_K%d.npz' % K)
np.savez_compressed(fn, X=X, T=Tn, fascia_tet=fascia_cube[cube_of], frac=ftet.astype(np.float16), region_names=np.array(names), region_kind=np.array(kind), fib=fib, dom=dom, pin=pin, cut=cut,
                    skin_rest=SP, skin_F=SG, emb_t=emb_t, emb_b=emb_b, H=H, K=K)
say('wrote %s in %.0f s' % (fn, time.time() - t0))
