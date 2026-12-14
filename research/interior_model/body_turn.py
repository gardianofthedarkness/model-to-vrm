"""Plan v9 4i (user, 2026-12-13): limbs seen in many directions. A scan's arm, cut out with a margin and turned rigidly
to a new direction, in the training form of the body cache (body_cache.py), so a generator can be trained and tested on
arm directions the scans do not hold (a CT bore has no T-pose).

  arm       the largest connected piece of the arm's bone label (the cache has no forearm unit, so this is the whole
            arm's bone), kept when it is MIN_CM long; its tokens and its main direction, from the trunk outwards.
  crop      what lies within MARGIN tokens of the arm tokens (the rest carries no target), inside the scan.
  turn      a rotation about the crop's centre; labels by nearest neighbour on the 2 mm grid; the new box is the turned
            crop's bounding box in whole tokens. Voxels that come from beyond the crop carry no target (NONE).
  body      the cut faces are not skin, as a scan's own box faces are not: for the body mask the missing region takes
            the body status of the nearest known voxel, so the signed distances (shell features) and the depth see the
            skin only. Tokens are the cells holding known body; shell = a token with a non-token neighbour (as the cache).
  frames    the scan's segment frames (the arms' rebuilt from the arm itself, arm_frames) turned with the crop; each new token takes the segment of the nearest source
            token and its coordinates in the turned frame.
  cone      held-out directions: the turned arm within CONE_DEG of the grid's left-right axis (a T-pose arm).
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from body_cache import F, MM, NONE as NONE16
from body_depth import outline_depth

MIN_CM, MARGIN, CONE_DEG = 20.0, 3, 30.0


def arm_targets(I, limb='humerus'):
    """per side, which stored label values are the arm's bone (the unit 'bone humerus_<side>': the cache has no
    forearm unit, so it holds the whole arm's bones)"""
    NT = len(I['target_leaves']); lot = np.full(NT, -1, np.int64); names = I['leaf_names']
    for k, l in enumerate(I['leaves']): lot[l] = k
    return {side: np.array([l >= 0 and names[l] == 'bone %s_%s' % (limb, side) for l in lot]) for side in ('left', 'right')}


def arms(z, segs, I, limb='humerus'):
    """[(side, token indices, direction (3,), length cm)] per real arm: the largest connected piece (26-neighbours) of
    the arm's bone, kept when it is at least MIN_CM long (1st to 99th percentile along its main direction). Tokens =
    those holding that piece; direction = its main direction, from the end nearer the girdle (else the thorax, else
    the scan's centre) outwards. A16 (2026-12-13): most scans hold only a shoulder stump and stray arm-bone voxels on
    the ribs (arms raised out of view); 102 arms in 59 of 1,226 scans pass. Neither the tokens nearest a humerus
    segment nor the unit's whole extent will do: both call a piece of chest wall an arm."""
    nodes = z['nodes']; idx = z['idx'].astype(np.int64); cen = (idx * F + (F - 1) / 2.0) * MM; out = []
    v = np.minimum(nodes, len(I['target_leaves']) - 1); known = nodes != I['none']; key = {tuple(t): k for k, t in enumerate(idx.tolist())}
    sk = {segs[int(r[0])]: r[1:4] * 10.0 for r in z['skel']}
    root = 'girdle_' if limb == 'humerus' else None                                      # limb='femur' (2026-12-14): the leg's bone unit, from the pelvis outwards
    for side, tb in arm_targets(I, limb).items():
        m = tb[v] & known
        if m.sum() < 64: continue
        lab, n = ndi.label(m, np.ones((3, 3, 3), bool)); j = int(np.bincount(lab.ravel())[1:].argmax()) + 1
        p = np.argwhere(lab == j); q = p * MM; c = q.mean(0); d = np.linalg.svd(q - c, full_matrices=False)[2][0]; s = (q - c) @ d
        s0, s1 = np.percentile(s, [1, 99]); ln = float(s1 - s0) / 10.0
        if ln < MIN_CM: continue
        ref = sk.get('girdle_' + side, sk.get('thorax', cen.mean(0))) if root else sk.get('pelvis', sk.get('lumbar', cen.mean(0))); e0, e1 = c + d * s0, c + d * s1
        if np.linalg.norm(e1 - ref) < np.linalg.norm(e0 - ref): d = -d
        ii = np.array(sorted({key[t] for t in map(tuple, np.unique(p // F, axis=0).tolist()) if t in key}), np.int64)
        if len(ii) >= 8: out.append((side, ii, d, ln))
    return out


def arm_frames(z, segs, I, limbs=('humerus',)):
    """the scan's segment frames and per-token frame coordinates, with each arm's frame (arms above) rebuilt from the
    arm itself: the cache's humerus frame is the bone's principal axes, which on a cut or bent arm point anywhere
    (within 30 degrees of the arm in a quarter of 110 arms, either way round). Long axis = the arm's direction, from
    the trunk outwards; first axis = the scan's left-right axis made perpendicular to it (front-back for an arm that
    lies left-right); second = long x first. Origin as the cache's. Returns (skel, segpos in cm)."""
    idx = z['idx'].astype(np.int64); cen = (idx * F + (F - 1) / 2.0) * MM; skel = z['skel'].astype(np.float32).copy(); segpos = z['segpos'].astype(np.float32).copy()
    seg = z['seg']
    for limb, side, ii, d, ln in [(lb,) + a for lb in limbs for a in arms(z, segs, I, lb)]:
        ref = np.array([0.0, 1.0, 0.0]) if abs(d[0]) > abs(d[1]) and abs(d[0]) > abs(d[2]) else np.array([1.0, 0.0, 0.0])   # left-right, unless the arm itself runs mostly left-right
        e1 = ref - (ref @ d) * d; e1 /= np.linalg.norm(e1); A = np.stack([e1, np.cross(d, e1), d])
        for r in skel:
            if segs[int(r[0])] == limb + '_' + side: k = seg == int(r[0]); r[4:13] = A.ravel(); segpos[k] = (cen[k] - r[1:4] * 10.0) @ A.T / 10.0
    return skel, segpos


def in_cone(d, deg=None):
    return abs(float(d[0])) >= np.cos(np.radians(CONE_DEG if deg is None else deg))


def random_turn(rng):
    q = rng.standard_normal(4); q /= np.linalg.norm(q); w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def draw_turn(rng, d, cone, deg=None):
    """a uniform random rotation whose turned arm direction is inside (cone=True) or outside the held-out cone"""
    while True:
        R = random_turn(rng)
        if in_cone(R @ d, deg) == cone: return R


def turned(z, ii, R, segs, I, frames=None):
    """one arm crop turned by R -> dict in the body cache's form plus dep, foot (body_depth) and the turn itself"""
    nodes = z['nodes']; idx = z['idx'].astype(np.int64); G = np.array(nodes.shape) // F; none, outside = I['none'], I['outside']
    lo = np.maximum(idx[ii].min(0) - MARGIN, 0); hi = np.minimum(idx[ii].max(0) + 1 + MARGIN, G)
    near_arm = np.zeros(hi - lo, bool); near_arm[tuple((idx[ii] - lo).T)] = True                 # only what lies within MARGIN tokens of the arm is kept
    near_arm = ndi.binary_dilation(near_arm, ndi.generate_binary_structure(3, 1), iterations=MARGIN)
    src = nodes[tuple(slice(a * F, b * F) for a, b in zip(lo, hi))].copy(); src[~np.kron(near_arm, np.ones((F, F, F), bool))] = none
    n = np.array(src.shape); cs = (n - 1) / 2.0
    corners = (np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)]) * (n - 1) - cs) @ R.T
    m = (np.ceil((corners.max(0) - corners.min(0) + 1) / F).astype(int)) * F; cd = (m - 1) / 2.0
    P = np.full(m, none, nodes.dtype)
    for a in range(0, m[0], 64):                                                         # slabs, to keep the index arrays small
        g = np.stack(np.meshgrid(np.arange(a, min(a + 64, m[0])), np.arange(m[1]), np.arange(m[2]), indexing='ij'), -1).reshape(-1, 3)
        q = np.rint((g - cd) @ R + cs).astype(np.int64); ok = ((q >= 0) & (q < n)).all(1)
        P[tuple(g[ok].T)] = src[tuple(q[ok].T)]
    kk = np.argwhere(P != none); o0 = kk.min(0) // F * F; o1 = -(-(kk.max(0) + 1) // F) * F                # the box shrinks to the known part, in whole tokens
    P = np.ascontiguousarray(P[tuple(slice(a, b) for a, b in zip(o0, o1))]); m = np.array(P.shape); cd = cd - o0
    known = P != none; body = (P != outside) & known
    if not known.all():                                                                  # beyond the cut: the nearest known voxel's body status
        near = ndi.distance_transform_edt(~known, return_distances=False, return_indices=True); body = body[tuple(near)]
    Gm = m // F; blk = lambda A: A.reshape(Gm[0], F, Gm[1], F, Gm[2], F).transpose(0, 2, 4, 1, 3, 5)
    D = (ndi.distance_transform_edt(body, sampling=MM) - ndi.distance_transform_edt(~body, sampling=MM)) / 10.0
    occ = blk(body & known).reshape(*Gm, -1).any(-1); tok = np.argwhere(occ); p = F // 4
    Dp = blk(D).reshape(*Gm, 4, p, 4, p, 4, p).mean((4, 6, 8))
    feat = np.concatenate([Dp[tuple(tok.T)].reshape(len(tok), -1), blk(known.astype(np.float32)).reshape(*Gm, -1).mean(-1)[tuple(tok.T)][:, None]], 1)
    shell = ~ndi.minimum_filter(occ, size=3, mode='constant', cval=0)[tuple(tok.T)]
    # frames: source mm -> new mm is x' = R (x - c_src) + c_dst
    c_src = (lo * F + cs + 0.5) * MM - 0.5 * MM; c_dst = cd * MM; cen = (tok * F + (F - 1) / 2.0) * MM
    back = (cen - c_dst) @ R + c_src                                                     # each new token centre in the scan's mm
    scen = (idx * F + (F - 1) / 2.0) * MM; seg = z['seg'][cKDTree(scen).query(back)[1]].astype(np.int8)
    skel = (frames if frames is not None else arm_frames(z, segs, I)[0]).astype(np.float64); segpos = np.zeros((len(tok), 3), np.float32)
    for r in skel:
        o = (r[1:4] * 10.0 - c_src) @ R.T + c_dst; A = r[4:13].reshape(3, 3) @ R.T; r[1:4] = o / 10.0; r[4:13] = A.ravel()
        k = seg == int(r[0]); segpos[k] = (cen[k] - o) @ A.T / 10.0
    dep, foot = outline_depth(body[::2, ::2, ::2], tok)
    return dict(nodes=P, idx=tok.astype(np.int16), feat=feat.astype(np.float16), shell=shell, seg=seg, segpos=segpos.astype(np.float16), skel=skel.astype(np.float32),
                dep=dep.astype(np.float16), foot=foot.astype(np.float16), R=R.astype(np.float32), lo=lo.astype(np.int32), hi=hi.astype(np.int32))


# ---- plan v9 4i, second test: one body orientation per segment (canonical axes) ----
from body_coords import PARENT
NEIGH = {}
for _b, _a in PARENT.items(): NEIGH.setdefault(_a, []).append(_b); NEIGH.setdefault(_b, []).append(_a)


def view_dependent(e):
    """segments of one b0 frames record (body_frames.py) whose frame depends on what the scan happens to show: a spine
    segment built from vertebrae the scan cuts (partial), a head whose skull is cut. Over 1,226 scans their frames
    spread 21 to 43 degrees (median) around the usual lying orientation, against 5 to 13 for whole ones."""
    out = []
    for k, v in e.get('segments', {}).items():
        if v.get('partial') or (k == 'head' and v.get('cut')): out.append(k)
    return sorted(out)


def canon_axes(skel, segs, template, weak=(), fallback=None):
    """{segment name: Q}, Q = T^T A: the rotation taking grid offsets into the template body's axes through that
    segment (A: its frame, rows = axes in the grid; T: its frame in the template body, body_coords). A body lying in
    the template's pose has one Q for every segment, so positions do not jump between segments; a limb turned away
    from the template's pose is turned back. A weak segment (view_dependent) takes the Q of the nearest sound segment
    along the bone tree; with none, the fallback (the usual lying orientation). Also returns the Q for tokens without
    a segment: the sound trunk segment nearest the pelvis, else the fallback."""
    T = {k: np.array(v['axes'], np.float64) for k, v in template['template'].items()}; fb = np.eye(3) if fallback is None else np.asarray(fallback, np.float64)
    A = {segs[int(r[0])]: r[4:13].reshape(3, 3).astype(np.float64) for r in skel}
    Q = {k: T[k].T @ a for k, a in A.items() if k in T and k not in weak}; out = dict(Q)
    def nearest(k):
        seen, layer = {k}, [k]
        while layer:
            nxt = []
            for a in layer:
                for b in NEIGH.get(a, []):
                    if b in seen: continue
                    if b in Q: return Q[b]
                    seen.add(b); nxt.append(b)
            layer = nxt
        return fb
    for k in A:
        if k not in out: out[k] = nearest(k)
    root = next((Q[k] for k in ('pelvis', 'lumbar', 'thorax', 'neck', 'head') if k in Q), fb)
    return out, root


def token_axes(seg, skel, segs, template, weak=(), fallback=None):
    """per token (n, 3, 3) and per skeleton row (k, 3, 3) canonical axes"""
    Q, root = canon_axes(skel, segs, template, weak, fallback); tax = np.tile(root.astype(np.float32), (len(seg), 1, 1))
    kax = np.zeros((len(skel), 3, 3), np.float32)
    for j, r in enumerate(skel): tax[seg == int(r[0])] = Q[segs[int(r[0])]]; kax[j] = Q[segs[int(r[0])]]
    return tax, kax


def frame_flags(b0_json, cdir, template, train):
    """data/frame_flags_v1.json: per scan its view-dependent segments, and the fallback orientation (mean Q of the
    sound pelvis, lumbar and thorax frames of the training scans); with the spread of Q per segment before and after"""
    import json, os
    from body_coords import orth
    B = json.load(open(b0_json)); I = json.load(open(os.path.join(cdir, 'index.json'))); segs = I['segments']; tpl = json.load(open(template)) if isinstance(template, str) else template
    weak = {c: view_dependent(e) for c, e in B.items() if view_dependent(e)}; sk = {}
    for c in I['scans']:
        with np.load(os.path.join(cdir, c + '.npz')) as z: sk[c] = z['skel']
    qs = [q for c in train if c in sk for k, q in canon_axes(sk[c], segs, tpl, weak.get(c, ()))[0].items() if k in ('pelvis', 'lumbar', 'thorax') and k not in weak.get(c, ())]
    fb = orth(np.mean(qs, 0)); ang = lambda R: float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))); sp = {}
    for tag, wk in (('before', {}), ('after', weak)):
        d = {}
        for c, s_ in sk.items():
            for k, q in canon_axes(s_, segs, tpl, wk.get(c, ()), fb)[0].items(): d.setdefault(k.replace('_left', '').replace('_right', ''), []).append(ang(q @ fb.T))
        sp[tag] = {k: [round(float(np.median(v)), 1), round(float(np.percentile(v, 90)), 1), len(v)] for k, v in sorted(d.items())}
    return dict(note='plan v9 4i: view-dependent segment frames (body_turn.view_dependent) and the usual lying orientation', weak=weak, fallback=fb.round(6).tolist(),
                spread_deg_median_p90_n=sp, scans=len(sk), train=len(qs))


if __name__ == '__main__':
    import sys, json
    b0, cdir, tpl, split, out = sys.argv[1:6]; tr = json.load(open(split))['train']
    J = frame_flags(b0, cdir, tpl, tr); json.dump(J, open(out, 'w')); print(json.dumps(J['spread_deg_median_p90_n'], indent=1)); print('weak scans', len(J['weak']), 'fallback', J['fallback'])
