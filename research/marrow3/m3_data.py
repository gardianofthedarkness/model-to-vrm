"""MARROW 3.0: training windows of sections along the leg chain (hip fan, thigh, knee fan, lower leg).

A leg is one ordered list of sections from pelvis to ankle. Tube sections come straight from the stored stacks.
Joint sections are planes through the joint centre whose normal turns from the upper segment's axis to the lower
one's (the fan), sampled from the stored joint cube. A window is a handful of sections picked along the list with a
random spacing; each carries its own description (segment, place along it, pixel size) and the leg's joint angles.
"""
import os, json, glob, zipfile, numpy as np, torch
from scipy.ndimage import map_coordinates, binary_fill_holes
AIR = -1024; N = 256; SEG = dict(hip=0, thigh=1, knee=2, shank=3); STEP = 2.5

def unpack(src, dst):
    """npz files -> one .npy per array (memory-mapped later). Returns ids done."""
    os.makedirs(dst, exist_ok=True)
    for f in sorted(glob.glob(src + '/*.npz')):
        i = os.path.basename(f)[:4]
        if os.path.exists('%s/%s.ok' % (dst, i)): continue
        with np.load(f) as d:
            for k in d.files: np.save('%s/%s_%s.npy' % (dst, i, k), d[k])
        open('%s/%s.ok' % (dst, i), 'w').close(); os.remove(f)

def rot(v, w, a):
    return v * np.cos(a) + np.cross(w, v) * np.sin(a) + w * np.dot(w, v) * (1 - np.cos(a))

class Leg:
    def __init__(s, root, pid, side, m):
        s.pid, s.side, s.m = pid, side, m; fr = {k: {a: np.array(b) if isinstance(b, list) else b for a, b in v.items()} for k, v in m['frames'].items()}
        s.fr = fr; s.arr = {}; s.chain = []                         # entries: (seg id, kind index, place 0..1, px)
        ld = lambda k: np.load('%s/%s_%s_%s.npy' % (root, pid, k, side), mmap_mode='r') if os.path.exists('%s/%s_%s_%s.npy' % (root, pid, k, side)) else None
        th, sh, kn, hp = ld('thigh'), ld('shank'), ld('knee'), ld('hip')
        an = m.get('angles', {}); s.leg = np.array([an.get('knee_angle', 0.) / 90, an.get('hip_flex', 0.) / 90, an.get('hip_abd', 0.) / 90,
                                                    m.get('femur_len', 0.) / 500, m.get('tibia_len', 0.) / 500], np.float32)
        def fan(name, cube, up, lo, px_cube, radius):
            zu, zl = up['z'], lo['z']; w = np.cross(zu, zl); ang = float(np.arctan2(np.linalg.norm(w), np.dot(zu, zl)))
            n = max(2, int(np.ceil(ang * radius / STEP)))
            up = dict(up); up['o'] = lo['o'] if name == 'knee' else up['o']
            s.arr[name] = (cube, up, w / (np.linalg.norm(w) + 1e-9), ang, px_cube)
            for i in range(n + 1): s.chain.append((SEG[name], i / n, 1.0, name))
        def radius(stack, px, end):
            a = np.asarray(stack[end]) > -300; return float(np.sqrt(a.sum() / np.pi) * px) if a.any() else 50.
        if hp is not None and th is not None and 'pelvis' in fr: fan('hip', hp, fr['pelvis'], fr['thigh'], m['hip']['px'], radius(th, 1.0, min(8, len(th) - 1)))
        if th is not None:
            s.arr['thigh'] = th
            for i in range(len(th)): s.chain.append((SEG['thigh'], i / max(len(th) - 1, 1), 1.0, ('thigh', i)))
        if kn is not None and sh is not None: fan('knee', kn, fr['thigh'], fr['shank'], m['knee']['px'], radius(sh, 0.8, 0))
        if sh is not None:
            s.arr['shank'] = sh
            for i in range(len(sh)): s.chain.append((SEG['shank'], i / max(len(sh) - 1, 1), 0.8, ('shank', i)))
    def frame(s, e, tilt=None):
        """4x4 pose of a section in the scan: its two in-plane axes, its normal, its centre (mm)."""
        seg, place, px, ref = e; M = np.eye(4, dtype=np.float64)
        if isinstance(ref, tuple):
            f = s.fr[ref[0]]; M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = f['x'], f['y'], f['z'], f['o'] + ref[1] * STEP * f['z']; return M
        cube, up, w, ang, pc = s.arr[ref]; a = place * ang; e1, e2 = rot(up['x'], w, a), rot(up['y'], w, a)
        if tilt is not None: e2 = rot(e2, e1, tilt[0]); e1 = rot(e1, e2, tilt[1])
        M[:3, 0], M[:3, 1], M[:3, 3] = e1, e2, up['o']; M[:3, 2] = np.cross(e1, e2) * np.sign(np.dot(np.cross(up['x'], up['y']), up['z'])); return M
    def section(s, e, tilt=None):
        seg, place, px, ref = e
        if isinstance(ref, tuple): return np.asarray(s.arr[ref[0]][ref[1]]).astype(np.float32)
        cube, up, w, ang, pc = s.arr[ref]; a = place * ang
        e1, e2 = rot(up['x'], w, a), rot(up['y'], w, a)
        if tilt is not None:                                          # small extra turn of the plane about its own two axes
            nrm = np.cross(e1, e2) if np.dot(np.cross(e1, e2), rot(up['z'], w, a)) > 0 else -np.cross(e1, e2)
            e2 = rot(e2, e1, tilt[0]); e1 = rot(e1, e2, tilt[1])
        g = (np.arange(N) - N / 2 + 0.5) * px
        d = g[None, :, None] * e1 + (-g)[:, None, None] * e2          # rows front to back, columns lateral
        n = cube.shape[0]; ijk = np.stack([d @ up['z'], -(d @ up['y']), d @ up['x']], 0) / pc + n / 2 - 0.5
        return map_coordinates(np.asarray(cube), ijk.reshape(3, -1), order=1, mode='constant', cval=AIR).reshape(N, N).astype(np.float32)

def legs_of(root, ids=None):
    out = []
    for f in sorted(glob.glob(root + '/*.json')):
        pid = os.path.basename(f)[:4]
        if pid.startswith('_') or (ids is not None and pid not in ids): continue
        for side, m in json.load(open(f)).items():
            if side in ('left', 'right') and 'frames' in m:
                L = Leg(root, pid, side, m)
                if len(L.chain) >= 16: out.append(L)
    return out

class Tone:
    """Grey value <-> model value in [-1, 1]: half the data's own cumulative curve, half a straight line over its range."""
    def __init__(s, q=None): s.q = None if q is None else np.asarray(q, np.float32)
    def fit(s, samples): s.q = np.quantile(samples, np.linspace(0, 1, 513)).astype(np.float32); s.q += np.linspace(0, 1e-3, 513, dtype=np.float32); return s
    def fwd(s, hu):
        lin = (np.clip(hu, s.q[0], s.q[-1]) - s.q[0]) / (s.q[-1] - s.q[0]); cdf = np.interp(hu, s.q, np.linspace(0, 1, 513))
        return (lin + cdf - 1).astype(np.float32)
    def inv(s, v):
        grid = np.linspace(s.q[0], s.q[-1], 4096); return np.interp(v, s.fwd(grid), grid)

class Windows(torch.utils.data.Dataset):
    def __init__(s, legs, tone, T=8, length=100000, tilt_sd=None, seed=None):
        s.legs, s.tone, s.T, s.length, s.tilt_sd, s.seed = legs, tone, T, length, tilt_sd, seed
        s.w = np.array([len(l.chain) for l in legs], float); s.w /= s.w.sum()
    def __len__(s): return s.length
    def pick(s, r, n):
        stride = np.exp(r.uniform(0, np.log(max((n - 1) / (s.T - 1), 1.0001))))
        idx = np.unique(np.round(r.uniform(0, n - 1 - stride * (s.T - 1)) + stride * np.arange(s.T)).astype(int).clip(0, n - 1))
        while len(idx) < s.T: idx = np.unique(np.r_[idx, r.integers(0, n)])
        return idx
    def build(s, leg, idx, r=None):
        tilt = r.normal(0, s.tilt_sd, 2) if (r is not None and s.tilt_sd) else None
        hu = np.stack([leg.section(leg.chain[i], tilt if leg.chain[i][0] in (0, 2) else None) for i in idx])
        mask = np.stack([binary_fill_holes(h > -300) for h in hu]).astype(np.float32)
        x = s.tone.fwd(hu); x[mask == 0] = -1
        c = np.array([[leg.chain[i][1], leg.chain[i][2], i / len(leg.chain)] + ([0, 0] if tilt is None or leg.chain[i][0] not in (0, 2) else list(tilt)) for i in idx], np.float32)
        seg = np.array([leg.chain[i][0] for i in idx], np.int64)
        return dict(x=torch.from_numpy(x), mask=torch.from_numpy(mask), c=torch.from_numpy(np.c_[c, np.tile(leg.leg, (len(idx), 1))]), seg=torch.from_numpy(seg), pos=torch.from_numpy(np.asarray(idx, np.float32)), frame=torch.from_numpy(s.frames(leg, idx, tilt)))
    def frames(s, leg, idx, tilt):
        """Section poses relative to the window's first section (only relations between sections are meaningful)."""
        M = np.stack([leg.frame(leg.chain[i], tilt if leg.chain[i][0] in (0, 2) else None) for i in idx]); return (np.linalg.inv(M[0]) @ M).astype(np.float32)
    def __getitem__(s, k):
        r = np.random.default_rng(None if s.seed is None else s.seed + k)
        leg = s.legs[r.choice(len(s.legs), p=s.w)]
        return s.build(leg, s.pick(r, len(leg.chain)), r)
