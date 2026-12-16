"""MARROW 3.0, views: cross-sections and lengthwise cuts of the leg as one kind of thing, a picture with a pose.

A view is a 256x256 picture, its pose in the scan (two in-plane axes, the normal, the picture's centre, in mm) and
its two pixel sizes. Cross-sections are the stored sections. Lengthwise cuts (guides) are read straight out of the
stored stacks and joint cubes without resampling: the front and side cut of the thigh and of the lower leg (a row
every 2.5 mm along the limb), the side and front cut of the knee cube, the front cut of the hip cube.
Axes are always built the same way from the leg's own frame, so a right leg is the mirror image of a left one and
the poses of its views relative to each other are identical to a left leg's."""
import numpy as np, torch
from scipy.ndimage import binary_fill_holes
import m3_data as D
AIR, N, STEP = D.AIR, D.N, D.STEP
KIND = dict(cross=0, front=1, side=2)

def pad(a):
    """Centre a smaller picture in a 256x256 field of air."""
    out = np.full((N, N), AIR, np.float32); r0, c0 = (N - a.shape[0]) // 2, (N - a.shape[1]) // 2; out[r0:r0 + a.shape[0], c0:c0 + a.shape[1]] = a; return out

def pose(eu, ev, n, o):
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = eu, ev, n, o; return M

class Views:
    """All views of one leg. cross(i, tilt) for chain entry i; guides() for the lengthwise cuts."""
    def __init__(s, leg): s.leg = leg
    def cross(s, i, tilt=None):
        e = s.leg.chain[i]; t = tilt if e[0] in (0, 2) else None; M = s.leg.frame(e, t)
        return dict(hu=s.leg.section(e, t), pose=pose(M[:3, 0], -M[:3, 1], M[:3, 2], M[:3, 3]), px=(e[2], e[2]), seg=e[0], kind=0, place=e[1])
    def guides(s):
        L = s.leg; out = []; mid = slice(N // 2 - 1, N // 2 + 1)
        for name, sid, px in (('thigh', 1, 1.0), ('shank', 3, 0.8)):
            if name not in L.arr: continue
            st = L.arr[name]; f = L.fr[name]; n = min(len(st), N); o = f['o'] + (N / 2 - 0.5) * STEP * f['z']
            fr = np.full((N, N), AIR, np.float32); sd = fr.copy()
            fr[:n] = np.asarray(st[:n, mid, :]).mean(1); sd[:n] = np.asarray(st[:n, :, mid]).mean(2)
            out.append(dict(hu=fr, pose=pose(f['x'], f['z'], f['y'], o), px=(px, STEP), seg=sid, kind=1, place=0.5))
            out.append(dict(hu=sd, pose=pose(-f['y'], f['z'], f['x'], o), px=(px, STEP), seg=sid, kind=2, place=0.5))
        for name, sid in (('knee', 2), ('hip', 0)):
            if name not in L.arr: continue
            cube, up, w, ang, pc = L.arr[name]; c = cube.shape[0] // 2; m2 = slice(c - 1, c + 1)
            out.append(dict(hu=pad(np.asarray(cube[:, m2, :]).mean(1)), pose=pose(up['x'], up['z'], up['y'], up['o']), px=(pc, pc), seg=sid, kind=1, place=0.5))
            if name == 'knee': out.append(dict(hu=pad(np.asarray(cube[:, :, m2]).mean(2)), pose=pose(-up['y'], up['z'], up['x'], up['o']), px=(pc, pc), seg=sid, kind=2, place=0.5))
        return out

def pack(views, tone, leg, clean=None):
    hu = np.stack([v['hu'] for v in views]); mask = np.stack([binary_fill_holes(h > -300) for h in hu]).astype(np.float32); x = tone.fwd(hu); x[mask == 0] = -1
    M = np.stack([v['pose'] for v in views]); M = np.linalg.inv(M[0]) @ M                      # only relations between views are meaningful
    c = np.array([[v['place'], v['px'][0], v['px'][1] / STEP] for v in views], np.float32)
    return dict(x=torch.from_numpy(x), mask=torch.from_numpy(mask), c=torch.from_numpy(np.c_[c, np.tile(leg.leg, (len(views), 1))]),
                seg=torch.tensor([v['seg'] for v in views]), kind=torch.tensor([v['kind'] for v in views]), pose=torch.from_numpy(M.astype(np.float32)),
                px=torch.tensor([v['px'] for v in views], dtype=torch.float32), given=torch.tensor(clean if clean is not None else [False] * len(views)))

class Windows(torch.utils.data.Dataset):
    """Three kinds of window, a third each: cross-sections along the leg; lengthwise cuts of one segment with its cross-sections; the leg's lengthwise cuts together."""
    def __init__(s, legs, tone, T=8, length=100000, tilt_sd=None, seed=None, guides=True):
        s.legs, s.tone, s.T, s.length, s.tilt_sd, s.seed, s.guides = legs, tone, T, length, tilt_sd, seed, guides
        s.w = np.array([len(l.chain) for l in legs], float); s.w /= s.w.sum(); s.base = D.Windows(legs, tone, T)
    def spread(s, r, n, k):
        """k places out of n with a random spacing (all of them when n <= k)."""
        if n <= k: return np.arange(n)
        stride = np.exp(r.uniform(0, np.log((n - 1) / (k - 1)))); return np.unique(np.round(r.uniform(0, n - 1 - stride * (k - 1)) + stride * np.arange(k)).astype(int).clip(0, n - 1))
    def __len__(s): return s.length
    def __getitem__(s, k):
        r = np.random.default_rng(None if s.seed is None else s.seed + k); leg = s.legs[r.choice(len(s.legs), p=s.w)]; V = Views(leg)
        tilt = r.normal(0, s.tilt_sd, 2) if s.tilt_sd else None; mode = r.integers(0, 3) if s.guides else 0; g = V.guides() if mode else []
        if mode == 2 and len(g) >= 2:
            sel = [g[i] for i in r.permutation(len(g))[:s.T]]; cl = [False] * len(sel)
            while len(sel) < s.T: sel.append(V.cross(int(r.integers(0, len(leg.chain))), tilt)); cl.append(False)
            return pack(sel, s.tone, leg, cl)
        if mode == 1:
            segs = sorted({e[0] for e in leg.chain}); sid = int(r.choice(segs)); gs = [v for v in g if v['seg'] == sid]; own = np.array([i for i, e in enumerate(leg.chain) if e[0] == sid])
            if gs and len(own) >= 2:
                nc = s.T - len(gs); idx = own[s.spread(r, len(own), nc)]
                o = r.permutation(len(gs)); given = bool(r.integers(0, 2)); sel = [gs[i] for i in o] + [V.cross(int(i), tilt) for i in idx]
                return pack(sel, s.tone, leg, [given] * len(gs) + [False] * len(idx))
        idx = s.base.pick(r, len(leg.chain)); return pack([V.cross(int(i), tilt) for i in idx], s.tone, leg)

def collate(b):
    """Windows can hold fewer than T views (short segments): repeat the last view, marked as given so it carries no loss."""
    T = max(len(w['x']) for w in b); out = {}
    for k in b[0]:
        vs = []
        for w in b:
            v = w[k]; n = T - len(v)
            if n: v = torch.cat([v, v[-1:].expand(n, *v.shape[1:])]) if k != 'given' else torch.cat([v, torch.ones(n, dtype=torch.bool)])
            vs.append(v)
        out[k] = torch.stack(vs)
    out['dup'] = torch.stack([torch.arange(T) >= len(w['x']) for w in b]); return out
