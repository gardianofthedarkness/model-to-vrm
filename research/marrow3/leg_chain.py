"""MARROW 3.0, section maker for the leg chain (hip, thigh, knee, lower leg) of one scan.

From the bone label maps: joint centres and axes (hip centre by a sphere on the part of the femur head nearest the
pelvis, knee hinge axis from the width of the femur's far end, ankle from the tibia's far end). From the CT: the body
cut into regions by flooding from the bones (each bit of flesh goes to the bone it reaches first through the body),
then straightened stacks of sections along thigh and lower leg and small cubes round hip and knee, each in the frame
of the bone above the joint. Frames use lateral and front on both sides, so a right leg comes out as the mirror image and reads as a left leg.

Everything is in world millimetres (RAS). Pixel sizes and section spacing are data, stored with each output.
"""
import numpy as np, cc3d
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from skimage.measure import block_reduce
from skimage.segmentation import watershed

AIR = -1024
REG = dict(trunk=1, leg_left=2, leg_right=3, arm_left=4, arm_right=5)
LEG = ['femur', 'patella', 'tibia', 'fibula', 'tarsal', 'metatarsal', 'toes']
ARM = ['humerus', 'radius', 'ulna', 'carpal', 'metacarpal', 'fingers']
TRUNK_PB = ['clavicle', 'scapula']

def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)
def perp(v, n): return unit(v - n * np.dot(v, n))

def world(ijk, A): return ijk @ A[:3, :3].T + A[:3, 3]

def points(mask, A, step=2):
    """World coordinates of a mask's largest connected piece, thinned by `step`."""
    if not mask.any(): return None
    lab = cc3d.largest_k(mask, k=1, connectivity=26)
    ijk = np.argwhere(lab > 0)[::step]
    return world(ijk.astype(float), A) if len(ijk) > 50 else None

def axis_of(p):
    c = p.mean(0); w, v = np.linalg.eigh(np.cov((p - c).T)); a = v[:, -1]; t = (p - c) @ a
    return c, a, t

def sphere(p):
    """Least-squares sphere through points: centre, radius."""
    M = np.c_[2 * p, np.ones(len(p))]; b = (p ** 2).sum(1)
    x = np.linalg.lstsq(M, b, rcond=None)[0]; c = x[:3]
    return c, float(np.sqrt(max(x[3] + c @ c, 0)))

def cut_by_scan(mask):
    """True when the bone touches the first or last slice of the scan (it goes on outside)."""
    return mask[:, :, 0].any() or mask[:, :, -1].any()

def leg_landmarks(pb, vt, A, names_pb, side):
    """pb, vt: label maps (peripheral bones, vertebrae incl. hip bones). Returns dict or None."""
    idx = {v: k for k, v in names_pb.items()}
    get = lambda n: points(pb == idx[n + '_' + side], A) if (n + '_' + side) in idx else None
    fe = get('femur')
    if fe is None: return None
    hipbone = points(vt == (26 if side == 'left' else 27), A, step=3)
    cf, af, tf = axis_of(fe)
    ti = get('tibia'); fi = get('fibula')
    # orient the femur from the pelvis outward
    if hipbone is not None: ref = hipbone.mean(0)
    elif ti is not None: ref = 2 * cf - ti.mean(0)
    else: ref = cf + np.array([0, 0, 1000.0])
    if np.dot(af, cf - ref) < 0: af, tf = -af, -tf
    L = tf.max() - tf.min(); out = dict(side=side, femur_len=float(L))
    # hip centre: sphere on the femur points that lie closest to the pelvis
    if hipbone is not None:
        near = fe[tf < tf.min() + L / 3]
        if len(near) > 200:
            d = cKDTree(hipbone).query(near)[0]; sel = near[d <= np.quantile(d, 0.1)]
            c, r = sphere(sel); out.update(hip=c, hip_radius=r, hip_gap=float(np.median(d[d <= np.quantile(d, 0.1)])))
    lat = np.array([-1.0, 0, 0]) if side == 'left' else np.array([1.0, 0, 0])   # RAS: +x is the patient's right
    # knee: needs the femur's far end and the tibia's near end
    if ti is not None:
        ct, at, tt = axis_of(ti)
        if np.dot(at, ct - cf) < 0: at, tt = -at, -tt
        Lt = tt.max() - tt.min()
        far = fe[tf > tf.max() - L / 10]; nearT = ti[tt < tt.min() + Lt / 10]
        gap = cKDTree(nearT).query(far)[0].min()
        if gap < 25:                                   # the two ends really face each other (both bones reach the knee)
            knee = 0.5 * (far.mean(0) + nearT.mean(0))
            q = far - far.mean(0); q = q - np.outer(q @ af, af)
            hinge = np.linalg.eigh(np.cov(q.T))[1][:, -1]          # widest direction of the far end = across the condyles
            guide = perp(fi.mean(0) - ct, at) if fi is not None else lat
            if np.dot(hinge, guide if fi is not None else lat) < 0: hinge = -hinge
            if np.dot(hinge, lat) < 0 and fi is None: hinge = -hinge
            out.update(knee=knee, hinge=hinge, tibia_len=float(Lt), knee_gap=float(gap))
            farT = ti[tt > tt.max() - Lt / 10]
            out.update(ankle=farT.mean(0), tibia_axis=at, tibia_cut=bool(cut_by_scan(pb == idx['tibia_' + side])))
    out.update(femur_axis=af, femur_centre=cf, femur_far=fe[tf > tf.max() - L / 10].mean(0))
    out['femur_cut'] = bool(cut_by_scan(pb == idx['femur_' + side]))
    return out

def frames(lm, other_hip=None):
    """Segment frames (x lateral, y front, z along the segment away from the trunk)."""
    lat = np.array([-1.0, 0, 0]) if lm['side'] == 'left' else np.array([1.0, 0, 0])
    front = (lambda x, z: np.cross(z, x)) if lm['side'] == 'left' else (lambda x, z: np.cross(x, z))   # x is lateral on both sides, so the frames mirror
    F = {}
    if 'hip' in lm and 'knee' in lm:
        z = unit(lm['knee'] - lm['hip']); x = perp(lm['hinge'], z)
        F['thigh'] = dict(o=lm['hip'], z=z, x=x, L=float(np.linalg.norm(lm['knee'] - lm['hip'])))
    elif 'hip' in lm:                                              # femur cut by the scan's end: partial thigh
        z = unit(lm['femur_far'] - lm['hip']); x = perp(lat, z)
        F['thigh'] = dict(o=lm['hip'], z=z, x=x, L=float(np.linalg.norm(lm['femur_far'] - lm['hip'])), partial=True)
    if 'knee' in lm:
        z = unit(lm['ankle'] - lm['knee']); x = perp(lm['hinge'], z)
        F['shank'] = dict(o=lm['knee'], z=z, x=x, L=float(np.linalg.norm(lm['ankle'] - lm['knee'])))
        if lm.get('tibia_cut'): F['shank']['partial'] = True
        if 'thigh' in F and 'partial' not in F['thigh']:
            zt, xt = F['thigh']['z'], F['thigh']['x']; yt = front(xt, zt)
            F['knee_angle'] = float(np.degrees(np.arctan2(np.dot(z, -yt), np.dot(z, zt))))   # bend about the hinge, 0 = straight
    if 'hip' in lm:
        xp = unit(lm['hip'] - other_hip) if other_hip is not None else lat
        zp = perp(np.array([0, 0, -1.0]), xp)
        F['pelvis'] = dict(o=lm['hip'], z=zp, x=xp)
        if 'thigh' in F:
            zt = F['thigh']['z']; yp = front(xp, zp)
            F['hip_flex'] = float(np.degrees(np.arctan2(np.dot(zt, yp), np.dot(zt, zp))))
            F['hip_abd'] = float(np.degrees(np.arcsin(np.clip(np.dot(zt, xp), -1, 1))))
    for f in F.values():
        if isinstance(f, dict): f['y'] = front(f['x'], f['z'])
    return F

def regions(ct, A, pb, vt, rb, names_pb, grid=4.0):
    """Region id per coarse voxel: flesh flooded from the bones through the body. Returns (map, its affine)."""
    sp = np.sqrt((A[:3, :3] ** 2).sum(0)); f = tuple(max(1, int(round(grid / s))) for s in sp)
    reg = np.zeros(ct.shape, np.uint8)
    for k, n in names_pb.items():
        base, side = n.rsplit('_', 1)
        r = REG['leg_' + side] if base in LEG else REG['arm_' + side] if base in ARM else REG['trunk']
        reg[pb == k] = r
    reg[(vt > 0) | (rb > 0)] = REG['trunk']
    seeds = block_reduce(reg, f, np.max)
    body = block_reduce(ct, f, np.mean) > -300
    body = cc3d.largest_k(body, k=1, connectivity=6) > 0
    out = watershed(np.zeros(seeds.shape, np.uint8), markers=seeds.astype(np.int32), mask=body | (seeds > 0)).astype(np.uint8)
    Ac = A.copy(); Ac[:3, :3] = A[:3, :3] * np.array(f); Ac[:3, 3] = A[:3, 3] + A[:3, :3] @ ((np.array(f) - 1) / 2)
    return out, Ac

class Cutter:
    def __init__(self, ct, A, reg, Areg):
        self.ct, self.inv, self.reg, self.rinv = ct, np.linalg.inv(A), reg, np.linalg.inv(Areg); self.own = {}
    def sample(self, P, keep):
        """P: (...,3) world points. Grey values, with everything outside the kept regions set to air."""
        sh = P.shape[:-1]; P = P.reshape(-1, 3)
        v = map_coordinates(self.ct, (P @ self.inv[:3, :3].T + self.inv[:3, 3]).T, order=1, mode='constant', cval=AIR)
        key = tuple(keep)
        if key not in self.own: self.own[key] = np.isin(self.reg, keep).astype(np.float32)
        r = map_coordinates(self.own[key], (P @ self.rinv[:3, :3].T + self.rinv[:3, 3]).T, order=1, mode='constant', cval=0)
        v[r < 0.5] = AIR
        return np.round(v).astype(np.int16).reshape(sh)
    def stack(self, fr, keep, n=256, px=0.8, step=2.5, s0=0.0, s1=None, mirror=False):
        """Sections square to the segment from s0 to s1 mm along it. Image rows run front to back, columns lateral."""
        s1 = fr['L'] if s1 is None else s1; s = np.arange(s0, s1 + 1e-6, step)
        g = (np.arange(n) - n / 2 + 0.5) * px
        x = fr['x']
        P = fr['o'] + s[:, None, None, None] * fr['z'] + g[None, None, :, None] * x + (-g)[None, :, None, None] * fr['y']
        return self.sample(P, keep), s
    def cube(self, fr, keep, n=160, px=1.25, mirror=False):
        """Cube centred on the joint in the frame of the bone above it; axes (along, front-back, lateral)."""
        g = (np.arange(n) - n / 2 + 0.5) * px; x = fr['x']
        P = fr['o'] + g[:, None, None, None] * fr['z'] + g[None, None, :, None] * x + (-g)[None, :, None, None] * fr['y']
        return self.sample(P, keep)

def cut_legs(ct, A, pb, vt, rb, names_pb):
    """All leg outputs of one scan: dict of arrays and a meta dict."""
    reg, Ar = regions(ct, A, pb, vt, rb, names_pb); C = Cutter(ct, A, reg, Ar)
    lms = {s: leg_landmarks(pb, vt, A, names_pb, s) for s in ('left', 'right')}
    arrays, meta = {}, {}
    for s in ('left', 'right'):
        lm = lms[s]
        if lm is None: continue
        o = lms['right' if s == 'left' else 'left']; F = frames(lm, o['hip'] if o and 'hip' in o else None)
        own = REG['leg_' + s]; mir = s == 'right'; m = dict(angles={k: v for k, v in F.items() if not isinstance(v, dict)})
        for k in ('hip_radius', 'hip_gap', 'knee_gap', 'femur_len', 'tibia_len'):
            if k in lm: m[k] = float(lm[k])
        if 'thigh' in F:
            a, sv = C.stack(F['thigh'], [own], px=1.0, mirror=mir); arrays['thigh_' + s] = a
            m['thigh'] = dict(px=1.0, step=2.5, n=len(sv), L=F['thigh']['L'], partial=bool(F['thigh'].get('partial', False)))
        if 'shank' in F:
            a, sv = C.stack(F['shank'], [own], px=0.8, mirror=mir); arrays['shank_' + s] = a; m['shank'] = dict(px=0.8, step=2.5, n=len(sv), L=F['shank']['L'], partial=bool(F['shank'].get('partial', False)))
            if 'thigh' in F and not F['thigh'].get('partial'):
                fr = dict(F['thigh']); fr['o'] = lm['knee']; arrays['knee_' + s] = C.cube(fr, [own], mirror=mir); m['knee'] = dict(px=1.25)
        if 'pelvis' in F:
            arrays['hip_' + s] = C.cube(F['pelvis'], [own, REG['trunk']], n=192, mirror=mir); m['hip'] = dict(px=1.25)
        m['frames'] = {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} for k, v in F.items() if isinstance(v, dict)}
        meta[s] = m
    return arrays, meta
