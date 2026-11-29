"""B0 of the full-body plan (plan v8 14.16): joints and bone-segment frames from a CT scan's own bone labels.

Each body token will later be placed by its nearest segment and its coordinates in that segment's frame, so a trunk with
arms up, a pelvis-only scan or a hand-only scan share one encoding. Here, per scan (labels_v1: 1.5 mm, RAS, cropped):
  joints    hip (femoral head centre), shoulder (humeral head centre): least-squares sphere through the surface voxels of
            the long bone that face the partner bone (the contact zone); spine joints: midpoints of adjacent vertebra
            centroids.
  segments  head (skull), neck (C1-C7), thorax (T1-T12), lumbar (L1-L5), pelvis (hip bones + sacrum), shoulder girdle,
            humerus and femur per side. A segment absent or cut by the scan's end is reported as such, never guessed.
  frames    origin and three axes per segment. Long axis: the line through the segment's joints when both are present,
            otherwise the bone's principal axis (PCA) signed by the joint that is present. Second axis: the body's
            left-right line (between paired joints or paired bones) made orthogonal; if no pair exists, the bone's second
            principal axis. Third: cross product.
Grid tolerance: the contact zone is the long bone's surface within CONTACT_VOX voxels of its closest approach to the
partner bone (listed in docs/hardcoded-numbers.md; to be checked in the B0 pictures). A bone that touches any face of
the scan box is "cut"; a cut bone without its joint gets no frame (its region falls to the neighbouring segments).
args: <labels dir> <cases json> <out dir>"""
import os, sys, json, numpy as np
from scipy import ndimage as ndi
VOX = 1.5
CONTACT_VOX = 3

def sphere_fit(P):
    A = np.c_[2 * P, np.ones(len(P))]; b = (P ** 2).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None); c = x[:3]; r = np.sqrt(max(x[3] + c @ c, 0)); return c, r

def surface(m): return m & ~ndi.binary_erosion(m)

def cut(m, L):
    """True when the mask touches any face of the scan's box (an end of the scan, or its side edge), or touches the
    unknown region outside the scanner's field of view (255, labels_v2)."""
    if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any() or m[:, :, 0].any() or m[:, :, -1].any(): return True
    sl = ndi.find_objects(m.astype(np.uint8))
    if not sl or sl[0] is None: return False
    box = tuple(slice(max(0, q.start - 1), q.stop + 1) for q in sl[0])
    return bool((ndi.binary_dilation(m[box]) & (L[box] == 255)).any())

def ball_joint(L, long_ids, partner_ids):
    A = np.isin(L, long_ids); B = np.isin(L, partner_ids)
    if A.sum() < 50 or B.sum() < 50: return None
    dB = ndi.distance_transform_edt(~B); S = surface(A); d = dB[S]
    zone = np.argwhere(S)[d <= d.min() + CONTACT_VOX]
    if len(zone) < 20: return None
    c, r = sphere_fit(zone.astype(float)); res = np.abs(np.linalg.norm(zone - c, axis=1) - r).mean()
    return dict(centre=(c * VOX).tolist(), radius_mm=float(r * VOX), zone=len(zone), fit_residual_mm=float(res * VOX), bone_cut=cut(A, L))

def pca(P):
    m = P.mean(0); w, v = np.linalg.eigh(np.cov((P - m).T)); return m, v[:, ::-1].T   # rows: principal axes, largest first

def frame(origin, long_ax, lr=None, fallback=None):
    z = long_ax / np.linalg.norm(long_ax)
    x = lr if lr is not None else fallback
    x = x - z * (x @ z); x /= np.linalg.norm(x); y = np.cross(z, x)
    return dict(origin=np.asarray(origin).tolist(), axes=np.stack([x, y, z]).tolist())

def run(L, ids):
    I = lambda *n: [ids[k] for k in n if k in ids]
    out = dict(joints={}, segments={})
    vert, part = {}, {}      # whole vertebrae; vertebrae cut by the scan box (centroid of the part in view)
    for p, n in (('C', 7), ('T', 12), ('L', 5)):
        for i in range(1, n + 1):
            m = L == ids['vertebrae_%s%d' % (p, i)]
            if m.sum() > 50: (part if cut(m, L) else vert)['%s%d' % (p, i)] = np.argwhere(m).mean(0) * VOX
    order = ['C%d' % i for i in range(1, 8)] + ['T%d' % i for i in range(1, 13)] + ['L%d' % i for i in range(1, 6)]
    seq = [k for k in order if k in vert]
    for a, b in zip(seq, seq[1:]):
        if order.index(b) == order.index(a) + 1: out['joints']['%s-%s' % (a, b)] = ((vert[a] + vert[b]) / 2).tolist()
    for side in ('left', 'right'):
        j = ball_joint(L, I('femur_' + side), I('hip_' + side))
        if j: out['joints']['hip_' + side] = j
        j = ball_joint(L, I('humerus_' + side), I('scapula_' + side))
        if j: out['joints']['shoulder_' + side] = j
    J = out['joints']; P = lambda k: np.array(J[k]['centre'] if isinstance(J[k], dict) else J[k])
    def pair(a):
        return P(a + '_right') - P(a + '_left') if (a + '_left') in J and (a + '_right') in J else None
    lr_hip, lr_sh = pair('hip'), pair('shoulder')
    def bone_lr(n):   # left-right from a paired bone's centroids
        l, r = L == ids.get(n + '_left', -1), L == ids.get(n + '_right', -1)
        return (np.argwhere(r).mean(0) - np.argwhere(l).mean(0)) * VOX if l.sum() > 50 and r.sum() > 50 else None
    lr_body = next((v for v in (lr_hip, lr_sh, bone_lr('scapula'), bone_lr('hip'), bone_lr('clavicula'), bone_lr('femur'), bone_lr('humerus')) if v is not None), None)
    # spine segments: line through the vertebra centroids, upwards
    for seg, pre in (('neck', 'C'), ('thorax', 'T'), ('lumbar', 'L')):
        pts = np.array([vert[k] for k in seq if k.startswith(pre)]); partial = False
        if len(pts) < 3:      # belly- or chest-only scans: fall back on the vertebrae the scan cuts (their visible parts)
            alls = [k for k in order if k.startswith(pre) and (k in vert or k in part)]
            if len(alls) >= 3: pts = np.array([vert.get(k, part.get(k)) for k in alls]); partial = True
        if len(pts) >= 3:
            m, ax = pca(pts); up = ax[0] if ax[0][2] > 0 else -ax[0]   # RAS: +z is up; sign only
            out['segments'][seg] = dict(frame(pts[np.argmin(pts[:, 2])], up, lr_body, ax[1]), vertebrae=len(pts), partial=partial)
    # pelvis: origin between the hip joints, up towards L5 / the lumbar spine
    pel = np.isin(L, I('hip_left', 'hip_right', 'sacrum'))
    if pel.sum() > 500 and (not cut(pel, L) or lr_hip is not None):
        m, ax = pca(np.argwhere(pel)[::7] * VOX); o = (P('hip_left') + P('hip_right')) / 2 if lr_hip is not None else m
        up = (vert['L5'] - o) if 'L5' in vert else (ax[0] if ax[0][2] > 0 else -ax[0])
        out['segments']['pelvis'] = dict(frame(o, up, lr_hip if lr_hip is not None else lr_body, ax[1]), cut=cut(pel, L))
    skull = np.isin(L, I('skull'))
    c1 = L == ids['vertebrae_C1']
    if skull.sum() > 500 and c1.sum() > 50:            # the head hangs on C1
        m, ax = pca(np.argwhere(skull)[::7] * VOX); a = np.argwhere(c1).mean(0) * VOX   # C1 centroid, even if C1 is partly cut
        out['segments']['head'] = dict(frame(a, m - a, lr_body, ax[1]), cut=cut(skull, L), anchor='C1')
    elif skull.sum() > 500:                            # head-only scan ending above C1 (body_rectify keeps only a skull that holds the brain)
        m, ax = pca(np.argwhere(skull)[::7] * VOX)
        out['segments']['head'] = dict(frame(m, np.array([0., 0., 1.]), lr_body, ax[1]), cut=cut(skull, L), anchor='skull')   # RAS +z = up
    for side in ('left', 'right'):
        for bone, joint in (('femur', 'hip'), ('humerus', 'shoulder')):
            b = L == ids[bone + '_' + side]
            jk = joint + '_' + side
            if b.sum() < 200 or (cut(b, L) and jk not in J): continue     # a cut bone without its joint has no reliable frame
            m, ax = pca(np.argwhere(b)[::3] * VOX); jk = joint + '_' + side
            o = P(jk) if jk in J else None
            long_ax = ax[0] if o is None else (ax[0] if ax[0] @ (m - o) > 0 else -ax[0])   # from the joint towards the far end
            out['segments'][bone + '_' + side] = dict(frame(o if o is not None else m, long_ax, lr_body, ax[1]), cut=cut(b, L), joint=o is not None)
        g = np.isin(L, I('clavicula_' + side, 'scapula_' + side))
        if g.sum() > 200 and not cut(g, L):
            m, ax = pca(np.argwhere(g)[::3] * VOX)
            out['segments']['girdle_' + side] = dict(frame(m, ax[0] if ax[0][2] > 0 else -ax[0], lr_body, ax[1]), cut=cut(g, L))
    return out

def _ids(src):
    for f in ('label_ids_v2.json', 'label_ids.json'):
        if os.path.exists(os.path.join(src, f)): return json.load(open(os.path.join(src, f)))['ids']

def _one(a):
    src, e = a; L = np.load(os.path.join(src, e['case'] + '.npz'))['labels']
    try: return e['case'], dict(e, **run(L, _ids(src)))
    except Exception as x: return e['case'], dict(e, failed='%s %s' % (type(x).__name__, str(x)[:200]))

if __name__ == '__main__':
    """args: <labels dir> <cases json, or 'all'> <out dir> [workers]"""
    from concurrent.futures import ProcessPoolExecutor
    src, cases, dst = sys.argv[1:4]; W = int(sys.argv[4]) if len(sys.argv) > 4 else 1; os.makedirs(dst, exist_ok=True)
    E = [dict(case=f[:-4], group='') for f in sorted(os.listdir(src)) if f.endswith('.npz')] if cases == 'all' else json.load(open(cases))
    R = {}
    with ProcessPoolExecutor(W) as ex:
        for k, (c, r) in enumerate(ex.map(_one, [(src, e) for e in E], chunksize=4), 1):
            R[c] = r
            if k % 50 == 0 or 'failed' in r: print(k, c, r.get('failed', sorted(r['segments'])), flush=True)
    json.dump(R, open(os.path.join(dst, 'b0_frames.json'), 'w'), indent=1)
