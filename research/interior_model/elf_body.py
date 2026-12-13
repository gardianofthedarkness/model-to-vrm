"""The elf in the body generator's input form (body_cache_v1), from her mesh and the anatomy atlas fitted into her.

A CT scan gives the generator three things; here each comes from the same code as for the scans:
  body      her mesh solid (generalized winding number; hair and cloth count as body, see elf_shell.py) on the 2 mm grid
            -> tokens, shell features and shell flags by body_cache.tokens.
  frames    her atlas bones voxelised at 1.5 mm under the scan label names -> body_frames.run (joints, segment frames).
  segments  nearest bone segment per token and coordinates in its frame, as body_cache.skeleton (nearest bone voxel by
            KD-tree instead of a full-volume distance transform; same definition).
Pose and size: mesh units -> mm by her fitted real size (rig_stage/r3/real_size.json, ANSUR women 20-35); RAS axes
(scan grid: +x patient right, +y front, +z up; her mesh: +x her left, -y front, +z up). Age / sex for the generator from
the elf profile (adult woman, 28).
Writes <out>/elf.npz (the body_cache fields, no nodes), elf_frames.json, elf_meta.json.
args: <elf_pipe dir> <out dir>; env SCALE_KEY (default scale; robust_scale for a figure in shoes, whose foot measures are not hers)"""
import os, sys, json, time, numpy as np, igl
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body_frames, body_cache
from body_cache import F, MM, SRC_MM, SEGS
t0 = time.time()
def log(*a): print('EB %5.0fs' % (time.time() - t0), *a, flush=True)
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
S = json.load(open(os.path.join(src, 'rig_stage/r3/real_size.json')))[os.environ.get('SCALE_KEY', 'scale')] * 1000.0          # mm per mesh unit
to_ras = lambda P: np.c_[-P[:, 0], -P[:, 1], P[:, 2]] * S
V = to_ras(np.load(os.path.join(src, 'parts/orig_colours.npz'))['V'].astype(np.float64)); Fm = np.load(os.path.join(src, 'parts/orig_normals.npz'))['F'].astype(np.int64)
A = np.load(os.path.join(src, 'anatomy_dense/atlas_warp.npz'), allow_pickle=True); AV = to_ras(A['V'].astype(np.float64)); an = [str(n) for n in A['names']]; aobj = A['obj']; FB = A['F_bone'].astype(np.int64)
PAD = 2 * F * MM                                                                                   # 32 mm of outside around the body
corner = V.min(0) - PAD; log('scale %.1f mm/unit, body %s mm' % (S, (V.max(0) - V.min(0)).round()))

# body solid on the 2 mm grid: winding number on 16 mm cells first, then 2 mm voxels only in cells near the body
def wn(Vx, Fx, Q, signed=True):
    w = np.concatenate([igl.fast_winding_number(Vx, Fx, np.ascontiguousarray(q)) for q in np.array_split(Q, max(1, len(Q) // 2000000))]); return (w if signed else np.abs(w)) > 0.5  # mirrored atlas bones are inside out
tmp = os.path.join(out, 'body_tmp.npz')
if os.path.exists(tmp):
    z = np.load(tmp); body = np.unpackbits(z['body'])[:np.prod(z['shape'])].reshape(z['shape']).astype(bool); tok, feat, shell, Gt = z['tok'], z['feat'], z['shell'], z['Gt']
else:
    G = np.ceil((V.max(0) + PAD - corner) / (F * MM)).astype(int); N2 = G * F
    cc = np.argwhere(np.ones(G, bool)); cw = wn(V, Fm, corner + (cc * F + (F - 1) / 2) * MM)
    near = np.zeros(G, bool); near[tuple(cc[cw].T)] = True
    from scipy import ndimage as ndi
    near = ndi.binary_dilation(near, iterations=1); cells = np.argwhere(near)
    off = np.stack(np.meshgrid(*[np.arange(F)] * 3, indexing='ij'), -1).reshape(-1, 3)
    body = np.zeros(N2, bool)
    for ch in np.array_split(cells, max(1, len(cells) // 4000)):
        vox = (ch[:, None] * F + off[None]).reshape(-1, 3); body[tuple(vox.T)] = wn(V, Fm, corner + vox * MM)
    log('body voxels', int(body.sum()), 'litres %.1f' % (body.sum() * MM ** 3 / 1e6))
    class _T: outside = 1
    P2 = np.where(body, 0, 1).astype(np.uint16)
    _, Gt, tok, feat, shell = body_cache.tokens(P2, _T()); log('tokens', len(tok), 'shell', int(shell.sum()))
    np.savez_compressed(tmp, body=np.packbits(body), shape=np.array(body.shape), tok=tok, feat=feat, shell=shell, Gt=np.array(Gt))

# bones under the scan label names, 1.5 mm, in a crop around the bones
SKULL = ['Frontal bone', 'Parietal bone.l', 'Parietal bone.r', 'Occipital bone', 'Temporal bone.l', 'Temporal bone.r', 'Sphenoid bone', 'Ethmoid bone',
         'Maxilla.l', 'Maxilla.r', 'Zygomatic bone.l', 'Zygomatic bone.r', 'Nasal bone.l', 'Nasal bone.r', 'Mandible', 'Lacrimal bone.l', 'Lacrimal bone.r',
         'Palatine bone.l', 'Palatine bone.r', 'Vomer', 'Inferior nasal concha.l', 'Inferior nasal concha.r']
NAMES = {'skull': SKULL, 'vertebrae_C1': ['Atlas (C1)'], 'vertebrae_C2': ['Axis (C2)'], 'sacrum': ['Sacrum']}
for p, n in (('C', 7), ('T', 12), ('L', 5)):
    for i in range(3 if p == 'C' else 1, n + 1): NAMES['vertebrae_%s%d' % (p, i)] = ['Vertebra %s%d' % (p, i)]
for sd, s in (('left', 'l'), ('right', 'r')):
    for k, n in (('hip', 'Hip bone'), ('femur', 'Femur'), ('humerus', 'Humerus'), ('scapula', 'Scapula'), ('clavicula', 'Clavicle')): NAMES[k + '_' + sd] = [n + '.' + s]
ids = {k: i + 1 for i, k in enumerate(NAMES)}
fobj = aobj[FB[:, 0]]
bones = {}
for k, ns in NAMES.items():
    oi = [an.index(n) for n in ns if n in an]
    if not oi: log('missing in atlas', k, ns); continue
    Fk = FB[np.isin(fobj, oi)]; vi = np.unique(Fk); lo = np.floor((AV[vi].min(0) - corner) / SRC_MM).astype(int) - 1; hi = np.ceil((AV[vi].max(0) - corner) / SRC_MM).astype(int) + 2
    q = np.argwhere(np.ones(hi - lo, bool)) + lo; m = wn(AV, Fk, corner + q * SRC_MM, signed=False); bones[k] = q[m]
    if not m.any(): log('empty after voxelising', k, len(Fk), 'faces'); del bones[k]
blo = np.min([b.min(0) for b in bones.values()], 0) - 4; bhi = np.max([b.max(0) for b in bones.values()], 0) + 5
L = np.zeros(bhi - blo, np.uint8)
for k, q in bones.items(): L[tuple((q - blo).T)] = ids[k]
log('bone crop', L.shape, {k: len(q) for k, q in bones.items() if k in ('skull', 'femur_left', 'vertebrae_L5', 'hip_left')})
fr = body_frames.run(L, ids)
for s in fr['segments'].values(): s['origin'] = (np.array(s['origin']) + blo * SRC_MM).tolist()
for k, j in fr['joints'].items():
    if isinstance(j, dict): j['centre'] = (np.array(j['centre']) + blo * SRC_MM).tolist()
    else: fr['joints'][k] = (np.array(j) + blo * SRC_MM).tolist()
log('segments', sorted(fr['segments']), 'joints', len(fr['joints']))

# nearest segment per token (nearest voxel of a segment's bones) and its frame coordinates
part = {'head': ['skull'], 'neck': ['vertebrae_C%d' % i for i in range(1, 8)], 'thorax': ['vertebrae_T%d' % i for i in range(1, 13)],
        'lumbar': ['vertebrae_L%d' % i for i in range(1, 6)], 'pelvis': ['hip_left', 'hip_right', 'sacrum']}
for sd in ('left', 'right'): part.update({'girdle_' + sd: ['clavicula_' + sd, 'scapula_' + sd], 'humerus_' + sd: ['humerus_' + sd], 'femur_' + sd: ['femur_' + sd]})
pts, lab = [], []
for k, name in enumerate(SEGS):
    if name not in fr['segments']: continue
    for b in part[name]:
        if b in bones: pts.append(bones[b] * SRC_MM); lab.append(np.full(len(bones[b]), k))
pts = np.concatenate(pts); lab = np.concatenate(lab)
cen = (tok * F + (F - 1) / 2.0) * MM; seg = lab[cKDTree(pts).query(cen)[1]].astype(np.int8)
segpos = np.zeros((len(tok), 3), np.float32); skel = []
for k, name in enumerate(SEGS):
    if name not in fr['segments']: continue
    o = np.array(fr['segments'][name]['origin']); Ax = np.array(fr['segments'][name]['axes'])
    m = seg == k; segpos[m] = (cen[m] - o) @ Ax.T / 10.0; skel.append(np.r_[k, o / 10.0, Ax.ravel()])
np.savez_compressed(os.path.join(out, 'elf.npz'), idx=tok.astype(np.int16), feat=feat, shell=shell, seg=seg, segpos=segpos.astype(np.float16), skel=np.array(skel, np.float32),
                    body=np.packbits(body), body_shape=np.array(body.shape), corner_mm=corner, scale_mm_per_unit=S)
json.dump(fr, open(os.path.join(out, 'elf_frames.json'), 'w'), indent=1)
json.dump(dict(age=28, sex='f', scale_mm_per_unit=S, tokens=int(len(tok)), shell=int(shell.sum()), grid_tokens=[int(g) for g in Gt],
               tokens_per_segment={SEGS[k]: int((seg == k).sum()) for k in range(len(SEGS))}), open(os.path.join(out, 'elf_meta.json'), 'w'), indent=1)
log('done', out)
