"""Her legs as the section model's input: her closed skin as a filled volume and her fitted bone segments as labels,
cut by the same section maker as the scans. Only the outline of each section is used (the fill value is a placeholder).
python her_prep.py <vox_body npz> <labels.json> <out dir>"""
import sys, json, numpy as np, igl
sys.path.insert(0, 'E:/code/model-to-vrm/research/marrow3'); import leg_chain as LC, enhance_io as IO
d = np.load(sys.argv[1], allow_pickle=True); names = IO.names_pb(open(sys.argv[2]).read()); idx = {v: k for k, v in names.items()}; out = sys.argv[3]
R = np.diag([-1000.0, -1000.0, 1000.0])                              # her frame (left +x, front -y, metres) -> scanner frame (left -x, front +y, mm)
V = d['skin_V'] @ R; F = d['skin_F']; seg = [str(s) for s in d['seg_names']]
cc = (d['origin'] + (d['ijk'] + 0.5) * float(d['h'])) @ R; bs = d['boneseg']
top = cc[bs == seg.index('Hips')][:, 2].max() + 130                  # room for the hip cube above the pelvis
lo = np.floor(np.r_[V[V[:, 2] < top][:, :2].min(0) - 3, V[:, 2].min() - 3]); hi = np.ceil(np.r_[V[V[:, 2] < top][:, :2].max(0) + 3, top])
lo[0], hi[0] = max(lo[0], -260), min(hi[0], 260)                      # the arms of the T-pose are not part of the legs
n = (hi - lo).astype(int); A = np.eye(4); A[:3, 3] = lo + 0.5; print('grid', n, flush=True)
g = [lo[i] + 0.5 + np.arange(n[i]) for i in range(3)]; ct = np.full(n, -1024, np.int16)
for k in range(0, n[2], 16):
    P = np.stack(np.meshgrid(g[0], g[1], g[2][k:k + 16], indexing='ij'), -1).reshape(-1, 3)
    w = igl.fast_winding_number(V, F.astype(np.int64), P) if hasattr(igl, 'fast_winding_number') else igl.fast_winding_number_for_meshes(V, F.astype(np.int64), P)
    ct[:, :, k:k + 16] = np.where(np.abs(w) > 0.5, 40, -1024).reshape(n[0], n[1], -1)
print('filled', float((ct > -300).mean().round(3)), flush=True)
pb = np.zeros(n, np.uint8); vt = np.zeros(n, np.uint8); rb = np.zeros(n, np.uint8)
MAP = dict(Leg='femur', Shin='tibia', Patella='patella', Talus='tarsal', Foot='metatarsal', ToeBase='toes', Arm='humerus', ForeArm='ulna', Radius='radius', Hand='carpal')
h = float(d['h']) * 1000
for si, sn in enumerate(seg):
    p = cc[bs == si]
    if not len(p): continue
    side = 'left' if sn.startswith('Left') else 'right' if sn.startswith('Right') else None
    for q in p:                                                       # each 5 mm cube paints its block of the 1 mm grid
        a = np.clip(np.round(q - h / 2 - lo).astype(int), 0, n); b = np.clip(np.round(q + h / 2 - lo).astype(int), 0, n)
        if (b <= a).any(): continue
        sl = (slice(a[0], b[0]), slice(a[1], b[1]), slice(a[2], b[2]))
        if side and sn[len(side):] in MAP: pb[sl] = idx['%s_%s' % (MAP[sn[len(side):]], side)]
        elif sn == 'Hips': vt[sl] = 26 if q[0] < 0 else 27               # scanner frame: left is -x
        else: rb[sl] = 1
arrays, meta = LC.cut_legs(ct, A, pb, vt, rb, names)
np.savez_compressed(out + '/elf0.npz', **arrays); json.dump(meta, open(out + '/elf0.json', 'w')); np.savez_compressed(out + '/elf0_grid.npz', lo=lo, n=n, R=R)
print({k: v.shape for k, v in arrays.items()}); print({s: {k: m.get(k) for k in ('angles', 'hip_radius', 'hip_gap', 'knee_gap', 'femur_len', 'tibia_len')} for s, m in meta.items()})
