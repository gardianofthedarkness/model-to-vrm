"""Carry generated leg sections back into her pose: a grey-value volume on her own grid, hip centre to ankle.
python her_back.py <her dir with elf0.json, elf0_grid.npz> <left.npz> <right.npz> <out.npz> [voxel mm]"""
import sys, json, numpy as np
from scipy.ndimage import map_coordinates
d, out = sys.argv[1], sys.argv[4]; vx = float(sys.argv[5]) if len(sys.argv) > 5 else 1.5
meta = json.load(open(d + '/elf0.json')); g = np.load(d + '/elf0_grid.npz'); lo, n = g['lo'], g['n']
ax = [np.arange(lo[i] + vx / 2, lo[i] + n[i], vx) for i in range(3)]; vol = np.full([len(a) for a in ax], -1024, np.int16)
P = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3); N = 256
for side, f in (('left', sys.argv[2]), ('right', sys.argv[3])):
    z = np.load(f); hu = z['hu'] if 'hu' in z.files else None; m = meta[side]; fr = m['frames']
    if hu is None:                                                    # test mode: the outline stacks themselves
        hu = np.concatenate([z['thigh_' + side], z['shank_' + side]]); seg = np.r_[np.ones(len(z['thigh_' + side])), 3 * np.ones(len(z['shank_' + side]))]
    else: seg = z['seg']
    own = (P[:, 0] < 0) if side == 'left' else (P[:, 0] >= 0); val = np.full(len(P), -1024.0)
    for name, sid, px in (('thigh', 1, 1.0), ('shank', 3, 0.8)):
        st = hu[seg == sid].astype(np.float32); F = {k: np.array(v) if isinstance(v, list) else v for k, v in fr[name].items()}
        q = P - F['o']; s = q @ F['z']; ok = own & (s >= 0) & (s <= (len(st) - 1) * 2.5)
        c = np.stack([s[ok] / 2.5, -(q[ok] @ F['y']) / px + N / 2 - 0.5, (q[ok] @ F['x']) / px + N / 2 - 0.5])
        val[ok] = map_coordinates(st, c, order=1, mode='constant', cval=-1024)
    v = val.reshape(vol.shape); vol = np.maximum(vol, np.round(v).astype(np.int16))
np.savez_compressed(out, vol=vol, lo=lo, vx=vx); print('volume', vol.shape, 'filled', float((vol > -300).mean().round(3)))
