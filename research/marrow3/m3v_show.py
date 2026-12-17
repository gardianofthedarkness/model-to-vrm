"""Sheet of one generated leg: lengthwise cuts (made first) and cross-sections, real above generated when the real leg exists.
python m3v_show.py <gen npz> <out png> <title> [real: 1/0]"""
import sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
z = np.load(sys.argv[1]); real = len(sys.argv) < 5 or sys.argv[4] == '1'; w = lambda a: np.clip((a.astype(np.float32) + 160) / 400, 0, 1)
names = [str(s) for s in z['names']]; ng = len(names); seg = z['seg']; pick = np.round(np.linspace(0, len(seg) - 1, 10)).astype(int); rows = (['real'] if real else []) + ['gen']
fig, ax = plt.subplots(len(rows), ng + 10, figsize=(2 * (ng + 10), 2.15 * len(rows) + 0.3), facecolor='#111', squeeze=False)
for r, key in enumerate(rows):
    for i in range(ng): ax[r, i].imshow(w(z[key + '_guides'][i]), cmap='gray', vmin=0, vmax=1); ax[r, i].set_title(names[i] + (' (made first)' if key == 'gen' else ''), color='w', fontsize=8)
    for i, k in enumerate(pick): ax[r, ng + i].imshow(w(z[key][k]), cmap='gray', vmin=0, vmax=1); ax[r, ng + i].set_title(['hip', 'thigh', 'knee', 'lower leg'][seg[k]], color='w', fontsize=8)
    ax[r, 0].set_ylabel('real' if key == 'real' else 'generated', color='w', fontsize=10)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
fig.suptitle(sys.argv[3], color='w', fontsize=11); plt.subplots_adjust(left=0.012, right=0.999, top=0.86 if len(rows) > 1 else 0.8, bottom=0.01, wspace=0.02, hspace=0.14); plt.savefig(sys.argv[2], dpi=75, facecolor='#111'); print('saved', sys.argv[2])
