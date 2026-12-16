"""Pictures of her legs: input outline, generated grey values (front and side cuts through each leg). python her_show.py <vol.npz> <out.png> <title>"""
import sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
z = np.load(sys.argv[1]); v = z['vol'].astype(np.float32); vx = float(z['vx']); body = v > -300
fig, ax = plt.subplots(1, 6, figsize=(15, 9), facecolor='#111'); w = lambda a: np.clip((a + 160) / 400, 0, 1)
xs = np.arange(v.shape[0]); halves = [xs < v.shape[0] // 2, xs >= v.shape[0] // 2]
ims = [(body.any(1).T[::-1].astype(float), 'input: her outline, front'), (v.max(1).T[::-1], 'bones seen through, front')]
for h, nm in zip(halves, ('her left leg', 'her right leg')):
    sub = v[h]; b = sub > 200; cy = int(np.round(np.average(np.arange(sub.shape[1]), weights=b.sum((0, 2)) + 1e-6))); cx = int(np.round(np.average(np.arange(sub.shape[0]), weights=b.sum((1, 2)) + 1e-6)))
    ims += [(w(sub[:, cy, :].T[::-1]), nm + ', front cut'), (w(sub[cx, :, :].T[::-1]), nm + ', side cut')]
for a, (im, t) in zip(ax, ims):
    a.imshow(im if 'bones' not in t else np.clip((im - 100) / 900, 0, 1), cmap='gray', vmin=0, vmax=1, aspect='equal'); a.set_title(t, color='w', fontsize=10); a.axis('off')
fig.suptitle(sys.argv[3], color='w', fontsize=12); plt.tight_layout(); plt.savefig(sys.argv[2], dpi=80, facecolor='#111'); print('saved')
