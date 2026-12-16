import sys, time, numpy as np, torch
sys.path.insert(0, 'E:/code/model-to-vrm/research/marrow3'); import m3_data as D, m3_model as M
legs = D.legs_of(sys.argv[1]); print('legs', len(legs), [len(l.chain) for l in legs][:6])
r = np.random.default_rng(0); tone = D.Tone().fit(np.concatenate([(lambda a: a[a > -300])(l.section(l.chain[i])) for l in legs for i in r.integers(0, len(l.chain), 6)]))
print('tone', tone.q[[0, 64, 128, 256, 384, 448, 512]].round(0), 'roundtrip', np.abs(tone.inv(tone.fwd(np.array([-100., 0, 50, 300, 1200]))) - np.array([-100., 0, 50, 300, 1200])).max().round(2))
ds = D.Windows(legs, tone, tilt_sd=0.1, seed=0); t = time.time(); b = ds[0]; print('window', {k: tuple(v.shape) for k, v in b.items()}, round(time.time() - t, 2), 's', b['seg'].tolist())
for k in range(1, 40):
    w = ds[k]
    if (w['seg'] == 2).any() or (w['seg'] == 0).any(): b2 = w; break
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 8, figsize=(16, 4.2), facecolor='#111')
for j, w in enumerate((b, b2)):
    for i in range(8): ax[j, i].imshow(w['x'][i], cmap='gray', vmin=-1, vmax=1); ax[j, i].axis('off'); ax[j, i].set_title('%s %.2f' % (['hip', 'thigh', 'knee', 'lower leg'][w['seg'][i]], w['c'][i, 0]), color='w', fontsize=8)
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=80, facecolor='#111')
m = M.SectionModel(d=64, depth=2, heads=2); x = torch.stack([b['x'], b2['x']]); mk = torch.stack([b['mask'], b2['mask']]); c = torch.stack([b['c'], b2['c']]); sg = torch.stack([b['seg'], b2['seg']]); ps = torch.stack([b['pos'], b2['pos']])
l = M.loss_fn(m, x, mk, c, sg, ps); l.backward(); print('loss', float(l.detach()), 'params of the real size', sum(p.numel() for p in M.SectionModel().parameters()) / 1e6, 'M')
known = torch.zeros(2, 8, dtype=torch.bool); known[:, 0] = True; o = M.sample(m, x, known, mk, c, sg, ps, steps=2); print('sample', tuple(o.shape), bool(torch.isfinite(o).all()))
