"""MARROW 3.0: train the view model (cross-sections + lengthwise cuts, generated lengthwise cuts first).
python m3v_train_job.py <private dataset repo>   env: RUN, STEPS, BATCH, EVERY, MINUTES, IDS_FROM, GUIDES (0 = cross-sections only)"""
import os, sys, json, time, copy, hashlib, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import m3_data as D, m3v_data as VD, m3v_model as VM, m3v_gen as VG
from huggingface_hub import HfApi, snapshot_download, hf_hub_download
E = lambda k, d: type(d)(os.environ.get(k, d))
repo = sys.argv[1]; RUN = E('RUN', 'v_smoke'); STEPS = E('STEPS', 300); BATCH = E('BATCH', 16); EVERY = E('EVERY', 3000); MINUTES = E('MINUTES', 0); GUIDES = bool(E('GUIDES', 1))
LR = 2e-4; W = '/content/m3t'; SRC = 'm3_legs_v1'; OUT = 'm3_runs/' + RUN; tok = os.environ['HF_TOKEN']; api = HfApi(token=tok); dev = 'cuda'; os.makedirs(W + '/out', exist_ok=True)
ids = None
for src in (os.environ.get('IDS_FROM', ''), RUN):
    try: ids = json.load(open(hf_hub_download(repo, 'm3_runs/%s/ids.json' % src, repo_type='dataset', token=tok))); break
    except Exception: pass
if ids is None:                                                       # listing the whole store is slow: only when no run fixed the scan list
    ids = sorted(f.split('/')[-1][:4] for f in api.list_repo_tree(repo, SRC, repo_type='dataset') for f in [f.path] if f.endswith('.json') and '_log' not in f)
json.dump(ids, open(W + '/out/ids.json', 'w')); api.upload_file(path_or_fileobj=W + '/out/ids.json', path_in_repo=OUT + '/ids.json', repo_id=repo, repo_type='dataset')
need = [i for i in ids if not os.path.exists('%s/npy/%s.ok' % (W, i))]
for k in range(0, len(need), 40):
    snapshot_download(repo, repo_type='dataset', token=tok, local_dir=W + '/dl', allow_patterns=['%s/%s.*' % (SRC, i) for i in need[k:k + 40]]); os.makedirs(W + '/npy', exist_ok=True)
    for i in need[k:k + 40]: os.replace('%s/dl/%s/%s.json' % (W, SRC, i), '%s/npy/%s.json' % (W, i))
    D.unpack('%s/dl/%s' % (W, SRC), W + '/npy')
held = {i for i in ids if int(hashlib.md5(i.encode()).hexdigest(), 16) % 20 == 0}; legs = D.legs_of(W + '/npy', set(ids) - held); test = D.legs_of(W + '/npy', held)
print('scans', len(ids), 'train legs', len(legs), 'held-out legs', len(test), flush=True); r = np.random.default_rng(0)
tone = D.Tone().fit(np.concatenate([(lambda a: a[a > -300][::7])(l.section(l.chain[i])) for l in legs for i in r.integers(0, len(l.chain), 4)]))
tilt_sd = float(np.radians(np.std([l.leg[0] * 90 for l in legs]))) / 4
ds = VD.Windows(legs, tone, tilt_sd=tilt_sd, guides=GUIDES); dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, num_workers=min(10, os.cpu_count()), persistent_workers=True, drop_last=True, collate_fn=VD.collate)
DETAIL = E('DETAIL', 0); EDGE = bool(E('EDGE', 0)); model = VM.ViewModel(detail=DETAIL, edge=EDGE).to(dev); ema = copy.deepcopy(model).requires_grad_(False); opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.0); step = 0; log = []
try:
    ck = torch.load(hf_hub_download(repo, OUT + '/last.pt', repo_type='dataset', token=tok, revision=os.environ.get('REV') or None), map_location=dev, weights_only=False)   # our own checkpoint; its log holds numpy numbers
    model.load_state_dict(ck['model']); ema.load_state_dict(ck['ema']); opt.load_state_dict(ck['opt']); step = ck['step']; log = ck['log']; tone.q = np.asarray(ck['tone'], np.float32); print('resumed at', step, flush=True)
except Exception as e:
    print('fresh start (%s)' % type(e).__name__, flush=True)
    if os.environ.get('MUST_RESUME'): raise
print('params %.1fM batch %d guides %s' % (sum(p.numel() for p in model.parameters()) / 1e6, BATCH, GUIDES), flush=True)
dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16; scaler = torch.amp.GradScaler(enabled=dt == torch.float16)
def pieces(hu, seg):
    """Bone continuity reading: connected bone pieces (grey value above 300, at least 200 voxels) in thigh and lower-leg stacks."""
    import cc3d; out = {}
    for name, sid in (('thigh', 1), ('lower leg', 3)):
        v = hu[seg == sid] > 300
        if v.any(): st = cc3d.statistics(cc3d.connected_components(v, connectivity=26)); out[name] = int((st['voxel_counts'][1:] >= 200).sum())
    return out
def held_out():
    ema.eval(); tl = torch.utils.data.DataLoader(VD.Windows(test, tone, length=320, seed=777, guides=GUIDES), batch_size=BATCH, num_workers=4, collate_fn=VD.collate); g = torch.Generator(device=dev).manual_seed(5); torch.manual_seed(5)
    tot = np.zeros((4, 2)); cnt = np.zeros((4, 2))
    with torch.no_grad(), torch.autocast('cuda', dtype=dt):
        for b in tl:
            b = {k: v.to(dev) for k, v in b.items()}; l, use = VM.loss_fn(ema, b, per_view=True, gen=g)
            for k in range(4):
                for j in range(2): m = (b['seg'] == k) & ((b['kind'] > 0) == bool(j)) & use; tot[k, j] += float(l[m].sum()); cnt[k, j] += int(m.sum())
    a = (tot / np.maximum(cnt, 1)).round(4); r_ = {n: dict(cross=a[k, 0], lengthwise=a[k, 1]) for k, n in enumerate(('hip', 'thigh', 'knee', 'lower leg'))}; print('held-out loss at', step, r_, flush=True); return r_
def sheet(tag):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, imageio
    ema.eval(); w = lambda a: np.clip((a + 160) / 400, 0, 1)
    for leg in (test or legs)[:2]:
        t0 = time.time(); o = VG.gen_leg(ema, tone, leg, dev, use_guides=GUIDES); n = len(o['gen']); pick = np.round(np.linspace(0, n - 1, 10)).astype(int); ng = len(o['guide_names']) if GUIDES else 0
        fig, ax = plt.subplots(2, 10 + ng, figsize=(2 * (10 + ng), 4.3), facecolor='#111')
        for row, key in ((0, 'real'), (1, 'gen')):
            for i in range(ng): a = ax[row, i]; a.imshow(w(o[key + '_guides'][i]), cmap='gray', vmin=0, vmax=1); a.set_title(o['guide_names'][i] + (' (made first)' if row else ''), color='w', fontsize=8)
            for i, k in enumerate(pick): a = ax[row, ng + i]; a.imshow(w(o[key][k]), cmap='gray', vmin=0, vmax=1); a.set_title(['hip', 'thigh', 'knee', 'lower leg'][o['seg'][k]], color='w', fontsize=8)
            ax[row, 0].set_ylabel(('real' if row == 0 else 'generated') + ' %s %s' % (leg.pid, leg.side), color='w', fontsize=9)
        for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
        plt.subplots_adjust(left=0.015, right=0.999, top=0.93, bottom=0.01, wspace=0.02, hspace=0.12); plt.savefig('%s/out/sheet_%s_%s_%s.png' % (W, tag, leg.pid, leg.side), dpi=70, facecolor='#111'); plt.close()
        np.savez_compressed('%s/out/gen_%s_%s_%s.npz' % (W, tag, leg.pid, leg.side), **{k: (np.round(v).astype(np.int16) if k != 'seg' else v) for k, v in o.items() if isinstance(v, np.ndarray)})
        side = lambda v: np.concatenate([w(v[o['seg'] == 1][:, :, 127]), w(v[o['seg'] == 3][:, :, 127])]) if (o['seg'] == 1).any() and (o['seg'] == 3).any() else w(v[:, :, 127])
        imageio.imwrite('%s/out/along_%s_%s_%s.png' % (W, tag, leg.pid, leg.side), (np.concatenate([np.repeat(side(o['real']), 2, 0), np.repeat(side(o['gen']), 2, 0)], 1) * 255).astype(np.uint8))
        pr, pg = pieces(o['real'], o['seg']), pieces(o['gen'], o['seg']); log.append(('pieces', step, leg.pid, leg.side, pr, pg))
        print('generated leg', leg.pid, leg.side, n, 'sections', round(time.time() - t0), 's; bone pieces real', pr, 'generated', pg, flush=True)
def save():
    torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, log=log, tone=tone.q.tolist(), cfg=dict(guides=GUIDES, detail=DETAIL, edge=EDGE), held=sorted(held)), W + '/out/last.pt')
    json.dump(dict(step=step, log=log[-300:]), open(W + '/out/log.json', 'w')); api.upload_folder(folder_path=W + '/out', path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='%s step %d' % (RUN, step))
t0 = time.time(); last_save = time.time(); acc = []; s0 = step; torch.backends.cuda.matmul.allow_tf32 = True
while step < STEPS:
    for b in dl:
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        for g in opt.param_groups: g['lr'] = LR * min(1, (step + 1) / 1000)
        with torch.autocast('cuda', dtype=dt): loss = VM.loss_fn(model, b)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
        with torch.no_grad():
            d = min(0.9999, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.lerp_(pm, 1 - d)
        step += 1; acc.append(float(loss.detach()))
        if step % 50 == 0:
            last = float(np.mean(acc)); log.append((step, last)); acc = []
            print('step', step, 'loss %.4f' % last, '%.2f steps/s' % ((step - s0) / (time.time() - t0)), 'gpu mem %.1f GB' % (torch.cuda.max_memory_allocated() / 2 ** 30), flush=True)
        if time.time() - last_save > 1800: save(); last_save = time.time()
        if step % EVERY == 0 or step >= STEPS:
            if test: log.append(('held', step, held_out()))
            sheet('%06d' % step); save(); last_save = time.time(); t0 += 0
        if step >= STEPS or (MINUTES and time.time() - t0 > MINUTES * 60): break
    if MINUTES and time.time() - t0 > MINUTES * 60: break
save(); print('done', step, flush=True)
