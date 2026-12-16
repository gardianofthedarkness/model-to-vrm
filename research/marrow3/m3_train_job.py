"""MARROW 3.0 stage S2: train the section model on the stored leg sections. Resumes from its last stored checkpoint.
python m3_train_job.py <private dataset repo>   env: RUN (name), STEPS, BATCH, PATCH, DIM, DEPTH, MAXSCANS, MINUTES"""
import os, sys, json, time, math, copy, hashlib, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import m3_data as D, m3_model as M, m3_gen as G
from huggingface_hub import HfApi, snapshot_download, hf_hub_download
E = lambda k, d: type(d)(os.environ.get(k, d))
repo = sys.argv[1]; RUN = E('RUN', 's2_smoke'); STEPS = E('STEPS', 300); BATCH = E('BATCH', 4); PATCH = E('PATCH', 16); DIM = E('DIM', 384); DEPTH = E('DEPTH', 12)
MAXSCANS = E('MAXSCANS', 0); MINUTES = E('MINUTES', 0); EVERY = E('EVERY', 3000); LR = 2e-4; W = '/content/m3t'; SRC = 'm3_legs_v1'; OUT = 'm3_runs/' + RUN
tok = os.environ['HF_TOKEN']; api = HfApi(token=tok); dev = 'cuda'; os.makedirs(W + '/out', exist_ok=True)
files = sorted(f for f in api.list_repo_files(repo, repo_type='dataset') if f.startswith(SRC + '/') and f.endswith('.json') and '_log' not in f)
ids = [f.split('/')[-1][:4] for f in files]; ids = ids[:MAXSCANS] if MAXSCANS else ids
for src in (os.environ.get('IDS_FROM', ''), RUN):                     # the same scans as an earlier run, or as this run's own start
    try: ids = json.load(open(hf_hub_download(repo, 'm3_runs/%s/ids.json' % src, repo_type='dataset', token=tok))); break
    except Exception: pass
json.dump(ids, open(W + '/out/ids.json', 'w')); api.upload_file(path_or_fileobj=W + '/out/ids.json', path_in_repo=OUT + '/ids.json', repo_id=repo, repo_type='dataset')
need = [i for i in ids if not os.path.exists('%s/npy/%s.ok' % (W, i))]
for k in range(0, len(need), 40):
    snapshot_download(repo, repo_type='dataset', token=tok, local_dir=W + '/dl', allow_patterns=['%s/%s.*' % (SRC, i) for i in need[k:k + 40]])
    os.makedirs(W + '/npy', exist_ok=True)
    for i in need[k:k + 40]: os.replace('%s/dl/%s/%s.json' % (W, SRC, i), '%s/npy/%s.json' % (W, i))
    D.unpack('%s/dl/%s' % (W, SRC), W + '/npy'); print('unpacked', k + 40, len(need), flush=True)
held = {i for i in ids if int(hashlib.md5(i.encode()).hexdigest(), 16) % 20 == 0}
legs = D.legs_of(W + '/npy', set(ids) - held); test = D.legs_of(W + '/npy', held)
print('scans', len(ids), 'train legs', len(legs), 'held-out legs', len(test), 'sections', sum(len(l.chain) for l in legs), flush=True)
r = np.random.default_rng(0)
tone = D.Tone().fit(np.concatenate([(lambda a: a[a > -300][::7])(l.section(l.chain[i])) for l in legs for i in r.integers(0, len(l.chain), 4)]))
ang = np.array([l.leg[:3] * 90 for l in legs]); tilt_sd = float(np.radians(np.std(ang[:, 0]))) / 4        # jitter ball: a quarter of the spread of the knee angle in the data
ds = D.Windows(legs, tone, tilt_sd=tilt_sd); dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, num_workers=min(6, os.cpu_count()), persistent_workers=True, drop_last=True)
FRAMES = bool(E('FRAMES', 0)); model = M.SectionModel(patch=PATCH, d=DIM, depth=DEPTH, heads=DIM // 64, frames=FRAMES).to(dev); ema = copy.deepcopy(model).requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.0); step = 0; log = []
try:
    ck = torch.load(hf_hub_download(repo, OUT + '/last.pt', repo_type='dataset', token=tok), map_location=dev)
    model.load_state_dict(ck['model']); ema.load_state_dict(ck['ema']); opt.load_state_dict(ck['opt']); step = ck['step']; log = ck['log']; tone.q = np.asarray(ck['tone'], np.float32); print('resumed at', step, flush=True)
except Exception as e: print('fresh start (%s)' % type(e).__name__, flush=True)
print('params %.1fM  patch %d  batch %d  tilt sd %.3f rad' % (sum(p.numel() for p in model.parameters()) / 1e6, PATCH, BATCH, tilt_sd), flush=True)
def sheet(tag):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, imageio
    ema.eval(); lg = (test or legs)[:2]; fig, ax = plt.subplots(2 * len(lg), 10, figsize=(20, 4.1 * len(lg)), facecolor='#111')
    for j, leg in enumerate(lg):
        t0 = time.time(); gen, real, mask = G.gen_leg(ema, ds, leg, dev); n = len(gen); pick = np.round(np.linspace(0, n - 1, 10)).astype(int)
        hu_g, hu_r = tone.inv(gen), tone.inv(real); hu_g[mask == 0] = -1024; hu_r[mask == 0] = -1024
        for i, k in enumerate(pick):
            for row, im, nm in ((2 * j, hu_r, 'real'), (2 * j + 1, hu_g, 'generated')):
                a = ax[row, i]; a.imshow(np.clip((im[k] + 160) / 400, 0, 1), cmap='gray', vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([])
                if i == 0: a.set_ylabel('%s %s %s' % (nm, leg.pid, leg.side), color='w', fontsize=9)
                if row == 0: a.set_title(['hip', 'thigh', 'knee', 'lower leg'][leg.chain[k][0]], color='w', fontsize=9)
        np.savez_compressed('%s/out/gen_%s_%s_%s.npz' % (W, tag, leg.pid, leg.side), gen=np.round(hu_g).astype(np.int16), real=np.round(hu_r).astype(np.int16))
        fr = [np.concatenate([np.clip((hu_r[k] + 160) / 400, 0, 1), np.clip((hu_g[k] + 160) / 400, 0, 1)], 1) for k in range(n)]
        imageio.mimsave('%s/out/fly_%s_%s_%s.mp4' % (W, tag, leg.pid, leg.side), [(f * 255).astype(np.uint8) for f in fr], fps=20, macro_block_size=None)
        print('generated leg', leg.pid, leg.side, n, 'sections', round(time.time() - t0), 's', 'mean abs HU diff', float(np.abs(hu_g - hu_r)[mask > 0].mean().round(1)), flush=True)
    plt.subplots_adjust(left=0.02, right=0.999, top=0.96, bottom=0.005, wspace=0.02, hspace=0.02); plt.savefig('%s/out/sheet_%s.png' % (W, tag), dpi=70, facecolor='#111'); plt.close()
def held_out():
    """Loss on fixed held-out windows with fixed noise, by kind of section."""
    ema.eval(); tl = torch.utils.data.DataLoader(D.Windows(test, tone, length=240, seed=777), batch_size=BATCH, num_workers=4); g = torch.Generator(device=dev).manual_seed(5); tot = np.zeros(4); cnt = np.zeros(4); torch.manual_seed(5)
    with torch.no_grad(), torch.autocast('cuda', dtype=dt):
        for b in tl:
            b = {k: v.to(dev) for k, v in b.items()}; l, clean, t = M.loss_fn(ema, b['x'], b['mask'], b['c'], b['seg'], b['pos'], b['frame'], per_section=True, gen=g)
            for k in range(4): m = (b['seg'] == k) & ~clean; tot[k] += float(l[m].sum()); cnt[k] += int(m.sum())
    r = dict(zip(('hip', 'thigh', 'knee', 'lower leg'), (tot / np.maximum(cnt, 1)).round(4).tolist())); print('held-out loss at', step, r, 'sections', cnt.astype(int).tolist(), flush=True); return r
def save():
    torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, log=log, tone=tone.q.tolist(), cfg=dict(patch=PATCH, d=DIM, depth=DEPTH, frames=FRAMES), held=sorted(held)), W + '/out/last.pt')
    json.dump(dict(step=step, log=log[-200:], tone=tone.q.tolist()), open(W + '/out/log.json', 'w'))
    api.upload_folder(folder_path=W + '/out', path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='%s step %d' % (RUN, step))
t0 = time.time(); last_save = time.time(); acc = []; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
scaler = torch.amp.GradScaler(enabled=not torch.cuda.is_bf16_supported()); dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16; s0 = step
while step < STEPS:
    for b in dl:
        x, mask, c, seg, pos, frame = (b[k].to(dev, non_blocking=True) for k in ('x', 'mask', 'c', 'seg', 'pos', 'frame'))
        for g in opt.param_groups: g['lr'] = LR * min(1, (step + 1) / 1000)
        with torch.autocast('cuda', dtype=dt): loss = M.loss_fn(model, x, mask, c, seg, pos, frame)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
        with torch.no_grad():
            d = min(0.9999, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.lerp_(pm, 1 - d)
        step += 1; acc.append(float(loss))
        if step % 50 == 0:
            el = time.time() - t0; log.append((step, float(np.mean(acc)))); acc = []; last = log[-1][1]
            print('step', step, 'loss %.4f' % last, '%.2f steps/s' % ((step - s0) / el), 'gpu mem %.1f GB' % (torch.cuda.max_memory_allocated() / 2 ** 30), flush=True)
        if time.time() - last_save > 1800: save(); last_save = time.time()
        if step % EVERY == 0 or step >= STEPS:
            if test: log.append(('held', step, held_out()))
            sheet('%06d' % step); save(); last_save = time.time()
        if step >= STEPS or (MINUTES and time.time() - t0 > MINUTES * 60): break
    if MINUTES and time.time() - t0 > MINUTES * 60: break
save(); print('done', step, flush=True)
