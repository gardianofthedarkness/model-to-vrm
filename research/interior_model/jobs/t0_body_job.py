# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "scipy", "torch"]
# ///
"""T0 of plan v8 14.20: the whole body chain on a few scans, one GPU (Colab L4 or a local card): body autoencoder ->
codes -> body generator -> sampled windows -> decoded and scored. Checks plumbing, memory and speed (for sizing T1-T2),
and gives first numbers (per-leaf Dice of the autoencoder; of sampled windows against the truth, with the
autoencoder's own reconstruction of the same window as the ceiling). Not a quality run.
Inputs: <CACHE>/ from body_cache_job.py. Everything (checkpoints, codes, scores, sampled windows, log) goes to <OUT>/ in
the private repo; checkpoints also during training (background upload).
env: COMMIT, CACHE (body_cache_t0), OUT (t0_body), AE_STEPS (1500), FLOW_STEPS (1500), BS (4 autoencoder crops), CROP
(8 tokens a side), BSF (2 windows), W (4000 tokens), D/LAYERS (generator width/depth: 512/12), AE_D/AE_DEPTH (256/8),
KLW (1e-4), SAMPLE_STEPS (32), LOCAL (a local cache folder instead of the repo; no upload). args: <repo>"""
import os, sys, json, time, urllib.request, numpy as np
t0 = time.time()
def log(*a): print('T0 %6.0fs' % (time.time() - t0), *a, flush=True)
E = lambda k, d: type(d)(os.environ.get(k, d))
if __name__ == '__main__':
    repo = sys.argv[1] if len(sys.argv) > 1 else None; LOCAL = os.environ.get('LOCAL'); C_ = os.environ.get('COMMIT', 'main')
    CACHE, OUT = E('CACHE', 'body_cache_t0'), E('OUT', 't0_body'); os.makedirs(OUT, exist_ok=True)
    if not os.environ.get('CODE_DIR'):
        os.makedirs('code', exist_ok=True); raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C_
        for f in ('tvae.py', 'body_ae.py', 'body_flow.py'): urllib.request.urlretrieve(raw + f, 'code/' + f)
    sys.path.insert(0, os.environ.get('CODE_DIR', 'code'))
    import torch
    from body_ae import BodyAE, set_loss, to_input, crop, scores, reconstruct, decode_grid
    from body_flow import BodyFlow, Scan, window, batch, train_items, sample
    dev = 'cuda'; AMP = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if LOCAL: cdir = LOCAL
    else:
        from huggingface_hub import snapshot_download
        cdir = os.path.join(snapshot_download(repo, repo_type='dataset', allow_patterns=[CACHE + '/*'], max_workers=16), CACHE)
    I = json.load(open(os.path.join(cdir, 'index.json'))); NONE, OUTS = I['none'], I['outside']
    NT = len(I['target_leaves']); NL = len(I['leaves']); U = np.zeros((NT, NL), bool)
    for t, ls in enumerate(I['target_leaves']): U[t, ls] = True
    leaf_of_target = np.full(NT, -1, np.int64)
    for k, l in enumerate(I['leaves']): leaf_of_target[l] = k
    Ut = torch.tensor(U, device=dev)
    cases = sorted(c for c in I['scans'] if os.path.exists(os.path.join(cdir, c + '.npz')))
    tr = [c for c in cases if I['scans'][c]['split'] == 'train']; va = [c for c in cases if I['scans'][c]['split'] != 'train'] or tr[-1:]
    Z = {c: dict(np.load(os.path.join(cdir, c + '.npz'))) for c in cases}
    log('scans: train', len(tr), 'val', len(va), '| targets', NT, 'leaves', NL, '| gpu', torch.cuda.get_device_name(0), 'amp', AMP)
    R = dict(test='T0 body', commit=C_, train=tr, val=va, gpu=torch.cuda.get_device_name(0), env={k: os.environ.get(k) for k in ('AE_STEPS', 'FLOW_STEPS', 'BS', 'CROP', 'BSF', 'W', 'D', 'LAYERS', 'AE_D', 'AE_DEPTH', 'KLW')})
    up = [None]
    def upload(note):
        if LOCAL or not repo: return
        import threading
        if up[0] is not None and up[0].is_alive(): return
        def go():
            from huggingface_hub import HfApi
            try: HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='T0 body ' + note)
            except Exception as ex: log('upload failed', type(ex).__name__)
        up[0] = threading.Thread(target=go, daemon=True); up[0].start()
    def save(obj, f): torch.save(obj, f + '.tmp'); os.replace(f + '.tmp', f)
    rng = np.random.default_rng(0); torch.manual_seed(0)

    # ---- autoencoder
    S, BS, CROP, KLW = E('AE_STEPS', 1500), E('BS', 4), E('CROP', 8), E('KLW', 1e-4)
    ae = BodyAE(NT, NL, d=E('AE_D', 256), depth=E('AE_DEPTH', 8)).to(dev)
    opt = torch.optim.AdamW(ae.parameters(), lr=3e-4, weight_decay=0.01); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=max(S, 1), pct_start=0.05)
    torch.cuda.reset_peak_memory_stats(); tt = time.time(); hist = []
    for step in range(1, S + 1):
        x = np.stack([crop(Z[c]['nodes'], Z[c]['idx'], CROP, rng, OUTS) for c in rng.choice(tr, BS)]).astype(np.int64)
        tg = torch.tensor(x, device=dev); ae.train()
        with torch.autocast('cuda', dtype=AMP): lg = ae(to_input(tg, NONE, NT))
        nll = set_loss(lg, tg, Ut, NONE); loss = nll + KLW * ae.kl
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0); opt.step(); sched.step(); hist.append(nll.item())
        if step % 100 == 0 or step == 1:
            log('AE step %d nll %.4f kl %.2f | %.2f s/step | peak %.1f GB' % (step, np.mean(hist[-100:]), float(ae.kl), (time.time() - tt) / step, torch.cuda.max_memory_allocated() / 1e9))
        if step % 500 == 0: save(dict(state_dict=ae.state_dict(), NT=NT, NL=NL, step=step), os.path.join(OUT, 'ae.pt')); upload('ae step %d' % step)
    R['ae'] = dict(steps=S, s_per_step=(time.time() - tt) / max(S, 1), peak_gb=torch.cuda.max_memory_allocated() / 1e9, nll_last100=float(np.mean(hist[-100:])))
    save(dict(state_dict=ae.state_dict(), NT=NT, NL=NL, step=S), os.path.join(OUT, 'ae.pt')); ae.eval()
    codes, ev = {}, {}
    for c in cases:
        code, pred = reconstruct(ae, Z[c]['nodes'], NT, NONE, dev=dev, amp=AMP); codes[c] = code.numpy()
        if c in va: ev[c] = scores(pred.astype(np.int64), Z[c]['nodes'].astype(np.int64), U, leaf_of_target, NL, NONE)
    names = I['leaf_names']; dsum = {}
    for c, s in ev.items():
        for k, v in s['dice'].items(): dsum.setdefault(names[k], []).append(v)
    R['ae_val'] = dict(set_acc={c: s['set_acc'] for c, s in ev.items()}, leaf_acc={c: s['leaf_acc'] for c, s in ev.items()},
                       dice_mean=float(np.mean([np.mean(v) for v in dsum.values()])) if dsum else None, dice={k: float(np.mean(v)) for k, v in sorted(dsum.items())})
    log('AE val: set acc', json.dumps(R['ae_val']['set_acc']), '| mean leaf Dice %.3f' % (R['ae_val']['dice_mean'] or 0))
    worst = sorted(R['ae_val']['dice'].items(), key=lambda x: x[1])[:12]; log('AE val lowest Dice', json.dumps([(k, round(v, 3)) for k, v in worst]))
    np.savez_compressed(os.path.join(OUT, 'codes.npz'), **codes); upload('ae done')

    # ---- generator
    allc = np.concatenate([codes[c][(slice(None),) + tuple(Z[c]['idx'].astype(np.int64).T)].T for c in tr]); mean, std = allc.mean(0), allc.std(0) + 1e-6
    SC = {c: Scan(Z[c], codes[c], mean, std, I['scans'][c], len(I['segments'])) for c in cases}
    FS, BSF, W = E('FLOW_STEPS', 1500), E('BSF', 2), E('W', 4000)
    fl = BodyFlow(C=ae.C, nseg=len(I['segments']), d=E('D', 512), layers=E('LAYERS', 12)).to(dev)
    log('generator parameters %.1f M' % (sum(p.numel() for p in fl.parameters()) / 1e6))
    opt = torch.optim.AdamW(fl.parameters(), lr=2e-4, weight_decay=0.01); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-4, total_steps=max(FS, 1), pct_start=0.05)
    torch.cuda.reset_peak_memory_stats(); tt = time.time(); hist = []
    for step in range(1, FS + 1):
        b = batch(train_items([SC[c] for c in tr], W, BSF, rng), dev); fl.train()
        with torch.autocast('cuda', dtype=AMP): v = fl(b)
        m = b['mask_i']; loss = ((v.float() - b['v']) ** 2).mean(-1)[m].mean()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(fl.parameters(), 1.0); opt.step(); sched.step(); hist.append(float(loss))
        if step % 100 == 0 or step == 1:
            log('FLOW step %d loss %.4f | %.2f s/step | peak %.1f GB' % (step, np.mean(hist[-100:]), (time.time() - tt) / step, torch.cuda.max_memory_allocated() / 1e9))
        if step % 500 == 0: save(dict(state_dict=fl.state_dict(), mean=mean, std=std, step=step), os.path.join(OUT, 'flow.pt')); upload('flow step %d' % step)
    R['flow'] = dict(steps=FS, s_per_step=(time.time() - tt) / max(FS, 1), peak_gb=torch.cuda.max_memory_allocated() / 1e9, loss_last100=float(np.mean(hist[-100:])))
    save(dict(state_dict=fl.state_dict(), mean=mean, std=std, step=FS), os.path.join(OUT, 'flow.pt')); fl.eval()

    # ---- sampled windows, scored on the window's tokens only (cells outside the window keep the autoencoder's codes)
    SS = E('SAMPLE_STEPS', 32); R['samples'] = {}; samples = {}
    for c in va:
        sc = SC[c]; ii, ss, cen = window(sc, W, rng, centre=int(np.argsort(sc.cen[:, 2])[len(sc.cen) // 2]))
        zs = sample(fl, sc, ii, ss, cen, SS, rng, dev, AMP) * std + mean
        g = torch.tensor(codes[c]).clone(); idx = sc.idx[ii]; g[(slice(None),) + tuple(torch.tensor(idx).T)] = torch.tensor(zs.T, dtype=g.dtype)
        pred = decode_grid(ae, g, dev=dev, amp=AMP); rec = decode_grid(ae, torch.tensor(codes[c]), dev=dev, amp=AMP)
        win = np.zeros(Z[c]['nodes'].shape, bool)
        for a in idx: win[a[0] * 8:(a[0] + 1) * 8, a[1] * 8:(a[1] + 1) * 8, a[2] * 8:(a[2] + 1) * 8] = True
        tg = np.where(win, Z[c]['nodes'], NONE).astype(np.int64)
        sg, sr = scores(pred.astype(np.int64), tg, U, leaf_of_target, NL, NONE), scores(rec.astype(np.int64), tg, U, leaf_of_target, NL, NONE)
        both = sorted(set(sg['dice']) & set(sr['dice']))
        R['samples'][c] = dict(tokens=len(ii), set_acc=sg['set_acc'], set_acc_ae=sr['set_acc'], dice_mean=float(np.mean([sg['dice'][k] for k in both])) if both else None,
                               dice_mean_ae=float(np.mean([sr['dice'][k] for k in both])) if both else None, dice={names[k]: [round(sg['dice'][k], 3), round(sr['dice'][k], 3)] for k in both})
        samples[c] = np.where(win, pred, -1).astype(np.int16)
        log('sample', c, json.dumps({k: v for k, v in R['samples'][c].items() if k != 'dice'}))
    np.savez_compressed(os.path.join(OUT, 'samples.npz'), **samples)
    json.dump(R, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
    if up[0] is not None: up[0].join()
    if not LOCAL and repo:
        from huggingface_hub import HfApi
        for a in range(5):
            try: HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='T0 body final'); break
            except Exception as ex: log('final upload retry', a, type(ex).__name__); time.sleep(60)
    log('SUMMARY', json.dumps(dict(ae=R['ae'], ae_dice=R['ae_val']['dice_mean'], flow=R['flow'], samples={c: (s['set_acc'], s['set_acc_ae'], s['dice_mean'], s['dice_mean_ae']) for c, s in R['samples'].items()})))
