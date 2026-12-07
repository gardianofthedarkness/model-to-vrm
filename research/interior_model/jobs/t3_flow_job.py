# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "torch"]
# ///
"""G2/G3 of docs/plan-generator-scaling.md: generator scaling and design arms on the full body autoencoder's codes
(codes_t2/ from t3_encode_job.py: 64 values per 16 mm token = the 2x2x2 8 mm codes).

Arm "<size>[:flags]": size 30m (d 512 x 10), 100m (d 768 x 14), 300m (d 1024 x 24); flags
  f = label filter (E6): tokens holding an E3-flagged muscle label carry no loss
  w = loss-weighted scan sampling (E5): a scan is drawn with probability proportional to its last training loss
  p = without the lower-body-only scans (partial-data gate: other regions must not drop when they are added)
  h<N> = staging (C2b of plan-body-compartments): N% of the windows centred on a random head token of a scan holding a
        head, the rest drawn as usual (replay); with INIT_FROM it fine-tunes an earlier stage
Every arm: same training scans (all training scans minus D5 held-out), windows of W tokens, B windows per step, steps,
seed. Every EVAL steps: held-out velocity loss on fixed validation windows (fixed noise and t), and sampled windows
from noise on validation scans, decoded by the autoencoder and scored per structure against the truth, with the
autoencoder's own decoding of the same window as the ceiling. Windows are centred per body region (thorax, lumbar,
pelvis, femur, when the scan has them), so the partial-data arm can be judged per region. At the end the sampling
runs on all validation scans; the sampled codes are saved.
Uploads <OUT>/<arm>/ (flow.pt with optimiser every 2,000 steps, resume as T2; result.json; samples.npz) and
<OUT>/summary.json. Arms run as parallel processes on one GPU (PAR at a time).
env: COMMIT, CACHE (body_cache_v1), CODES (codes_t2), AE (t2_ae/8_set_rk8/ae.pt), OUT (t3_flow), ARMS
(30m,30m:f,30m:w,30m:p,100m,300m), REGIONS (thorax,lumbar,pelvis,femur; add head to score head windows), PAR (6), STEPS (10000), B (4), W (4000), LR (2e-4), EVAL (2000), NVW (32 held-out
windows), NSV (8 scans sampled during training), SAMPLE_STEPS (32), CKPT (0: 1 recomputes layers in backward), NFINAL (all val scans in the final evaluation), GPUS (allowed card names, comma; other cards exit at once), INIT_FROM (e.g. t3_flow/%s/flow.pt: an arm with no checkpoint in OUT starts from that run's, and a finished one is extended to STEPS), LOCAL, CODE_DIR. args: <repo>"""
import os, sys, json, time, subprocess, threading, urllib.request, numpy as np
t0 = time.time()
E = lambda k, d: type(d)(os.environ.get(k, d))
def log(*a): print('T3 %6.0fs' % (time.time() - t0), *a, flush=True)
SIZES = {'30m': (512, 10), '100m': (768, 14), '300m': (1024, 24), 'tiny': (64, 2)}
REGIONS = os.environ.get('REGIONS', 'thorax,lumbar,pelvis,femur').split(',')

def region_centres(sc, segs):
    """per body region present in the scan: the body token nearest the mean position of that region's tokens"""
    out = {}
    for r in REGIONS:
        ids = [k for k, n in enumerate(segs) if n.startswith(r)]; m = np.isin(sc.seg, ids)
        if m.sum() >= 50: out[r] = int(np.argmin(np.linalg.norm(sc.cen - sc.cen[m].mean(0), axis=1)))
    return out

def arm_main(arm, sp, out):
    import torch
    from body_flow import BodyFlow, Scan, window, batch
    from body_ae import BodyAE, decode_grid, scores
    from t3_encode_job import ungroup_into
    size, flags = (arm.split(':') + [''])[:2]; d, layers = SIZES[size]; dev = 'cuda' if torch.cuda.is_available() else 'cpu'; AMP = torch.bfloat16 if dev == 'cpu' or torch.cuda.is_bf16_supported() else torch.float16
    def ram():
        try: import resource; return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6   # peak resident, Linux kB -> GB
        except Exception: return 0.0
    peak = (lambda: torch.cuda.max_memory_allocated() / 1e9) if dev == 'cuda' else (lambda: 0.0)
    cdir, kdir = sp['cdir'], sp['kdir']; st = json.load(open(os.path.join(kdir, 'stats.json')))
    I = json.load(open(os.path.join(cdir, 'index.json'))); NT = len(I['target_leaves']); NL = len(I['leaves']); NONE = I['none']; names = I['leaf_names']; segs = I['segments']
    U = np.zeros((NT, NL), bool)
    for t, ls in enumerate(I['target_leaves']): U[t, ls] = True
    lot = np.full(NT, -1, np.int64)
    for k, l in enumerate(I['leaves']): lot[l] = k
    par = I['parent']; dep = lambda t: 0 if t >= len(par) else (0 if par[t] is None or par[t] < 0 else 1 + dep(par[t]))
    def top(t):                                                                           # ancestor at the tree's first level
        while dep(t) > 1: t = par[t]
        return t
    A1 = np.array([top(n) for n in I['leaves']]); TC1 = np.full(NT + 1, -1, np.int64)       # leaf -> first-level class; target -> class, or -1 if it spans several
    for t in range(NT):
        q = np.unique(A1[U[t]]); TC1[t] = q[0] if len(q) == 1 else -1
    def coarse(pred, tgt):
        m = tgt != NONE; t = TC1[tgt[m]]; p = A1[pred[m]]; k = t >= 0; t, p = t[k], p[k]
        nt = np.bincount(t, minlength=NT); npd = np.bincount(p, minlength=NT); tp = np.bincount(t[t == p], minlength=NT)
        return [round(float(2 * tp[c] / (nt[c] + npd[c])), 4) for c in np.flatnonzero(nt >= 10)]
    mean, std = np.array(st['mean'], np.float32), np.array(st['std'], np.float32)
    tr = [c for c in sp['train'] if not ('p' in flags and c in set(st['lower_body_only']))]; va = sp['val']
    def load_scan(c):
        z = np.load(os.path.join(cdir, c + '.npz')); k = np.load(os.path.join(kdir, c + '.npz'))
        sc = Scan({q: z[q] for q in ('idx', 'feat', 'shell', 'seg', 'segpos', 'skel')}, k['tok'].astype(np.float32), mean, std, I['scans'][c], len(segs)); sc.flag = k['flag']; return sc
    SC = [load_scan(c) for c in tr]; VS = {c: load_scan(c) for c in va}
    import re; HS = int(re.search(r'h(\d+)', flags).group(1)) / 100 if re.search(r'h(\d+)', flags) else 0.0
    HEAD = [(j, np.flatnonzero(sc.seg == segs.index('head'))) for j, sc in enumerate(SC)] if HS else []; HEAD = [(j, h) for j, h in HEAD if len(h) >= 50]
    if HS: log(arm, 'head share', HS, 'scans with a head', len(HEAD))
    log(arm, 'train scans', len(SC), 'val', len(VS), 'tokens', sum(len(s.idx) for s in SC))
    ck = torch.load(sp['aef'], map_location=dev, weights_only=False)
    ae = BodyAE(ck['NT'], ck['nout'], C=ck['C'], P=ck['P'], d=ck['d'], depth=ck['depth'], curve=ck['curve'], nref=ck.get('nref', 1)).to(dev); ae.load_state_dict(ck['state_dict']); ae.eval()
    for p_ in ae.parameters(): p_.requires_grad_(False)
    S, B, W, LR, EV = E('STEPS', 10000), E('B', 4), E('W', 4000), E('LR', 2e-4), E('EVAL', 2000)
    torch.manual_seed(0); rng = np.random.default_rng(0)
    fl = BodyFlow(C=64, nseg=len(segs), d=d, layers=layers).to(dev); npar = sum(p_.numel() for p_ in fl.parameters()); fl.ckpt = bool(E('CKPT', 0))
    opt = torch.optim.AdamW(fl.parameters(), lr=LR, weight_decay=0.01)
    c0 = torch.load(os.path.join(out, 'flow.pt'), map_location=dev, weights_only=False) if os.path.exists(os.path.join(out, 'flow.pt')) else None
    base = 0                                                                              # extension: a finished run's checkpoint (its schedule spent) continues with the same one-cycle schedule over the added steps
    sb = c0.get('sched_base', 0) if c0 is not None else 0
    if c0 is not None and 'opt' in c0 and c0['step'] < S: base = sb if c0['sched']['total_steps'] + sb > c0['step'] else c0['step']
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=S - base, pct_start=0.05)
    os.makedirs(out, exist_ok=True); hist = []; vhist = []; shist = []; s0 = 1; last = np.ones(len(SC))
    if c0 is not None:
        if 'opt' in c0 and c0['step'] < S:
            fl.load_state_dict(c0['state_dict']); opt.load_state_dict(c0['opt']); hist, vhist, shist = c0['hist'], c0['vhist'], c0['shist']
            if base == sb: sched.load_state_dict(c0['sched'])
            else: log(arm, 'extending a finished run from step', base, 'to', S, '(new one-cycle schedule over the added steps)')
            last = np.array(c0.get('last', last)); s0 = c0['step'] + 1; rng = np.random.default_rng(s0); log(arm, 'resumed at step', c0['step'])
        elif c0['step'] >= S:                                                             # finished at STEPS already: evaluation only (e.g. the stage before a fine-tune)
            fl.load_state_dict(c0['state_dict']); hist, vhist, shist = c0['hist'], c0['vhist'], c0['shist']; s0 = S + 1; log(arm, 'checkpoint at step', c0['step'], '- evaluation only')
    save = lambda step: (torch.save(dict(state_dict=fl.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), sched_base=base, step=step, hist=hist[-1000:], vhist=vhist, shist=shist, last=last.tolist(),
                                         arm=arm, d=d, layers=layers, C=64, nseg=len(segs), mean=mean, std=std, codes=sp['codes']), os.path.join(out, 'flow.pt.tmp')), os.replace(os.path.join(out, 'flow.pt.tmp'), os.path.join(out, 'flow.pt')))
    # fixed held-out windows: same scans, centres, noise and t for every arm and every evaluation
    vr = np.random.default_rng(1); VW = []
    for c in vr.choice(va, E('NVW', 32)):
        sc = VS[c]; ii, ss, cc = window(sc, W, vr); VW.append((sc, ii, ss, cc, vr.standard_normal((len(ii), 64)).astype(np.float32), vr.random(len(ii)).astype(np.float32)))
    def val_loss():
        fl.eval(); v = []
        with torch.no_grad():
            for i in range(0, len(VW), B):
                b = batch(VW[i:i + B], dev)
                with torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'): pv = fl(b)
                v.append(((pv.float() - b['v']) ** 2).mean(-1)[b['mask_i']].mean().item())
        fl.train(); return float(np.mean(v))
    def sample(sc, ii, ss, cc, srng, steps):
        z = srng.standard_normal((len(ii), 64)).astype(np.float32)
        with torch.no_grad():
            for k in range(steps):
                b = batch([(sc, ii, ss, cc, z, np.full(len(ii), k / steps, np.float32))], dev); b['zt'] = torch.tensor(z, device=dev)[None]
                with torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'): v = fl(b).float()[0].cpu().numpy()
                z = z + v / steps
        return z * std + mean
    def sample_eval(scans, keep=False):
        """sampled windows per region, decoded in the window's box; Dice per leaf vs truth, autoencoder decoding as ceiling"""
        fl.eval(); res = {}; kept = {}; srng = np.random.default_rng(2)
        for c in scans:
            sc = VS[c]; nodes = np.load(os.path.join(cdir, c + '.npz'))['nodes'];   # stored type; only the window crop is cast below
            grid = np.load(os.path.join(kdir, c + '.npz'))['grid'].astype(np.float32)
            for r, ce in region_centres(sc, segs).items():
                ii, ss, cc = window(sc, W, srng, centre=ce); zs = sample(sc, ii, ss, cc, srng, E('SAMPLE_STEPS', 32))
                idx = sc.idx[ii].astype(np.int64); lo = idx.min(0); hi = idx.max(0) + 1
                g = grid.copy(); ungroup_into(g, sc.idx[ii], zs)
                box = tuple(slice(2 * a, 2 * b) for a, b in zip(lo, hi)); vbox = tuple(slice(8 * a, 8 * b) for a, b in zip(lo, hi))
                pg = decode_grid(ae, torch.tensor(g[(slice(None),) + box]), dev=dev, amp=AMP).astype(np.int64); pr = decode_grid(ae, torch.tensor(grid[(slice(None),) + box]), dev=dev, amp=AMP).astype(np.int64)
                win = np.zeros(nodes[vbox].shape, bool); li = idx - lo
                for a in li: win[a[0] * 8:(a[0] + 1) * 8, a[1] * 8:(a[1] + 1) * 8, a[2] * 8:(a[2] + 1) * 8] = True
                tg = np.where(win, nodes[vbox].astype(np.int64), NONE)
                sg, sr = scores(pg, tg, U, lot, NL, NONE), scores(pr, tg, U, lot, NL, NONE); both = sorted(set(sg['dice']) & set(sr['dice']))
                res['%s|%s' % (c, r)] = dict(tokens=len(ii), coarse=coarse(pg, tg), set_acc=sg['set_acc'], set_acc_ae=sr['set_acc'], dice={names[k]: [round(sg['dice'][k], 4), round(sr['dice'][k], 4)] for k in both})
                if keep: kept['%s|%s' % (c, r)] = np.c_[sc.idx[ii], zs].astype(np.float16)
        fl.train()
        def agg(keys):
            p = [v for k in keys for v in res[k]['dice'].values()]
            return dict(n=len(keys), dice=float(np.mean([a for a, b in p])) if p else None, dice_ae=float(np.mean([b for a, b in p])) if p else None,
                        set_acc=float(np.mean([res[k]['set_acc'] for k in keys])) if keys else None)
        summ = dict(all=agg(list(res)), **{r: agg([k for k in res if k.endswith('|' + r)]) for r in REGIONS})
        if res and any(res[k].get('coarse') for k in res): summ['all']['dice_coarse'] = float(np.mean([v for k in res for v in res[k]['coarse']]))
        return res, summ, kept
    NSV = va[:: max(1, len(va) // E('NSV', 8))][:E('NSV', 8)]
    tt = time.time()
    if dev == 'cuda': torch.cuda.reset_peak_memory_stats()
    for step in range(s0, S + 1):
        if 'w' in flags: pick = rng.choice(len(SC), B, p=last / last.sum())
        else: pick = rng.integers(len(SC), size=B)
        items = []
        for j in pick:
            if HS and rng.random() < HS:
                j, h = HEAD[rng.integers(len(HEAD))]; sc = SC[j]; ii, ss, cc = window(sc, W, rng, centre=int(h[rng.integers(len(h))]))
            else: sc = SC[j]; ii, ss, cc = window(sc, W, rng)
            t = rng.random(len(ii)).astype(np.float32) if rng.random() < 0.5 else np.full(len(ii), rng.random(), np.float32)
            items.append((sc, ii, ss, cc, rng.standard_normal((len(ii), 64)).astype(np.float32), t))
        b = batch(items, dev); m = b['mask_i'].clone()
        if 'f' in flags:
            for q, (sc, ii, *_r) in enumerate(items): m[q, :len(ii)] &= torch.tensor(~sc.flag[ii], device=dev)
        with torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'): v = fl(b)
        per = ((v.float() - b['v']) ** 2).mean(-1); loss = per[m].mean()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(fl.parameters(), 1.0); opt.step(); sched.step(); hist.append(loss.item())
        if 'w' in flags:
            pw = ((per * m).sum(1) / m.sum(1).clamp(min=1)).detach().cpu().numpy()
            for q, j in enumerate(pick): last[j] = max(float(pw[q]), 1e-6)
        if step % 250 == 0 or step == s0:
            log(arm, 'step %d loss %.4f | %.3f s/step | peak %.1f GB | RAM %.1f GB | %.1fM' % (step, np.mean(hist[-250:]), (time.time() - tt) / (step - s0 + 1), peak(), ram(), npar / 1e6))
        if step % EV == 0 or step == S:
            vhist.append((step, val_loss())); _, sm, _ = sample_eval(NSV); shist.append((step, sm))
            log(arm, 'step %d held-out loss %.4f | sampled Dice %.3f, coarse %.3f (autoencoder %.3f) | RAM %.1f GB' % (step, vhist[-1][1], sm['all']['dice'] or 0, sm['all'].get('dice_coarse') or 0, sm['all']['dice_ae'] or 0, ram())); save(step)
    save(S); res, summ, kept = sample_eval(va[:E('NFINAL', len(va))], keep=True)   # NFINAL: fewer final scans (smoke only)
    np.savez_compressed(os.path.join(out, 'samples.npz'), **kept)
    R = dict(arm=arm, params=npar, d=d, layers=layers, flags=flags, train_scans=len(SC), steps=S, B=B, W=W, lr=LR, s_per_step=(time.time() - tt) / max(S - s0 + 1, 1), peak_gb=peak(),
             loss_last500=float(np.mean(hist[-500:])) if hist else None, val_loss_curve=vhist, sample_curve=shist, final=summ, windows=res)
    json.dump(R, open(os.path.join(out, 'result.json'), 'w'), indent=1); log(arm, 'DONE', json.dumps(dict(params=npar, val_loss=vhist[-1][1], final=summ['all'], s_per_step=R['s_per_step'], peak_gb=R['peak_gb'])))

if __name__ == '__main__':
    repo = sys.argv[1] if len(sys.argv) > 1 else None; LOCAL = os.environ.get('LOCAL'); C_ = os.environ.get('COMMIT', 'main')
    if os.environ.get('GPUS') and not os.environ.get('ARM'):                             # only on the cards named (e.g. H100,A100,RTX PRO 6000): a silent fallback exits at once
        import torch; name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
        if not any(g.strip().lower() in name.lower() for g in os.environ['GPUS'].split(',')): log('GPU', name, 'is not one of', os.environ['GPUS'], '- not starting'); sys.exit(3)
    OUT = E('OUT', 't3_flow'); os.makedirs(OUT, exist_ok=True)
    if not os.environ.get('CODE_DIR'):
        os.makedirs('code/data', exist_ok=True); raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C_
        for f in ('tvae.py', 'body_ae.py', 'body_flow.py', 'jobs/t3_encode_job.py', 'data/heldout_body_v1.json'): urllib.request.urlretrieve(raw + f, 'code/' + os.path.basename(f) if f.startswith('jobs/') else 'code/' + f)
        os.environ['CODE_DIR'] = os.path.abspath('code')
    sys.path.insert(0, os.environ['CODE_DIR'])
    if os.environ.get('ARM'):
        sp = json.load(open(os.path.join(OUT, 'split.json'))); arm_main(os.environ['ARM'], sp, os.path.join(OUT, os.environ['ARM'].replace(':', '_'))); sys.exit(0)
    CACHE, CODES = E('CACHE', 'body_cache_v1'), E('CODES', 'codes_t2')
    if LOCAL: cdir, kdir, aef = LOCAL, E('LOCAL_CODES', ''), E('AE', '')
    else:
        from huggingface_hub import snapshot_download, hf_hub_download
        root = snapshot_download(repo, repo_type='dataset', allow_patterns=[CACHE + '/*', CODES + '/*'], max_workers=16)
        cdir, kdir = os.path.join(root, CACHE), os.path.join(root, CODES); aef = hf_hub_download(repo, E('AE', 't2_ae/8_set_rk8/ae.pt'), repo_type='dataset')
    st = json.load(open(os.path.join(kdir, 'stats.json')))
    tr, va = st['train'], st['val']
    if E('NTRAIN', 0): tr = tr[:E('NTRAIN', 0)]
    if E('NVAL', 0): va = va[:E('NVAL', 0)]
    json.dump(dict(cdir=cdir, kdir=kdir, aef=aef, codes=CODES, train=tr, val=va), open(os.path.join(OUT, 'split.json'), 'w'))
    arms = E('ARMS', '30m,30m:f,30m:w,30m:p,100m,300m').split(','); log('train', len(tr), 'val', len(va), 'arms', arms)
    done = set(); fl_ = []
    if repo and not LOCAL:
        from huggingface_hub import HfApi, hf_hub_download
        fl_ = HfApi().list_repo_files(repo, repo_type='dataset'); done = {a for a in arms if '%s/%s/result.json' % (OUT, a.replace(':', '_')) in fl_}
        for a in arms:
            f = '%s/%s/flow.pt' % (OUT, a.replace(':', '_'))
            if a not in done and f in fl_: hf_hub_download(repo, f, repo_type='dataset', local_dir='.'); log('checkpoint found for', a)
            elif a not in done and os.environ.get('INIT_FROM'):
                import shutil; src = os.environ['INIT_FROM'] % a.replace(':', '_'); p = hf_hub_download(repo, src, repo_type='dataset')
                os.makedirs(os.path.dirname(f), exist_ok=True); shutil.copy(p, f); log('starting', a, 'from', src)
        if done: log('already done (skipped):', sorted(done))
    stop = threading.Event()
    def uploader():
        while not stop.wait(1200):
            if LOCAL or not repo: continue
            try:
                from huggingface_hub import HfApi
                HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='T3 checkpoint', ignore_patterns=['*.tmp'])
            except Exception as ex: log('upload failed', type(ex).__name__)
    threading.Thread(target=uploader, daemon=True).start()
    todo = [a for a in arms if a not in done]; PAR = E('PAR', 6)
    for g in range(0, len(todo), PAR):
        grp = todo[g:g + PAR]; log('starting', grp)
        ps = [subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__)] + sys.argv[1:], env=dict(os.environ, ARM=a)) for a in grp]
        log('finished', dict(zip(grp, [p.wait() for p in ps])))
    stop.set(); summ = {}
    for a in arms:
        f = os.path.join(OUT, a.replace(':', '_'), 'result.json')
        if os.path.exists(f): r = json.load(open(f)); summ[a] = dict(params=r['params'], val_loss=r['val_loss_curve'][-1][1] if r['val_loss_curve'] else None, final=r['final'], s_per_step=r['s_per_step'], peak_gb=r['peak_gb'])
    json.dump(summ, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    if repo and not LOCAL:
        from huggingface_hub import HfApi
        for k in range(5):
            try: HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='T3 summary', ignore_patterns=['*.tmp']); break
            except Exception as ex: log('upload retry', k, type(ex).__name__); time.sleep(60)
    log('SUMMARY', json.dumps(summ))
