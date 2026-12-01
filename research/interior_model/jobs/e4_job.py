# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "torch", "monai==1.5.1"]
# ///
"""PARKED (2026-12-01): E4-E6 were dropped, running the teachers is far cheaper at our scale (plan v8 14.19).
E4-E6 (plan v8 14.19): a fast student labeller trained on the muscle teachers' labels (cache from e4_cache_job.py).
One network (MONAI SegResNet), two output heads on the same features: the trunk teacher's 22 muscles + background, and
MuscleMap's muscles + background. A head learns only from scans its teacher labelled and only inside what the teacher
saw (MuscleMap: its slice range). Scored against the teacher on held-out scans the student never saw, per muscle (Dice),
plus seconds per scan.

Runs (RUNS, comma list; several run side by side on one GPU, MAXPAR at a time), name = n<scans>[_hard][_raw][_s<seed>]:
  n<scans>  the first n scans of each teacher's training pool (E4: 25, 50, 100, 200)
  _hard     scans drawn in proportion to their last loss instead of uniformly (E5; SuperMimic's return-based resets)
  _raw      MuscleMap labels without the E3 filter (E6); by default a muscle E3 flagged in a scan is unknown there
  _s<k>     another seed (spread between repeats, so differences can be trusted)
Unknown classes are handled with the marginal loss (Shi et al. 2021): their probability is merged into background, and
their own voxels are left out. Held-out scoring always skips muscles E3 flagged (the teacher is not trusted there).
env: CACHE (default e4_cache), RUNS, STEPS (default 30000), EVAL_EVERY (default 5000), MAXPAR (default 4), OUT (default e4).
args: <repo>"""
import os, sys, json, time, subprocess, threading, queue, numpy as np
t0 = time.time()
RUN = os.environ.get('RUN_ONE', '')
def log(*a): print('E4%s %5.0fs' % (' ' + RUN if RUN else '', time.time() - t0), *a, flush=True)
P = int(os.environ.get('PATCH', '128'))   # patch edge in voxels (19 cm at 1.5 mm): holds a thigh's cross-section; smaller only for local plumbing tests
BATCH = 2
FG_SHARE = 1 / 3        # share of crops centred on a labelled voxel (nnU-Net's foreground oversampling)
LR = 2e-4               # AdamW with cosine decay, as mri_tissue_job
W = 'work'
MIN_VOX = 50            # a muscle is scored on a held-out scan when the teacher has at least this many voxels (as E3)

def spec(name):
    d = dict(n=int(name.split('_')[0][1:]), hard='_hard' in name, raw='_raw' in name, seed=0)
    for p in name.split('_'):
        if p.startswith('s') and p[1:].isdigit(): d['seed'] = int(p[1:])
    return d

def unpack(c):
    """cache npz -> plain npy files, so crops are read straight from disk"""
    d = np.load('%s/cache/%s.npz' % (W, c))
    for k in d.files: np.save('%s/npy/%s_%s.npy' % (W, c, k), d[k])
    return c

def arr(c, k): return np.load('%s/npy/%s_%s.npy' % (W, c, k), mmap_mode='r')

def worker(repo, I):
    import torch
    from monai.networks.nets import SegResNet
    S = spec(RUN); rng = np.random.default_rng(S['seed']); torch.manual_seed(S['seed'])
    NT, NM = len(I['trunk_names']) + 1, len(I['mm_names']) + 1; nrm = I['norm']
    STEPS = int(os.environ.get('STEPS', '30000')); EV = int(os.environ.get('EVAL_EVERY', '5000'))
    trunk_tr = I['pools']['trunk'][:S['n']]; mm_tr = I['pools']['mm'][:S['n']]
    scans = sorted(set(trunk_tr) | set(mm_tr)); heads = {c: [h for h, s in (('trunk', trunk_tr), ('mm', mm_tr)) if c in s] for c in scans}
    flags = {} if S['raw'] else {c: I['mm_flags'].get(c, []) for c in scans}
    log('scans', len(scans), '(trunk', len(trunk_tr), ', MuscleMap', len(mm_tr), ')', 'hard' if S['hard'] else 'uniform', 'raw' if S['raw'] else 'filtered')
    fg = {}
    for c in scans:
        for h in heads[c]:
            a = arr(c, h)[::4, ::4, ::4]; fg[(c, h)] = np.argwhere(a > 0) * 4
    dev = 'cuda'
    net = SegResNet(spatial_dims=3, in_channels=1, out_channels=NT + NM, init_filters=32).to(dev)
    opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-5); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS); scaler = torch.amp.GradScaler()
    last = {c: None for c in scans}

    def norm(x): return (np.clip(x.astype(np.float32), *nrm['clip']) - nrm['mean']) / nrm['std']

    def crop(c, rng):   # each feeder thread has its own generator (numpy generators are not thread-safe)
        sh = I['scans'][c]['shape']; h = heads[c][rng.integers(len(heads[c]))]
        if rng.random() < FG_SHARE and len(fg[(c, h)]): q = fg[(c, h)][rng.integers(len(fg[(c, h)]))]
        else:
            z = I['scans'][c].get('mm_z', [0, sh[2]]) if h == 'mm' else [0, sh[2]]
            q = [rng.integers(sh[0]), rng.integers(sh[1]), rng.integers(z[0], max(z[0] + 1, z[1]))]
        o = [int(np.clip(a - P // 2, 0, max(0, d - P))) for a, d in zip(q, sh)]; sl = tuple(slice(a, a + P) for a in o)
        x = np.zeros((P, P, P), np.float32); v = norm(arr(c, 'ct')[sl]); x[:v.shape[0], :v.shape[1], :v.shape[2]] = v
        y = {}
        for hh in heads[c]:
            t = np.full((P, P, P), 255, np.uint8); a = np.array(arr(c, hh)[sl])
            if hh == 'mm':
                z0, z1 = I['scans'][c]['mm_z']; zz = np.arange(o[2], o[2] + a.shape[2]); a[:, :, (zz < z0) | (zz >= z1)] = 255
                for k in flags.get(c, []): a[a == k] = 255
            t[:a.shape[0], :a.shape[1], :a.shape[2]] = a; y[hh] = t
        return x, y

    def pick():
        if S['hard'] and all(v is not None for v in last.values()):
            w = np.array([last[c] for c in scans]); return scans[rng.choice(len(scans), p=w / w.sum())]
        if S['hard']:   # until every scan has a loss, the unseen ones first
            un = [c for c in scans if last[c] is None]; return un[rng.integers(len(un))]
        return scans[rng.integers(len(scans))]

    Q = queue.Queue(8); lock = threading.Lock()
    def feeder(k):
        r = np.random.default_rng([S['seed'], k])
        while True:
            with lock: c = pick()
            Q.put((c,) + crop(c, r))
    for k in range(3): threading.Thread(target=feeder, args=(k + 1,), daemon=True).start()

    def head_loss(lg, t, unk):
        """CE + soft Dice; classes in unk are merged into background (marginal loss); 255 = not known"""
        lp = torch.log_softmax(lg.float(), 0); valid = t != 255; tt = t.clamp(max=lg.shape[0] - 1).long()
        if unk:
            u = torch.tensor([0] + list(unk), device=lg.device); bg = torch.logsumexp(lp[u], 0)
            keep = [k for k in range(lg.shape[0]) if k not in unk]; lp = torch.cat([bg[None], lp[keep[1:]]], 0)
            remap = torch.zeros(lg.shape[0], dtype=torch.long, device=lg.device); remap[keep] = torch.arange(len(keep), device=lg.device); tt = remap[tt]
        if not valid.any(): return lg.sum() * 0
        ce = -lp.gather(0, tt[None])[0][valid].mean()
        p = lp.exp()[:, valid]; oh = torch.nn.functional.one_hot(tt[valid], lp.shape[0]).T.float()
        present = oh.sum(1) > 0
        dice = 1 - ((2 * (p * oh).sum(1) + 1) / (p.sum(1) + oh.sum(1) + 1))[present].mean()
        return ce + dice

    hist = []; out = '%s/%s' % (os.environ.get('OUT', 'e4'), RUN); os.makedirs(out, exist_ok=True)
    from huggingface_hub import HfApi
    api = HfApi()
    ts = time.time()
    for it in range(1, STEPS + 1):
        net.train(); items = [Q.get() for _ in range(BATCH)]
        x = torch.tensor(np.stack([i[1] for i in items])[:, None], device=dev)
        with torch.autocast('cuda', dtype=torch.float16): lg = net(x)
        loss = 0; per = []
        for b, (c, _, y) in enumerate(items):
            lb = 0
            for h, t in y.items():
                tt = torch.tensor(t, device=dev)
                if h == 'trunk': lb = lb + head_loss(lg[b, :NT], tt, [])
                else: lb = lb + head_loss(lg[b, NT:], tt, flags.get(c, []))
            loss = loss + lb / BATCH; per.append((c, float(lb)))
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        with lock:
            for c, v in per: last[c] = max(v, 1e-6)
        if it % 500 == 0: log('step', it, 'loss %.3f' % float(loss), '%.3f s/step' % ((time.time() - ts) / it), 'GPU %.1f GB' % (torch.cuda.max_memory_allocated() / 1e9))
        if it % EV == 0 or it == STEPS:
            full = it == STEPS; r = evaluate(net, I, NT, NM, full); r.update(step=it, s_per_step=(time.time() - ts) / it, gpu_gb=torch.cuda.max_memory_allocated() / 1e9)
            hist.append(r); log('eval', it, json.dumps({k: v for k, v in r.items() if k in ('trunk_median', 'mm_median', 'sec_per_scan', 'scans')}))
            torch.save(net.state_dict(), '%s/student.pt' % out)
            json.dump(dict(run=RUN, spec=S, steps=STEPS, scans=dict(trunk=trunk_tr, mm=mm_tr), history=hist), open('%s/result.json' % out, 'w'), indent=1)
            for a in range(5):
                try: api.upload_folder(folder_path=out, path_in_repo=out, repo_id=repo, repo_type='dataset', commit_message='E4 %s step %d' % (RUN, it)); break
                except Exception as e: log('upload retry', a, type(e).__name__); time.sleep(30)
    log('SUMMARY', json.dumps({k: hist[-1][k] for k in ('trunk_median', 'mm_median', 'sec_per_scan')}))

def evaluate(net, I, NT, NM, full):
    import torch
    from monai.inferers import sliding_window_inference
    nrm = I['norm']; net.eval(); res = dict(trunk={}, mm={}); secs = []
    ht, hm = I['held']['trunk'], I['held']['mm']
    if not full: ht, hm = ht[:6], hm[:6]
    for c in sorted(set(ht) | set(hm)):
        x = (np.clip(np.load('%s/npy/%s_ct.npy' % (W, c)).astype(np.float32), *nrm['clip']) - nrm['mean']) / nrm['std']
        torch.cuda.synchronize(); s0 = time.time()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            lg = sliding_window_inference(torch.tensor(x[None, None], device='cuda'), (P, P, P), 4, net, overlap=0.5, device=os.environ.get('EVAL_DEVICE', 'cuda'))
            pt = lg[0, :NT].argmax(0).cpu().numpy().astype(np.uint8); pm = lg[0, NT:].argmax(0).cpu().numpy().astype(np.uint8)
        torch.cuda.synchronize(); secs.append(time.time() - s0); del lg
        for h, pred, names, lst in (('trunk', pt, I['trunk_names'], ht), ('mm', pm, I['mm_names'], hm)):
            if c not in lst: continue
            t = np.load('%s/npy/%s_%s.npy' % (W, c, h)); pr = pred
            if h == 'mm':
                z0, z1 = I['scans'][c]['mm_z']; t, pr = t[:, :, z0:z1], pr[:, :, z0:z1]
            skip = set(I['mm_flags'].get(c, [])) if h == 'mm' else set()
            d = {}
            for k in range(1, len(names) + 1):
                if k in skip: continue
                b = t == k; nb = int(b.sum())
                if nb < MIN_VOX: continue
                a = pr == k; d[names[k - 1]] = round(float(2 * (a & b).sum() / (a.sum() + nb)), 4)
            res[h][c] = d
    out = dict(sec_per_scan=round(float(np.median(secs)), 2), scans=len(secs), per_scan=res)
    for h in ('trunk', 'mm'):
        sc = [float(np.median(list(d.values()))) for d in res[h].values() if d]
        out[h + '_median'] = round(float(np.median(sc)), 4) if sc else None
        per = {}
        for d in res[h].values():
            for k, v in d.items(): per.setdefault(k, []).append(v)
        out[h + '_per_muscle'] = {k: round(float(np.median(v)), 4) for k, v in sorted(per.items())}
    return out

if __name__ == '__main__':
    repo = sys.argv[1]; CACHE = os.environ.get('CACHE', 'e4_cache')
    if RUN:
        I = json.load(open('%s/index.json' % W)); worker(repo, I); sys.exit(0)
    from huggingface_hub import snapshot_download
    from concurrent.futures import ProcessPoolExecutor
    import torch
    log('GPU', torch.cuda.get_device_name(0), '%.0f GB' % (torch.cuda.get_device_properties(0).total_memory / 1e9))
    os.makedirs(W + '/npy', exist_ok=True)
    snap = snapshot_download(repo, repo_type='dataset', allow_patterns=[CACHE + '/*'], local_dir=W + '/dl')
    src = os.path.join(W, 'dl', CACHE)
    if os.path.islink(W + '/cache'): os.remove(W + '/cache')
    os.symlink(os.path.abspath(src), W + '/cache')
    I = json.load(open(src + '/index.json')); json.dump(I, open(W + '/index.json', 'w'))
    RUNS = os.environ.get('RUNS', 'n25').split(',')
    need = set(I['held']['trunk']) | set(I['held']['mm'])
    for r in RUNS: n = spec(r)['n']; need |= set(I['pools']['trunk'][:n]) | set(I['pools']['mm'][:n])
    need = sorted(c for c in need if c in I['scans'])
    with ProcessPoolExecutor(min(8, os.cpu_count() or 2)) as ex: list(ex.map(unpack, need))
    log('unpacked', len(need), 'scans; runs', RUNS)
    MAXPAR = int(os.environ.get('MAXPAR', '4')); live = []
    for r in RUNS:
        while len([p for p in live if p.poll() is None]) >= MAXPAR: time.sleep(20)
        live.append(subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__), repo], env=dict(os.environ, RUN_ONE=r)))
        time.sleep(60)   # stagger starts so the feeders do not all read at once
    for p in live: p.wait()
    log('SUMMARY all runs done', [p.returncode for p in live])
