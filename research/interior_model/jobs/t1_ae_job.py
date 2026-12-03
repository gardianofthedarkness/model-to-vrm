# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "torch"]
# ///
"""T1 of plan v8 14.20: the body autoencoder's design test. Arms: latent size (channels per 16 mm token) x target form
(set: outputs are the tree's leaves, a group or partial-label voxel is scored as its leaf set; node: every target id is
its own class, plain cross-entropy), optional flags after a second colon (T1b): r = leaf-balanced crops (a leaf drawn
uniformly, then one of the tokens holding it), s = Skeleton Recall loss on body_skel_v1 (body_skel.py; set form only).
Scans of the D5 held-out list (data/heldout_body_v1.json) are never trained on. Same scans, crops, steps and seed for every arm; arms run as parallel processes
on one GPU (PAR at a time). Each arm: train, then reconstruct whole validation scans and score them (set accuracy,
leaf accuracy, per-leaf Dice, share of voxels given a group output). The autoencoder bounds every later score, so this
picks the latent size and the target form before T2.
Inputs: <CACHE>/ (body_cache_job.py). Uploads <OUT>/<arm>/ (ae.pt every 2,000 steps and at the end, result.json, log)
and <OUT>/summary.json; an arm whose result.json is already in the repo is skipped (resume).
env: COMMIT, CACHE (body_cache_v1), SKEL (body_skel_v1), SPLIT (an earlier run's split.json in the repo), OUT (t1_ae), ARMS (16:set,32:set,64:set,16:node,32:node,64:node), PAR (3), STEPS
(10000), NTRAIN (100), NVAL (20), BS (4), CROP (8), KLW (1e-4), AE_D (256), AE_DEPTH (8), CODE_DIR / LOCAL (tests).
args: <repo>"""
import os, sys, json, time, subprocess, threading, urllib.request, numpy as np
t0 = time.time()
E = lambda k, d: type(d)(os.environ.get(k, d))
def log(*a): print('T1 %6.0fs' % (time.time() - t0), *a, flush=True)

def load(cdir, names):
    I = json.load(open(os.path.join(cdir, 'index.json'))); NT = len(I['target_leaves']); NL = len(I['leaves'])
    U = np.zeros((NT, NL), bool)
    for t, ls in enumerate(I['target_leaves']): U[t, ls] = True
    lot = np.full(NT, -1, np.int64)
    for k, l in enumerate(I['leaves']): lot[l] = k
    Z = {c: dict(np.load(os.path.join(cdir, c + '.npz'))) for c in names}
    return I, NT, NL, U, lot, Z

def arm_main(arm, cdir, out, tr, va):
    """one arm, in its own process"""
    import torch
    from body_ae import BodyAE, set_loss, node_loss, to_input, crop, scores_any, reconstruct, leaf_tokens, skel_recall_loss
    C, form, flags = (arm.split(':') + [''])[:3]; C = int(C); dev = 'cuda'; AMP = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    I, NT, NL, U, lot, Z = load(cdir, tr + va); NONE, OUTS = I['none'], I['outside']
    nout = NL if form == 'set' else NT
    Uout = U if form == 'node' else np.eye(NL, dtype=bool); lout = lot if form == 'node' else np.arange(NL)
    Ut = torch.tensor(U, device=dev)
    SK = {c: np.load(os.path.join(os.path.dirname(cdir.rstrip('/')), E('SKEL', 'body_skel_v1'), c + '.npz'))['skel'] for c in tr} if 's' in flags else None
    if 'r' in flags:                                                                     # leaf -> (scan, token) pairs
        pairs = [(i, *leaf_tokens(Z[c]['nodes'], lot, NONE, NL)) for i, c in enumerate(tr)]
        L_all = np.concatenate([p[2] for p in pairs]); S_all = np.concatenate([np.full(len(p[2]), p[0]) for p in pairs]); T_all = np.concatenate([p[1] for p in pairs])
        order = np.argsort(L_all, kind='stable'); L_all, S_all, T_all = L_all[order], S_all[order], T_all[order]
        leaves_present, starts, counts = np.unique(L_all, return_index=True, return_counts=True)
    S, BS, CROP, KLW = E('STEPS', 10000), E('BS', 4), E('CROP', 8), E('KLW', 1e-4)
    rng = np.random.default_rng(0); torch.manual_seed(0)
    ae = BodyAE(NT, nout, C=C, d=E('AE_D', 256), depth=E('AE_DEPTH', 8)).to(dev)
    opt = torch.optim.AdamW(ae.parameters(), lr=3e-4, weight_decay=0.01); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=S, pct_start=0.05)
    os.makedirs(out, exist_ok=True); hist = []; hist_s = []; tt = time.time(); torch.cuda.reset_peak_memory_stats()
    save = lambda st: (torch.save(dict(state_dict=ae.state_dict(), NT=NT, nout=nout, C=C, form=form, step=st), os.path.join(out, 'ae.pt.tmp')), os.replace(os.path.join(out, 'ae.pt.tmp'), os.path.join(out, 'ae.pt')))
    for step in range(1, S + 1):
        if 'r' in flags:
            j = rng.integers(len(leaves_present), size=BS); w = starts[j] + (rng.random(BS) * counts[j]).astype(int)
            pick = [(tr[S_all[q]], T_all[q]) for q in w]
        else: pick = [(c, None) for c in rng.choice(tr, BS)]
        cr = [crop(Z[c]['nodes'], Z[c]['idx'], CROP, rng, OUTS, centre=ce, extra=SK[c] if SK else None, extra_fill=NONE) for c, ce in pick]
        x = torch.tensor(np.stack([q[0] if SK else q for q in cr]).astype(np.int64), device=dev); ae.train()
        with torch.autocast('cuda', dtype=AMP): lg = ae(to_input(x, NONE, NT))
        nll = set_loss(lg, x, Ut, NONE) if form == 'set' else node_loss(lg, x, NONE)
        loss = nll + KLW * ae.kl
        if SK: sr = skel_recall_loss(lg, torch.tensor(np.stack([q[1] for q in cr]).astype(np.int64), device=dev), NONE); loss = loss + sr; hist_s.append(sr.item())
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0); opt.step(); sched.step(); hist.append(nll.item())
        if step % 500 == 0 or step == 1: log(arm, 'step %d nll %.4f skel %.4f kl %.1f | %.3f s/step | peak %.1f GB' % (step, np.mean(hist[-500:]), np.mean(hist_s[-500:]) if hist_s else 0.0, float(ae.kl), (time.time() - tt) / step, torch.cuda.max_memory_allocated() / 1e9))
        if step % 2000 == 0: save(step)
    save(S); ae.eval(); R = dict(arm=arm, C=C, form=form, flags=flags, skel_last500=float(np.mean(hist_s[-500:])) if hist_s else None, steps=S, s_per_step=(time.time() - tt) / S, peak_gb=torch.cuda.max_memory_allocated() / 1e9, nll_last500=float(np.mean(hist[-500:])), val={})
    names = I['leaf_names']; dsum = {}
    for c in va:
        _, pred = reconstruct(ae, Z[c]['nodes'], NT, NONE, dev=dev, amp=AMP)
        s = scores_any(pred.astype(np.int64), Z[c]['nodes'].astype(np.int64), Uout, U, lout, lot, NL, NONE)
        R['val'][c] = {k: s[k] for k in ('set_acc', 'leaf_acc', 'group_output_share')}
        for k, v in s['dice'].items(): dsum.setdefault(names[k], []).append(v)
    R['dice'] = {k: float(np.mean(v)) for k, v in sorted(dsum.items())}
    R['dice_mean'] = float(np.mean(list(R['dice'].values()))); R['set_acc_mean'] = float(np.mean([v['set_acc'] for v in R['val'].values()]))
    R['leaf_acc_mean'] = float(np.mean([v['leaf_acc'] for v in R['val'].values() if v['leaf_acc'] is not None]))
    json.dump(R, open(os.path.join(out, 'result.json'), 'w'), indent=1)
    log(arm, 'DONE', json.dumps({k: R[k] for k in ('set_acc_mean', 'leaf_acc_mean', 'dice_mean', 's_per_step', 'peak_gb')}))

if __name__ == '__main__':
    repo = sys.argv[1] if len(sys.argv) > 1 else None; LOCAL = os.environ.get('LOCAL'); C_ = os.environ.get('COMMIT', 'main')
    CACHE, OUT = E('CACHE', 'body_cache_v1'), E('OUT', 't1_ae'); os.makedirs(OUT, exist_ok=True)
    if not os.environ.get('CODE_DIR'):
        os.makedirs('code', exist_ok=True); raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C_
        for f in ('tvae.py', 'body_ae.py', 'data/heldout_body_v1.json'): os.makedirs(os.path.dirname('code/' + f) or 'code', exist_ok=True); urllib.request.urlretrieve(raw + f, 'code/' + f)
        os.environ['CODE_DIR'] = os.path.abspath('code')
    sys.path.insert(0, os.environ['CODE_DIR'])
    if os.environ.get('ARM'):                                                              # child process: one arm
        sp = json.load(open(os.path.join(OUT, 'split.json'))); arm_main(os.environ['ARM'], sp['cdir'], os.path.join(OUT, os.environ['ARM'].replace(':', '_')), sp['train'], sp['val']); sys.exit(0)
    if LOCAL: cdir = LOCAL
    else:
        from huggingface_hub import hf_hub_download
        cdir = os.path.dirname(hf_hub_download(repo, CACHE + '/index.json', repo_type='dataset'))
    I = json.load(open(os.path.join(cdir, 'index.json'))); S = I['scans']
    held = set(json.load(open(os.path.join(os.environ['CODE_DIR'], 'data', 'heldout_body_v1.json')))['all'])
    tr_all = sorted(c for c, v in S.items() if v['split'] == 'train' and c not in held); va_all = sorted(c for c, v in S.items() if v['split'] == 'val')
    ntr, nva = E('NTRAIN', 100), E('NVAL', 20)
    tr = tr_all[:: max(1, len(tr_all) // ntr)][:ntr]; va = va_all[:: max(1, len(va_all) // nva)][:nva]
    if os.environ.get('SPLIT'):                                                          # reuse an earlier run's scans (comparable arms)
        from huggingface_hub import hf_hub_download
        f = os.environ['SPLIT'] if LOCAL else hf_hub_download(repo, os.environ['SPLIT'], repo_type='dataset'); sp0 = json.load(open(f))
        tr = [c for c in sp0['train'] if c not in held]; va = sp0['val']; log('split from', os.environ['SPLIT'], 'train', len(tr), 'val', len(va))
    arms = E('ARMS', '16:set,32:set,64:set,16:node,32:node,64:node').split(','); SKD = E('SKEL', 'body_skel_v1')
    if not LOCAL:
        from huggingface_hub import snapshot_download
        sk = ['%s/%s.npz' % (SKD, c) for c in tr] if any('s' in (a.split(':') + ['', ''])[2] for a in arms) else []
        cdir = os.path.join(snapshot_download(repo, repo_type='dataset', allow_patterns=['%s/%s.npz' % (CACHE, c) for c in tr + va] + [CACHE + '/index.json'] + sk, max_workers=16), CACHE)
    json.dump(dict(cdir=cdir, train=tr, val=va), open(os.path.join(OUT, 'split.json'), 'w'))
    log('train', len(tr), 'val', len(va), 'scans; tokens train', sum(S[c].get('tokens', 0) for c in tr))
    PAR = E('PAR', 3)
    done = set()
    if repo and not LOCAL:
        from huggingface_hub import HfApi
        fl = HfApi().list_repo_files(repo, repo_type='dataset'); done = {a for a in arms if '%s/%s/result.json' % (OUT, a.replace(':', '_')) in fl}
        if done: log('already done (skipped):', sorted(done))
    stop = threading.Event()
    def uploader():
        while not stop.wait(1200):
            if LOCAL or not repo: continue
            try:
                from huggingface_hub import HfApi
                HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='T1 checkpoint', ignore_patterns=['*.tmp'])
            except Exception as ex: log('upload failed', type(ex).__name__)
    threading.Thread(target=uploader, daemon=True).start()
    todo = [a for a in arms if a not in done]
    for g in range(0, len(todo), PAR):
        grp = todo[g:g + PAR]; log('starting', grp)
        ps = [subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__)] + sys.argv[1:], env=dict(os.environ, ARM=a)) for a in grp]
        codes = [p.wait() for p in ps]; log('finished', dict(zip(grp, codes)))
        if repo and not LOCAL:
            from huggingface_hub import HfApi
            for k in range(5):
                try: HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='T1 arms %s' % ','.join(grp), ignore_patterns=['*.tmp']); break
                except Exception as ex: log('upload retry', k, type(ex).__name__); time.sleep(60)
    stop.set(); summ = {}
    for a in arms:
        f = os.path.join(OUT, a.replace(':', '_'), 'result.json')
        if os.path.exists(f): r = json.load(open(f)); summ[a] = {k: r[k] for k in ('set_acc_mean', 'leaf_acc_mean', 'dice_mean', 'nll_last500', 's_per_step', 'peak_gb')}
    json.dump(summ, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    if repo and not LOCAL:
        from huggingface_hub import HfApi
        HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='T1 summary', ignore_patterns=['*.tmp'])
    log('SUMMARY', json.dumps(summ))
