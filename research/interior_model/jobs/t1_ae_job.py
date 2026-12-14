# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "torch"]
# ///
"""T1 of plan v8 14.20: the body autoencoder's design test. Arms: latent size (channels per 16 mm token) x target form
(set: outputs are the tree's leaves, a group or partial-label voxel is scored as its leaf set; node: every target id is
its own class, plain cross-entropy), optional flags after a second colon (T1b): r = leaf-balanced crops (a leaf drawn
uniformly, then one of the tokens holding it), s = Skeleton Recall loss on body_skel_v1 (body_skel.py; set form only);
topology test (T1c): c = clDice per leaf with a truth skeleton, b = Betti matching 3D (Stucki et al. 2024; the C++ matcher
built here, loss from github.com/ProninEgorDm/TopologyLosses) on the leaf each leaf-balanced crop was drawn for (needs r),
k = curve head (extra output: the medial field, 1 on a structure's centre line, 0 at its wall);
n = decoder-only fine-tune on noised codes (plan v9 A8b): starts from INIT (an autoencoder in the repo), the encoder
frozen; each crop's codes (the encoder's means) get scattered Gaussian error of size u * NOISE_REL * the spread of the
crop's body-cell codes, u drawn evenly from 0 to 1 per crop (NOISE_REL: the largest size, as a share of the code
spread; M1 measured the generator's error at 0.81 of it, the scattered part at 1/8 to 1/4 of that); learning rate LR. SCORE=1: after training,
per-structure scores (t1_eval.py) and the speck / split / hole breakdown (t1_islands.py) on the validation scans, in the job.
Scans of the D5 held-out list (data/heldout_body_v1.json) are never trained on. Same scans, crops, steps and seed for every arm; arms run as parallel processes
on one GPU (PAR at a time). Each arm: train, then reconstruct whole validation scans and score them (set accuracy,
leaf accuracy, per-leaf Dice, share of voxels given a group output). The autoencoder bounds every later score, so this
picks the latent size and the target form before T2.
Inputs: <CACHE>/ (body_cache_job.py). Uploads <OUT>/<arm>/ (ae.pt every 2,000 steps and at the end, result.json, log)
and <OUT>/summary.json; an arm whose result.json is already in the repo is skipped (resume).
env: COMMIT, CACHE (body_cache_v1), SKEL (body_skel_v1), SPLIT (an earlier run's split.json in the repo), OUT (t1_ae), ARMS (16:set,32:set,64:set,16:node,32:node,64:node), PAR (3), STEPS
(10000), NTRAIN (100), NVAL (20), BS (4), CROP (8), KLW (1e-4), AE_D (256), AE_DEPTH (8), INIT, NOISE_REL, LR (3e-4),
CODE_DIR / LOCAL (tests).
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
    import torch, torch.nn.functional as F_
    from body_ae import BodyAE, set_loss, node_loss, to_input, crop, scores_any, reconstruct, leaf_tokens, skel_recall_loss, cldice_loss, medial_target
    C, form, flags = (arm.split(':') + [''])[:3]; C = int(C); dev = 'cuda'; AMP = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    I, NT, NL, U, lot, Z = load(cdir, tr + va); NONE, OUTS = I['none'], I['outside']
    nout = NL if form == 'set' else NT
    Uout = U if form == 'node' else np.eye(NL, dtype=bool); lout = lot if form == 'node' else np.arange(NL)
    Ut = torch.tensor(U, device=dev)
    SK = {c: np.load(os.path.join(os.path.dirname(cdir.rstrip('/')), E('SKEL', 'body_skel_v1'), c + '.npz'))['skel'] for c in tr} if ('s' in flags or 'c' in flags) else None
    if 'r' in flags:                                                                     # leaf -> (scan, token) pairs
        pairs = [(i, *leaf_tokens(Z[c]['nodes'], lot, NONE, NL)) for i, c in enumerate(tr)]
        L_all = np.concatenate([p[2] for p in pairs]); S_all = np.concatenate([np.full(len(p[2]), p[0]) for p in pairs]); T_all = np.concatenate([p[1] for p in pairs])
        order = np.argsort(L_all, kind='stable'); L_all, S_all, T_all = L_all[order], S_all[order], T_all[order]
        leaves_present, starts, counts = np.unique(L_all, return_index=True, return_counts=True)
    lot_t = torch.tensor(lot, device=dev)
    BM = None
    if 'b' in flags:
        from bm3d_loss import BettiMatching3DLoss; BM = BettiMatching3DLoss(filtration='superlevel', sigmoid=False)
    S, BS, CROP, KLW = E('STEPS', 10000), E('BS', 4), E('CROP', 8), E('KLW', 1e-4)
    rng = np.random.default_rng(0); torch.manual_seed(0)
    P = 4 if '8' in flags else 8; NREF = 3 if 'f' in flags else 1                  # flag 8: 8 mm tokens; flag f: deeper 2 mm refiner
    ae = BodyAE(NT, nout, C=C, P=P, d=E('AE_D', 256), depth=E('AE_DEPTH', 8), curve='k' in flags, nref=NREF).to(dev)
    NZ = 'n' in flags; LR = E('LR', 3e-4)
    if NZ:                                                                               # A8b: start from INIT, train the decoder only
        ci = torch.load(os.environ['INIT_LOCAL'], map_location=dev, weights_only=False); ae.load_state_dict(ci['state_dict'])
        for m_ in (ae.emb, ae.patch, ae.enc, ae.en, ae.to_lat):
            for p_ in m_.parameters(): p_.requires_grad_(False)
        NREL = E('NOISE_REL', 0.2); log(arm, 'decoder-only fine-tune from', os.environ.get('INIT'), 'noise up to %.3f of the code spread' % NREL)
    opt = torch.optim.AdamW([p_ for p_ in ae.parameters() if p_.requires_grad], lr=LR, weight_decay=0.01); sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=S, pct_start=0.05)
    os.makedirs(out, exist_ok=True); hist = []; hist_s = []; vhist = []; tt = time.time(); torch.cuda.reset_peak_memory_stats(); s0 = 1
    if os.path.exists(os.path.join(out, 'ae.pt')):                                      # resume after a lost session
        ck = torch.load(os.path.join(out, 'ae.pt'), map_location=dev, weights_only=False)
        if 'opt' in ck and ck['step'] < S:
            ae.load_state_dict(ck['state_dict']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); hist = ck['hist']; vhist = ck.get('vhist', [])
            s0 = ck['step'] + 1; rng = np.random.default_rng(s0); log(arm, 'resumed at step', ck['step'])
    VN = E('VAL_CROPS', 0)                                                               # held-out loss curve on fixed validation crops
    if VN:
        vr = np.random.default_rng(1); vc = [crop(Z[c]['nodes'], Z[c]['idx'], CROP, vr, OUTS) for c in vr.choice(va, VN)]
        vx = torch.tensor(np.stack(vc).astype(np.int64), device=dev)
    def val_nll():
        ae.eval(); v = []
        with torch.no_grad():
            for i in range(0, VN, BS):
                xb = vx[i:i + BS]
                with torch.autocast('cuda', dtype=AMP): lgv = ae(to_input(xb, NONE, NT))
                v.append((set_loss(lgv, xb, Ut, NONE) if form == 'set' else node_loss(lgv, xb, NONE)).item())
        ae.train(); return float(np.mean(v))
    save = lambda st: (torch.save(dict(state_dict=ae.state_dict(), NT=NT, nout=nout, C=C, form=form, step=st, curve='k' in flags, d=E('AE_D', 256), depth=E('AE_DEPTH', 8), P=P, nref=NREF, opt=opt.state_dict(), sched=sched.state_dict(), hist=hist[-500:], vhist=vhist), os.path.join(out, 'ae.pt.tmp')), os.replace(os.path.join(out, 'ae.pt.tmp'), os.path.join(out, 'ae.pt')))
    for step in range(s0, S + 1):
        if 'r' in flags:
            j = rng.integers(len(leaves_present), size=BS); w = starts[j] + (rng.random(BS) * counts[j]).astype(int)
            pick = [(tr[S_all[q]], T_all[q]) for q in w]; drawn = [int(L_all[q]) for q in w]
        else: pick = [(c, None) for c in rng.choice(tr, BS)]; drawn = None
        cr = [crop(Z[c]['nodes'], Z[c]['idx'], CROP, rng, OUTS, centre=ce, extra=SK[c] if SK else None, extra_fill=NONE) for c, ce in pick]
        x = torch.tensor(np.stack([q[0] if SK else q for q in cr]).astype(np.int64), device=dev); ae.train()
        if NZ:                                                                           # codes = the frozen encoder's means, plus scattered error sized per crop
            with torch.no_grad(), torch.autocast('cuda', dtype=AMP): z = ae.encode(to_input(x, NONE, NT)).float()
            q_ = x.shape[1] // z.shape[2]; body = ((x != OUTS) & (x != NONE)).view(x.shape[0], z.shape[2], q_, z.shape[3], q_, z.shape[4], q_).any(6).any(4).any(2)
            sd = torch.stack([z[i][:, body[i]].std() if body[i].sum() > 1 else z[i].std() for i in range(len(z))])
            u = torch.rand(len(z), device=dev) * NREL * sd; z = z + torch.randn_like(z) * u[:, None, None, None, None] * body[:, None].float()
            with torch.autocast('cuda', dtype=AMP): lg = ae.decode(z)
            ae.kl = torch.zeros((), device=dev)
        else:
            with torch.autocast('cuda', dtype=AMP): lg = ae(to_input(x, NONE, NT))
        nll = set_loss(lg, x, Ut, NONE) if form == 'set' else node_loss(lg, x, NONE)
        loss = nll + KLW * ae.kl; extra = 0.0
        lt = torch.where(x == NONE, torch.full_like(x, -1), lot_t[x.clamp(max=NT - 1)])                     # leaf per voxel, -1 for group / unknown
        sk = torch.tensor(np.stack([q[1] for q in cr]).astype(np.int64), device=dev) if SK else None
        if 's' in flags: sr = skel_recall_loss(lg, sk, NONE); loss = loss + sr; extra += sr.item()
        if 'c' in flags: cl = cldice_loss(lg, lt, sk, NONE, drawn=drawn); loss = loss + cl; extra += cl.item()
        if BM is not None:
            pk = torch.stack([torch.softmax(lg[i].float(), 0)[k] for i, k in enumerate(drawn)])[:, None]
            bm = BM(pk, (lt == torch.tensor(drawn, device=dev)[:, None, None, None]).float()[:, None]); loss = loss + bm; extra += bm.item()   # the library's loss as is
        if ae.curve_head is not None:
            mt = torch.tensor(np.stack([medial_target(q) for q in lt.cpu().numpy()]), device=dev); mk = ~torch.isnan(mt)
            if mk.any(): cv = F_.mse_loss(torch.sigmoid(ae.medial.float())[mk], mt[mk]); loss = loss + cv; extra += cv.item()
        if extra: hist_s.append(extra)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0); opt.step(); sched.step(); hist.append(nll.item())
        if step % 500 == 0 or step == 1: log(arm, 'step %d nll %.4f skel %.4f kl %.1f | %.3f s/step | peak %.1f GB' % (step, np.mean(hist[-500:]), np.mean(hist_s[-500:]) if hist_s else 0.0, float(ae.kl), (time.time() - tt) / (step - s0 + 1), torch.cuda.max_memory_allocated() / 1e9))
        if step % 2000 == 0:
            if VN: vhist.append((step, val_nll())); log(arm, 'step %d held-out nll %.4f' % vhist[-1])
            save(step)
    save(S); ae.eval(); R = dict(arm=arm, C=C, form=form, flags=flags, skel_last500=float(np.mean(hist_s[-500:])) if hist_s else None, steps=S, s_per_step=(time.time() - tt) / (S - s0 + 1), val_nll_curve=vhist, peak_gb=torch.cuda.max_memory_allocated() / 1e9, nll_last500=float(np.mean(hist[-500:])), val={})
    names = I['leaf_names']; dsum = {}
    for c in va:
        _, pred = reconstruct(ae, Z[c]['nodes'], NT, NONE, dev=dev, amp=AMP)
        os.makedirs(os.path.join(out, 'pred_val'), exist_ok=True); np.savez_compressed(os.path.join(out, 'pred_val', c + '.npz'), pred=pred)   # for scoring on a CPU machine (t1_eval / t1_islands PRED=1)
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
        for f in ('tvae.py', 'body_ae.py', 't1_eval.py', 't1_islands.py', 'data/heldout_body_v1.json'): os.makedirs(os.path.dirname('code/' + f) or 'code', exist_ok=True); urllib.request.urlretrieve(raw + f, 'code/' + f)
        os.environ['CODE_DIR'] = os.path.abspath('code')
    if not os.environ.get('ARM'):                                                           # parent: extra packages, Betti matcher build
        arms0 = E('ARMS', '').split(',')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'edt', 'connected-components-3d', 'scikit-image', 'scipy'], check=True)
        if any('b' in (a.split(':') + ['', ''])[2] for a in arms0) and not os.path.exists(os.path.join(os.environ['CODE_DIR'], 'bm3d_loss.py')):
            urllib.request.urlretrieve('https://raw.githubusercontent.com/ProninEgorDm/TopologyLosses/fcbd0edbd0f7d87c3856cfcff2715a950696946b/src/topologysegmentation/losses/vendor/bm3d/loss.py', os.path.join(os.environ['CODE_DIR'], 'bm3d_loss.py'))
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pybind11', 'cmake'], check=True); bd = os.path.abspath('bm3d')
            subprocess.run('git clone -q https://github.com/nstucki/Betti-Matching-3D %s && cd %s && git checkout -q db623be7456ae451beb422af3bbcea94e9863a8f && mkdir -p build && cd build && cmake -Dpybind11_DIR=$(%s -m pybind11 --cmakedir) -DPython_EXECUTABLE=%s .. > /dev/null && make -j8 > /dev/null' % (bd, bd, sys.executable, sys.executable), shell=True, check=True)
            os.environ['PYTHONPATH'] = os.path.join(bd, 'build') + os.pathsep + os.environ.get('PYTHONPATH', ''); log('Betti matcher built')
    sys.path.insert(0, os.environ['CODE_DIR'])
    if os.environ.get('INIT') and not os.environ.get('ARM') and not os.environ.get('INIT_LOCAL'):   # A8b: the autoencoder to fine-tune
        from huggingface_hub import hf_hub_download
        os.environ['INIT_LOCAL'] = os.environ['INIT'] if LOCAL else hf_hub_download(repo, os.environ['INIT'], repo_type='dataset')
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
        tr = [c for c in sp0['train'] if c not in held][:ntr]; va = sp0['val'][:nva]; log('split from', os.environ['SPLIT'], 'train', len(tr), 'val', len(va))
    arms = E('ARMS', '16:set,32:set,64:set,16:node,32:node,64:node').split(','); SKD = E('SKEL', 'body_skel_v1')
    if not LOCAL:
        from huggingface_hub import snapshot_download
        sk = ['%s/%s.npz' % (SKD, c) for c in tr] if any(set('sc') & set((a.split(':') + ['', ''])[2]) for a in arms) else []   # skeletons: skeleton loss and clDice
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
    if repo and not LOCAL:                                                               # checkpoints of unfinished arms, for resume
        from huggingface_hub import hf_hub_download
        for a in todo:
            f = '%s/%s/ae.pt' % (OUT, a.replace(':', '_'))
            if f in fl: hf_hub_download(repo, f, repo_type='dataset', local_dir='.'); log('checkpoint found for', a)
    for g in range(0, len(todo), PAR):
        grp = todo[g:g + PAR]; log('starting', grp)
        ps = [subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__)] + sys.argv[1:], env=dict(os.environ, ARM=a)) for a in grp]
        codes = [p.wait() for p in ps]; log('finished', dict(zip(grp, codes)))
        if repo and not LOCAL:
            from huggingface_hub import HfApi
            for k in range(5):
                try: HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='T1 arms %s' % ','.join(grp), ignore_patterns=['*.tmp']); break
                except Exception as ex: log('upload retry', k, type(ex).__name__); time.sleep(60)
    stop.set(); summ = {}; failed = [a for a in arms if a not in done and not os.path.exists(os.path.join(OUT, a.replace(':', '_'), 'result.json'))]
    for a in arms:
        f = os.path.join(OUT, a.replace(':', '_'), 'result.json')
        if os.path.exists(f): r = json.load(open(f)); summ[a] = {k: r[k] for k in ('set_acc_mean', 'leaf_acc_mean', 'dice_mean', 'nll_last500', 's_per_step', 'peak_gb')}
    json.dump(summ, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    if repo and not LOCAL:
        from huggingface_hub import HfApi
        HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='T1 summary', ignore_patterns=['*.tmp'])
    log('SUMMARY', json.dumps(summ))
    if failed: log('arms without a result (the step fails):', failed); sys.exit(1)
    if E('SCORE', 0):                                                                     # per-structure scores and pieces breakdown, here (the GPU machine), not locally
        names = [a.replace(':', '_') for a in todo if os.path.exists(os.path.join(OUT, a.replace(':', '_'), 'ae.pt'))]; senv = dict(os.environ, CACHE_DIR=cdir, AE_ROOT=os.path.abspath(OUT), SPLITS='val', OUTNAME='eval_val.json', WORKERS=str(os.cpu_count()))
        senv.pop('ARM', None); C_D = os.environ['CODE_DIR']
        subprocess.run([sys.executable, '-u', os.path.join(C_D, 't1_eval.py'), os.path.abspath(OUT)] + names, env=senv)
        for a in names: subprocess.run([sys.executable, '-u', os.path.join(C_D, 't1_islands.py'), os.path.abspath(OUT), a, str(len(va))], env=senv)
        log('scored', names)
        if repo and not LOCAL:
            from huggingface_hub import HfApi
            HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='T1 scores', ignore_patterns=['*.tmp'])
