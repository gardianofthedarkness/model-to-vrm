# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "torch"]
# ///
"""G1 of docs/plan-generator-scaling.md: encode every cached body scan with the full body autoencoder (T2, 8 mm tokens,
8 channels) and store the codes the generator learns, plus the code-space check.

Per scan, <OUT>/<scan>.npz:
  grid  (8, 2gx, 2gy, 2gz) float16  the autoencoder's codes on the 8 mm grid (outside tokens too: windows are decoded
                                    from it, the generated tokens put in their place)
  tok   (N, 64) float16              per 16 mm body token of the cache (its idx order): the codes of its 2x2x2 8 mm
                                    sub-tokens, channel-major (c, dx, dy, dz) -- the generator's targets
  flag  (N,) bool                    the 16 mm token holds a voxel of a muscle label the E3 filter flagged (e3_v7)
<OUT>/stats.json: per-channel mean / std of tok over the training scans (D5 held-out excluded), the lower-body-only
scan list (no thorax, head or neck bone segment) for the partial-data arm, flag counts.
Code-space check (gate): validation codes decoded with Gaussian noise added (in units of each 8 mm channel's spread
over the training scans) and scored per structure; a generator never hits codes exactly, so a space where small
errors wipe out thin structures is hard to generate in. <OUT>/code_check.json.
env: COMMIT, CACHE (body_cache_v1), AE (t2_ae/8_set_rk8/ae.pt), E3 (e3_v7/e3.json), OUT (codes_t2), NCHECK (12 val
scans), LEVELS (0,0.05,0.1,0.2,0.4), LOCAL (a local cache folder; no upload), CODE_DIR. args: <repo>"""
import os, sys, json, time, urllib.request, numpy as np
t0 = time.time()
E = lambda k, d: type(d)(os.environ.get(k, d))
def log(*a): print('G1 %6.0fs' % (time.time() - t0), *a, flush=True)

def group(grid, idx):
    """(8, 2gx, 2gy, 2gz) 8 mm codes -> (N, 64) per 16 mm token idx (N, 3)"""
    C = grid.shape[0]; i = idx.astype(np.int64) * 2; o = np.arange(2)
    a = i[:, 0, None, None, None] + o[:, None, None]; b = i[:, 1, None, None, None] + o[None, :, None]; c = i[:, 2, None, None, None] + o[None, None, :]
    return grid[:, a, b, c].transpose(1, 0, 2, 3, 4).reshape(len(idx), C * 8)

def ungroup_into(grid, idx, tok):
    """write (N, 64) token codes back into an (8, ...) 8 mm grid in place"""
    C = grid.shape[0]; i = idx.astype(np.int64) * 2; o = np.arange(2)
    a = i[:, 0, None, None, None] + o[:, None, None]; b = i[:, 1, None, None, None] + o[None, :, None]; c = i[:, 2, None, None, None] + o[None, None, :]
    grid[:, a, b, c] = tok.reshape(len(idx), C, 2, 2, 2).transpose(1, 0, 2, 3, 4)

def flag_tokens(nodes, idx, leaf_ids, U):
    """16 mm tokens holding any voxel whose target allows one of the flagged leaves"""
    if not leaf_ids: return np.zeros(len(idx), bool)
    bad_t = np.flatnonzero(U[:, leaf_ids].any(1)); m = np.isin(nodes, bad_t)
    g = [n // 8 for n in nodes.shape]; blk = m[:g[0] * 8, :g[1] * 8, :g[2] * 8].reshape(g[0], 8, g[1], 8, g[2], 8).any((1, 3, 5))
    i = idx.astype(np.int64); return blk[i[:, 0], i[:, 1], i[:, 2]]

if __name__ == '__main__':
    repo = sys.argv[1] if len(sys.argv) > 1 else None; LOCAL = os.environ.get('LOCAL'); C_ = os.environ.get('COMMIT', 'main')
    CACHE, OUT = E('CACHE', 'body_cache_v1'), E('OUT', 'codes_t2'); os.makedirs(OUT, exist_ok=True)
    if not os.environ.get('CODE_DIR'):
        os.makedirs('code/data', exist_ok=True); raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C_
        for f in ('tvae.py', 'body_ae.py', 'data/heldout_body_v1.json'): urllib.request.urlretrieve(raw + f, 'code/' + f)
        os.environ['CODE_DIR'] = os.path.abspath('code')
    sys.path.insert(0, os.environ['CODE_DIR'])
    import torch
    from body_ae import BodyAE, reconstruct, decode_grid, scores
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; AMP = torch.bfloat16 if dev == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    if LOCAL: cdir = LOCAL; aef = E('AE', ''); e3f = E('E3', '')
    else:
        from huggingface_hub import hf_hub_download, snapshot_download
        cdir = os.path.join(snapshot_download(repo, repo_type='dataset', allow_patterns=[CACHE + '/*'], max_workers=16), CACHE)
        aef = hf_hub_download(repo, E('AE', 't2_ae/8_set_rk8/ae.pt'), repo_type='dataset'); e3f = hf_hub_download(repo, E('E3', 'e3_v7/e3.json'), repo_type='dataset')
    I = json.load(open(os.path.join(cdir, 'index.json'))); S = I['scans']; NT = len(I['target_leaves']); NL = len(I['leaves']); NONE = I['none']; names = I['leaf_names']
    U = np.zeros((NT, NL), bool)
    for t, ls in enumerate(I['target_leaves']): U[t, ls] = True
    lot = np.full(NT, -1, np.int64)
    for k, l in enumerate(I['leaves']): lot[l] = k
    ck = torch.load(aef, map_location=dev, weights_only=False)
    ae = BodyAE(ck['NT'], ck['nout'], C=ck['C'], P=ck['P'], d=ck['d'], depth=ck['depth'], curve=ck['curve'], nref=ck.get('nref', 1)).to(dev); ae.load_state_dict(ck['state_dict']); ae.eval()
    assert ck['P'] == 4 and ck['form'] == 'set', 'expects the 8 mm leaf-set autoencoder'
    log('autoencoder step', ck['step'], 'C', ck['C'], 'P', ck['P'], 'device', dev)
    # E3 flags -> leaf ids per scan ("latissimus dorsi|left" -> latissimus_dorsi_left)
    e3 = json.load(open(e3f)) if e3f else {'flags': {}}; li = {n: k for k, n in enumerate(names)}; FL = {}; miss = set()
    for c, d in e3['flags'].items():
        for key in d:
            nm, side = key.split('|'); n = nm.replace(' ', '_') + ('_' + side if side else '')
            if n in li: FL.setdefault(c, []).append(li[n])
            else: miss.add(n)
    log('E3 flags: %d scans, %d labels; names not in the leaves: %s' % (len(FL), sum(map(len, FL.values())), sorted(miss)))
    held = set(json.load(open(os.path.join(os.environ['CODE_DIR'], 'data', 'heldout_body_v1.json')))['all'])
    cases = sorted(S) if not os.environ.get('CASES') else os.environ['CASES'].split(','); done = 0; nflag = 0; seg_names = I['segments']; lower = []
    for c in cases:
        f = os.path.join(OUT, c + '.npz')
        z = np.load(os.path.join(cdir, c + '.npz')); idx = z['idx']
        if os.path.exists(f): continue
        nodes = z['nodes']
        grid, _ = reconstruct(ae, nodes, NT, NONE, dev=dev, amp=AMP, codes_only=True); grid = grid.numpy()
        tok = group(grid, idx); fl = flag_tokens(nodes, idx, FL.get(c, []), U); nflag += int(fl.sum())
        np.savez_compressed(f + '.tmp.npz', grid=grid.astype(np.float16), tok=tok.astype(np.float16), flag=fl); os.replace(f + '.tmp.npz', f)
        done += 1
        if done % 50 == 0: log('encoded', done, 'of', len(cases))
    for c in cases:                                                                     # lower-body-only scans: no thorax / head / neck segment
        segs = {seg_names[int(s)] for s in np.load(os.path.join(cdir, c + '.npz'))['skel'][:, 0]} if len(np.load(os.path.join(cdir, c + '.npz'))['skel']) else set()
        if segs and not segs & {'thorax', 'head', 'neck', 'girdle_left', 'girdle_right', 'humerus_left', 'humerus_right'}: lower.append(c)
    tr = [c for c in cases if S[c]['split'] == 'train' and c not in held]; va = [c for c in cases if S[c]['split'] == 'val']
    acc = np.concatenate([np.load(os.path.join(OUT, c + '.npz'))['tok'].astype(np.float32) for c in tr])
    g8 = acc.reshape(len(acc), 8, 8).transpose(0, 2, 1).reshape(-1, 8)                    # the 8 mm channels, for the noise scale
    st = dict(mean=acc.mean(0).tolist(), std=(acc.std(0) + 1e-6).tolist(), std8=g8.std(0).tolist(), mean8=g8.mean(0).tolist(), train=tr, val=va, test=[c for c in cases if S[c]['split'] == 'test'],
              lower_body_only=lower, lower_body_only_train=[c for c in lower if c in tr], flagged_scans=sorted(FL), flagged_tokens_train=int(sum(np.load(os.path.join(OUT, c + '.npz'))['flag'].sum() for c in tr)),
              tokens_train=int(len(acc)), autoencoder=E('AE', 't2_ae/8_set_rk8/ae.pt'), ae_step=int(ck['step']))
    json.dump(st, open(os.path.join(OUT, 'stats.json'), 'w')); log('train %d val %d; lower-body-only %d (%d train); flagged tokens in train %d of %d' % (len(tr), len(va), len(lower), len(st['lower_body_only_train']), st['flagged_tokens_train'], len(acc)))
    # ---- code-space check: decode noisy validation codes, score per structure
    levels = [float(x) for x in E('LEVELS', '0,0.05,0.1,0.2,0.4').split(',')]; sd8 = np.array(st['std8'], np.float32)[:, None, None, None]
    rng = np.random.default_rng(0); ch = va[:: max(1, len(va) // E('NCHECK', 12))][:E('NCHECK', 12)]; R = {s: {} for s in levels}
    for c in ch:
        z = np.load(os.path.join(cdir, c + '.npz')); nodes = z['nodes'].astype(np.int64); grid = np.load(os.path.join(OUT, c + '.npz'))['grid'].astype(np.float32)
        for s in levels:
            g = grid + rng.standard_normal(grid.shape).astype(np.float32) * sd8 * s
            pred = decode_grid(ae, torch.tensor(g), dev=dev, amp=AMP).astype(np.int64)
            for k, v in scores(pred, nodes, U, lot, NL, NONE)['dice'].items(): R[s].setdefault(names[k], []).append(v)
        log('code check', c)
    out = {str(s): {k: float(np.mean(v)) for k, v in sorted(d.items())} for s, d in R.items()}
    summ = {str(s): dict(mean=float(np.mean(list(d.values()))), median=float(np.median(list(d.values())))) for s, d in out.items()}
    json.dump(dict(levels=levels, scans=ch, per_leaf=out, summary=summ), open(os.path.join(OUT, 'code_check.json'), 'w'), indent=1)
    log('CODE CHECK (noise in units of each channel spread -> mean / median leaf Dice)', json.dumps(summ))
    if repo and not LOCAL:
        from huggingface_hub import HfApi
        for k in range(5):
            try: HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='G1 codes from the full body autoencoder', ignore_patterns=['*.tmp*']); break
            except Exception as ex: log('upload retry', k, type(ex).__name__); time.sleep(60)
    log('DONE')
