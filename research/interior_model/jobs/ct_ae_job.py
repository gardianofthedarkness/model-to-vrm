# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "scipy", "torch", "nibabel"]
# ///
"""Plain-CT gate, step 2 (user's direction 2026-12-13): can the grey values themselves be compressed at the label
autoencoder's token size, and which tissue borders survive? No labels are used in training; they are the judge only.

Data: adult TotalSegmentator scans that have labels_v3, never one of the D5 held-out list. Per scan the CT on the
labels' crop (as label_hu_job), outside the body (label 0: air, table) set to -1024, resampled to 2 mm (CT linear,
labels nearest). CT read by range requests from the raw zip in the private repo, so the zip is not downloaded.
Model: body_ae's patch transformer with one input and one output channel (tvae.Block): tokens of P^3 voxels, C numbers
each, KL term as there. Loss: L1 on HU / 1000 (HU clipped to the range of label_hu_job, -1024..2000).
Arms: ARMS, a comma list of C (numbers per token). Same scans, crops and seed for every arm, one after the other.
Judge on whole validation scans (latent means, tiles of CROP voxels):
  mae_hu          mean absolute error inside the body, and per tissue group
  borders         per pair of tissue groups (label_tree_v3's ontology groups): the grey step across a label border and
                  the AUC of border pairs against pairs inside one label (0.5 invisible, 1 always visible), on the
                  original 2 mm CT and on the reconstruction. A border survives when its AUC and step are kept.
Uploads <OUT>/<arm>/ (ae.pt, result.json, recon_<scan>.npz for NKEEP validation scans: ct, recon, labels) and
<OUT>/summary.json. An arm whose result.json is in the repo is skipped.
env: OUT (ct_ae_v1), ARMS (8,32), STEPS (10000), NTRAIN (100), NVAL (20), NKEEP (3), BS (4), CROP (64 voxels), P (4),
AE_D (256), AE_DEPTH (8), KLW (1e-4), LR (3e-4), PAR (8 prep processes), LABELS (labels_v3),
LOCAL (a folder of <scan>.npz with ct, labels, zoom at the scan's own spacing: test without the repo), CODE_DIR, COMMIT.
args: <repo>"""
import os, sys, json, time, zipfile, urllib.request, numpy as np
t0 = time.time(); G = {}
E = lambda k, d: type(d)(os.environ.get(k, d))
def log(*a): print('CT %6.0fs' % (time.time() - t0), *a, flush=True)
LO, HI = -1024.0, 2000.0

def to2mm(ct, lab, zoom):
    from scipy.ndimage import zoom as rz
    f = np.asarray(zoom, float) / 2.0; ct = np.where(lab == 0, LO, ct).astype(np.float32)
    return np.clip(rz(ct, f, order=1, mode='nearest'), LO, 3000).astype(np.int16), rz(lab, f, order=0, mode='nearest').astype(np.uint16)

def _init(cfg):
    G.update(cfg)
    if cfg.get('repo'):
        from huggingface_hub import HfFileSystem
        G['Z'] = zipfile.ZipFile(HfFileSystem().open('datasets/%s/raw/Totalsegmentator_dataset_v201.zip' % cfg['repo'], 'rb', block_size=8 << 20))

def prep(c):
    out = os.path.join(G['work'], c + '.npz')
    if os.path.exists(out): return c
    try:
        if G.get('local'):
            z = np.load(os.path.join(G['local'], c + '.npz')); ct, lab, zoom = z['ct'].astype(np.float32), z['labels'], z['zoom']
        else:
            import nibabel as nib
            from huggingface_hub import hf_hub_download
            e = next(n for n in G['Z'].namelist() if n.endswith(c + '/ct.nii.gz')); p = os.path.join(G['work'], c + '.nii.gz'); open(p, 'wb').write(G['Z'].read(e)); im = nib.load(p)
            ct = np.asanyarray(im.dataobj).astype(np.float32); zoom = np.array(im.header.get_zooms()[:3]); os.remove(p)
            m = json.load(open(hf_hub_download(G['repo'], 'codes_v1/%s.json' % c, repo_type='dataset'))); lo = np.array(m['crop_lo']); hi = lo + np.array(m['crop_shape'])
            pad = [(0, max(0, h - n)) for h, n in zip(hi, ct.shape)]
            if any(q[1] for q in pad): ct = np.pad(ct, pad, constant_values=LO)
            ct = ct[tuple(slice(x, y) for x, y in zip(lo, hi))]
            lab = np.load(hf_hub_download(G['repo'], '%s/%s.npz' % (G['labels'], c), repo_type='dataset'))['labels']; assert lab.shape == ct.shape, (lab.shape, ct.shape)
        a, b = to2mm(ct, lab, zoom); np.savez_compressed(out, ct=a, labels=b); return c
    except Exception as ex:
        print('prep failed', c, type(ex).__name__, str(ex)[:200], flush=True); return None

def groups(tree):
    """label value -> tissue group, from the ontology tree's upper nodes (as ct_grey_check/border_check.py)"""
    nodes = {n['id']: n for n in tree['nodes']}; GN = ['fat', 'muscle', 'bone', 'air', 'vessel', 'other lean', 'organ']; lut = np.full(65536, -1, np.int64)
    for k, p in tree['value_paths'].items():
        s = ' / '.join(nodes[i]['name'] for i in p[1:3]); g = 'organ'
        for key, v in (('adipose', 'fat'), ('breast', 'fat'), ('muscle organ', 'muscle'), ('skeletal', 'bone'), ('skull', 'bone'), ('lung', 'air'), ('blood vessel', 'vessel'), ('other lean', 'other lean'), ('dense unlabelled', None)):
            if key in s: g = v; break
        if g: lut[int(k)] = GN.index(g)
    return GN, lut

def border_stats(vols, labs, GN, lut, rng, cap=100000):
    """vols: {name: [ct per scan]} judged on the same label borders; returns {name: {border: step median, auc}}"""
    S = {n: {} for n in vols}
    def add(n, key, v):
        if len(v) > cap: v = v[rng.choice(len(v), cap, replace=False)]
        S[n].setdefault(key, []).append(v)
    for si, L in enumerate(labs):
        g = lut[L]
        for ax in range(3):
            l = np.moveaxis(L, ax, 0); gg = np.moveaxis(g, ax, 0); lb, lc, gb, gc = l[1:-2], l[2:-1], gg[1:-2], gg[2:-1]
            ok = (gb >= 0) & (gc >= 0); same = ok & (lb == lc) & (l[:-3] == lb) & (l[3:] == lb); cross = ok & (lb != lc); masks = {}
            for i, a in enumerate(GN):
                m = same & (gb == i)
                if m.any(): masks[('inside', a)] = m
                for j in range(i, len(GN)):
                    m = cross & (((gb == i) & (gc == j)) | ((gb == j) & (gc == i)))
                    if m.any(): masks[(a, GN[j])] = m
            for n, vs in vols.items():
                c = np.moveaxis(vs[si].astype(np.float32), ax, 0); step = np.abs(c[1:-2] - c[2:-1])
                for key, m in masks.items(): add(n, key, step[m])
    def auc(x, y):
        x, y = x[:50000], y[:50000]; r = np.argsort(np.argsort(np.concatenate([x, y]))); return float((r[:len(x)].sum() - len(x) * (len(x) - 1) / 2) / (len(x) * len(y)))
    out = {}
    for n in vols:
        C = {k: rng.permutation(np.concatenate(v)) for k, v in S[n].items()}; out[n] = {}
        for (a, b), st in C.items():
            if a == 'inside': out[n]['inside ' + b] = dict(pairs=int(len(st)), step=float(np.median(st))); continue
            if ('inside', a) not in C or ('inside', b) not in C: continue
            ins = np.concatenate([C[('inside', a)][:25000], C[('inside', b)][:25000]])
            out[n]['%s | %s' % (a, b)] = dict(pairs=int(len(st)), step=float(np.median(st)), auc=auc(st, ins))
    return out

def run_arm(Cn, tr, va, work, out, GN, lut):
    import torch, torch.nn as nn, torch.nn.functional as F_
    from tvae import Block
    P, d, depth, K = E('P', 4), E('AE_D', 256), E('AE_DEPTH', 8), 32; CR, BS, S, KLW, LR = E('CROP', 64), E('BS', 4), E('STEPS', 10000), E('KLW', 1e-4), E('LR', 3e-4)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; AMP = torch.bfloat16 if dev == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    class CTAE(nn.Module):
        def __init__(s):
            super().__init__(); s.patch = nn.Conv3d(1, d, P, stride=P)
            s.enc = nn.ModuleList([Block(d, 8) for _ in range(depth)]); s.en = nn.LayerNorm(d); s.to_lat = nn.Linear(d, 2 * Cn)
            s.from_lat = nn.Linear(Cn, d); s.dec = nn.ModuleList([Block(d, 8) for _ in range(depth)]); s.dn = nn.LayerNorm(d)
            s.shuffle = nn.Linear(d, K * P ** 3); s.refine = nn.Conv3d(K, K, 3, padding=1); s.head = nn.Conv3d(K, 1, 1)
        def lat(s, x):
            h = s.patch(x[:, None]); g = tuple(h.shape[2:]); h = h.flatten(2).transpose(1, 2)
            for b in s.enc: h = b(h, g)
            mu, lv = s.to_lat(s.en(h)).chunk(2, -1); return mu, lv.clamp(-30, 20), g
        def dec_(s, z, g):
            B = z.shape[0]; h = s.from_lat(z)
            for b in s.dec: h = b(h, g)
            y = s.shuffle(s.dn(h)).view(B, *g, K, P, P, P).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(B, K, g[0] * P, g[1] * P, g[2] * P)
            return s.head(F_.gelu(y + s.refine(y)))[:, 0]
        def forward(s, x, sample=True):
            mu, lv, g = s.lat(x); z = mu + torch.randn_like(mu) * (0.5 * lv).exp() if sample else mu
            return s.dec_(z, g), 0.5 * (mu ** 2 + lv.exp() - 1 - lv).mean()
    torch.manual_seed(0); rng = np.random.default_rng(0); ae = CTAE().to(dev); log('arm C=%d params %.1fM tokens of %d mm, %d numbers each' % (Cn, sum(p.numel() for p in ae.parameters()) / 1e6, 2 * P, Cn))
    Z = {c: np.load(os.path.join(work, c + '.npz')) for c in tr + va}; Z = {c: (z['ct'], z['labels']) for c, z in Z.items()}
    body = {c: np.argwhere(Z[c][1][::4, ::4, ::4] > 0) * 4 for c in tr}; tr = [c for c in tr if len(body[c])]
    norm = lambda a: np.clip(a.astype(np.float32), LO, HI) / 1000.0
    def crop():
        c = tr[rng.integers(len(tr))]; ct = Z[c][0]; p = body[c][rng.integers(len(body[c]))] + rng.integers(-CR // 2, CR // 2, 3); lo = np.clip(p - CR // 2, 0, np.maximum(np.array(ct.shape) - CR, 0))
        a = ct[lo[0]:lo[0] + CR, lo[1]:lo[1] + CR, lo[2]:lo[2] + CR]
        if a.shape != (CR, CR, CR): a = np.pad(a, [(0, CR - n) for n in a.shape], constant_values=int(LO))
        return norm(a)
    opt = torch.optim.AdamW(ae.parameters(), lr=LR, weight_decay=0.01); sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=S, pct_start=min(0.05, 500 / max(S, 1)) if S > 10 else 0.3)
    hist = []; tl = time.time()
    for step in range(1, S + 1):
        x = torch.tensor(np.stack([crop() for _ in range(BS)]), device=dev)
        with torch.autocast('cuda', dtype=AMP, enabled=dev == 'cuda'):
            y, kl = ae(x); l1 = (y.float() - x).abs().mean(); loss = l1 + KLW * kl
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0); opt.step(); sched.step(); hist.append(float(l1))
        if step % max(1, S // 20) == 0 or step == S: log('C=%d step %d L1 %.1f HU (last 200), %.2f s/step' % (Cn, step, 1000 * np.mean(hist[-200:]), (time.time() - tl) / step))
    ae.eval(); os.makedirs(out, exist_ok=True); torch.save(dict(state_dict=ae.state_dict(), C=Cn, P=P, d=d, depth=depth, K=K), os.path.join(out, 'ae.pt'))
    @torch.no_grad()
    def recon(ct):
        sh = np.array(ct.shape); pd = (-sh) % P; a = np.pad(norm(ct), [(0, int(q)) for q in pd], constant_values=LO / 1000); r = np.zeros(a.shape, np.float32)
        for i in range(0, a.shape[0], CR):
            for j in range(0, a.shape[1], CR):
                for k in range(0, a.shape[2], CR):
                    sl = (slice(i, i + CR), slice(j, j + CR), slice(k, k + CR)); x = torch.tensor(a[sl], device=dev)[None]
                    with torch.autocast('cuda', dtype=AMP, enabled=dev == 'cuda'): r[sl] = ae(x, sample=False)[0][0].float().cpu().numpy()
        return (1000 * r[:sh[0], :sh[1], :sh[2]]).astype(np.float32)
    O, Rr, Ls = [], [], []; err = {g: [0.0, 0] for g in GN + ['body']}
    for n, c in enumerate(va):
        ct, lab = Z[c]; o = np.clip(ct.astype(np.float32), LO, HI); r = recon(ct); O.append(o); Rr.append(r); Ls.append(lab); e = np.abs(r - o); g = lut[lab]
        err['body'][0] += float(e[lab > 0].sum()); err['body'][1] += int((lab > 0).sum())
        for i, gn in enumerate(GN): err[gn][0] += float(e[g == i].sum()); err[gn][1] += int((g == i).sum())
        if n < E('NKEEP', 3): np.savez_compressed(os.path.join(out, 'recon_%s.npz' % c), ct=ct, recon=np.clip(r, LO, 3000).astype(np.int16), labels=lab)
    B = border_stats({'original': O, 'reconstruction': Rr}, Ls, GN, lut, np.random.default_rng(0))
    res = dict(C=Cn, P=P, token_mm=2 * P, d=d, depth=depth, steps=S, train_scans=len(tr), val_scans=len(va), l1_last200_hu=1000 * float(np.mean(hist[-200:])),
               mae_hu={k: (v[0] / v[1] if v[1] else None) for k, v in err.items()}, borders=B, numbers_per_litre=Cn / (2 * P / 100.0) ** 3)
    json.dump(res, open(os.path.join(out, 'result.json'), 'w'), indent=1)
    log('C=%d body MAE %.1f HU | ' % (Cn, res['mae_hu']['body']) + '; '.join('%s %.2f->%.2f' % (k, B['original'][k]['auc'], B['reconstruction'][k]['auc']) for k in ('fat | muscle', 'muscle | bone', 'muscle | muscle') if k in B['original'] and k in B['reconstruction']))
    return res

if __name__ == '__main__':
    repo = sys.argv[1] if len(sys.argv) > 1 else None; LOCAL = os.environ.get('LOCAL'); C_ = os.environ.get('COMMIT', 'main'); OUT = E('OUT', 'ct_ae_v1'); os.makedirs(OUT, exist_ok=True)
    if not os.environ.get('CODE_DIR'):
        os.makedirs('code', exist_ok=True); raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C_
        for f in ('tvae.py', 'data/heldout_body_v1.json'): urllib.request.urlretrieve(raw + f, 'code/' + os.path.basename(f))
        os.environ['CODE_DIR'] = os.path.abspath('code')
    CD = os.environ['CODE_DIR']; sys.path.insert(0, CD); work = os.path.abspath(E('WORK', 'ct2mm')); os.makedirs(work, exist_ok=True)
    held = set(json.load(open(next(p for p in (os.path.join(CD, 'heldout_body_v1.json'), os.path.join(CD, 'data', 'heldout_body_v1.json')) if os.path.exists(p))))['all'])
    if LOCAL:
        names = sorted(f[:-4] for f in os.listdir(LOCAL) if f.endswith('.npz') and f[0] == 's'); tree = json.load(open(E('TREE', ''), encoding='utf-8')); cfg = dict(local=LOCAL, work=work); api = None
    else:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi(); LAB = E('LABELS', 'labels_v3'); names = sorted(f.path.split('/')[-1][:-4] for f in api.list_repo_tree(repo, repo_type='dataset', path_in_repo=LAB) if f.path.endswith('.npz'))
        tree = json.load(open(hf_hub_download(repo, 'label_tree_v3/label_tree.json', repo_type='dataset'), encoding='utf-8')); cfg = dict(repo=repo, labels=LAB, work=work)
    names = [c for c in names if c not in held]; np.random.default_rng(0).shuffle(names); NT, NV = E('NTRAIN', 100), E('NVAL', 20); names = names[:NT + NV]
    log('scans', len(names), '(held-out list excluded:', len(held), ')')
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(E('PAR', 8), initializer=_init, initargs=(cfg,)) as ex: got = [c for c in ex.map(prep, names) if c]
    va = got[-min(NV, max(1, len(got) // 6)):]; tr = [c for c in got if c not in va]; log('prepared', len(got), 'train', len(tr), 'val', len(va))
    GN, lut = groups(tree); summ = {}
    for a in [int(x) for x in E('ARMS', '8,32').split(',')]:
        o = os.path.join(OUT, 'c%d' % a)
        if api:
            try: summ[a] = json.load(open(hf_hub_download(repo, '%s/c%d/result.json' % (OUT, a), repo_type='dataset'))); log('arm', a, 'already done'); continue
            except Exception: pass
        summ[a] = run_arm(a, tr, va, work, o, GN, lut)
        if api: api.upload_folder(repo_id=repo, repo_type='dataset', folder_path=o, path_in_repo='%s/c%d' % (OUT, a))
    json.dump(dict(train=tr, val=va, arms={str(k): dict(mae_hu=v['mae_hu'], borders=v['borders']) for k, v in summ.items()}), open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    if api: api.upload_file(path_or_fileobj=os.path.join(OUT, 'summary.json'), path_in_repo=OUT + '/summary.json', repo_id=repo, repo_type='dataset')
    log('DONE')
