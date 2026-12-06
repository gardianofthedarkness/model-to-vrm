"""G4 diagnostics of plan-generator-scaling: why the generator misses the coarse layout. On a subset of the final
evaluation windows (same scans and region centres as G3), with the trained 300M generator:
  sampling      Euler 32 steps (G3's setting), Euler 128, Heun 32 (64 model calls)
  conditioning  Euler 32 without shell tokens, without skeleton tokens, without both (same noise as the full run)
  denoising     one-step prediction of the clean codes from z_t = (1 - t) z0 + t z1 at fixed t (t = 0 is pure noise):
                z1_hat = z_t + (1 - t) v
Each output is decoded by the T2 autoencoder and scored at label-tree depths 1, 3 and 9 (9 = every leaf), as g4_coarse_job;
the autoencoder's own codes are the ceiling. Uploads <OUT>/diag.json.
env: COMMIT, ARM (300m), EVERY (take every n-th window, 3), OUT (t3_flow/g4), LIMIT (windows, 0 = all; smoke only),
W (window tokens, 4000), NOUP (1: no upload; smoke only), LOCAL_ROOT (a local snapshot; smoke only). args: <repo>"""
import sys, os, json, time, copy, urllib.request, numpy as np, torch
t0 = time.time()
def log(*a): print('G4D %6.0fs' % (time.time() - t0), *a, flush=True)
R = sys.argv[1]; C_ = os.environ.get('COMMIT', 'main'); OUT = os.environ.get('OUT', 't3_flow/g4'); os.makedirs(OUT, exist_ok=True)
ARM = os.environ.get('ARM', '300m'); EVERY = int(os.environ.get('EVERY', '3')); LIMIT = int(os.environ.get('LIMIT', '0')); W = int(os.environ.get('W', '4000'))
SIZES = {'30m': (512, 10), '100m': (768, 14), '300m': (1024, 24)}; REGIONS = ['thorax', 'lumbar', 'pelvis', 'femur']
if not os.environ.get('CODE_DIR'):
    os.makedirs('code', exist_ok=True); raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C_
    for f in ('tvae.py', 'body_ae.py', 'body_flow.py', 'jobs/t3_encode_job.py'): urllib.request.urlretrieve(raw + f, 'code/' + os.path.basename(f))
    os.environ['CODE_DIR'] = os.path.abspath('code')
sys.path.insert(0, os.environ['CODE_DIR'])
from body_ae import BodyAE, decode_grid
from body_flow import BodyFlow, Scan, window, batch
from t3_encode_job import ungroup_into
from huggingface_hub import hf_hub_download, snapshot_download, HfApi

def region_centres(sc, segs):
    out = {}
    for r in REGIONS:
        ids = [k for k, n in enumerate(segs) if n.startswith(r)]; m = np.isin(sc.seg, ids)
        if m.sum() >= 50: out[r] = int(np.argmin(np.linalg.norm(sc.cen - sc.cen[m].mean(0), axis=1)))
    return out

root = os.environ.get('LOCAL_ROOT')
st = json.load(open(os.path.join(root, 'codes_t2/stats.json') if root else hf_hub_download(R, 'codes_t2/stats.json', repo_type='dataset'))); va = st['val']
if not root:
    root = snapshot_download(R, repo_type='dataset', max_workers=8, allow_patterns=['body_cache_v1/index.json', 'codes_t2/stats.json', 't2_ae/8_set_rk8/ae.pt', 't3_flow/%s/flow.pt' % ARM]
                             + ['body_cache_v1/%s.npz' % c for c in va] + ['codes_t2/%s.npz' % c for c in va])
I = json.load(open(os.path.join(root, 'body_cache_v1/index.json'))); NT = len(I['target_leaves']); NL = len(I['leaves']); NONE = I['none']; segs = I['segments']
U = np.zeros((NT, NL), bool)
for t, ls in enumerate(I['target_leaves']): U[t, ls] = True
par = I['parent']
def dep(t):
    d = 0
    if t >= len(par): return 0
    while par[t] is not None and par[t] >= 0: t = par[t]; d += 1
    return d
depth = np.array([dep(t) for t in range(NT)]); leaf_node = np.array(I['leaves'])
def anc(t, d):
    while depth[t] > d: t = par[t]
    return t
DEPTHS = [1, 3, 9]; A = {d: np.array([anc(n, d) for n in leaf_node]) for d in DEPTHS}; TC = {}
for d in DEPTHS:
    tc = np.full(NT + 1, -1, np.int64)
    for t in range(NT):
        s = np.unique(A[d][U[t]]); tc[t] = s[0] if len(s) == 1 else -1
    TC[d] = tc
def dscore(pred, tgt, d):
    m = tgt != NONE; t = TC[d][tgt[m]]; p = A[d][pred[m]]; k = t >= 0; t, p = t[k], p[k]
    nt = np.bincount(t, minlength=NT); npd = np.bincount(p, minlength=NT); tp = np.bincount(t[t == p], minlength=NT)
    return [float(2 * tp[c] / (nt[c] + npd[c])) for c in np.flatnonzero(nt >= 10)]

dev = 'cuda'; AMP = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
log('gpu', torch.cuda.get_device_name(0), 'amp', AMP)
ck = torch.load(os.path.join(root, 't2_ae/8_set_rk8/ae.pt'), map_location=dev, weights_only=False)
ae = BodyAE(ck['NT'], ck['nout'], C=ck['C'], P=ck['P'], d=ck['d'], depth=ck['depth'], curve=ck['curve'], nref=ck.get('nref', 1)).to(dev); ae.load_state_dict(ck['state_dict']); ae.eval()
c0 = torch.load(os.path.join(root, 't3_flow/%s/flow.pt' % ARM), map_location='cpu', weights_only=False)
d_, L_ = SIZES[ARM]; fl = BodyFlow(C=64, nseg=len(segs), d=d_, layers=L_).to(dev); fl.load_state_dict(c0['state_dict']); fl.eval(); del c0
mean, std = np.array(st['mean'], np.float32), np.array(st['std'], np.float32)

@torch.no_grad()
def vel(sc, ii, ss, cc, z, t):
    b = batch([(sc, ii, ss, cc, z, t)], dev); b['zt'] = torch.tensor(z, device=dev)[None]
    with torch.autocast('cuda', dtype=AMP): return fl(b).float()[0].cpu().numpy()
def euler(sc, ii, ss, cc, z, steps):
    for k in range(steps): z = z + vel(sc, ii, ss, cc, z, np.full(len(ii), k / steps, np.float32)) / steps
    return z
def heun(sc, ii, ss, cc, z, steps):
    h = 1.0 / steps
    for k in range(steps):
        t = k * h; v1 = vel(sc, ii, ss, cc, z, np.full(len(ii), t, np.float32)); zp = z + h * v1
        if k == steps - 1: z = zp; break
        v2 = vel(sc, ii, ss, cc, zp, np.full(len(ii), t + h, np.float32)); z = z + h * (v1 + v2) / 2
    return z

keys = []
for c in va:
    z = np.load(os.path.join(root, 'body_cache_v1', c + '.npz')); k = np.load(os.path.join(root, 'codes_t2', c + '.npz'))
    sc = Scan({q: z[q] for q in ('idx', 'feat', 'shell', 'seg', 'segpos', 'skel')}, k['tok'].astype(np.float32), mean, std, I['scans'][c], len(segs))
    for r, ce in region_centres(sc, segs).items(): keys.append((c, r, ce))
keys = keys[::EVERY][:LIMIT or None]; log(ARM, 'windows', len(keys), 'of the final evaluation every', EVERY)
TS = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9]; res = {}; rng = np.random.default_rng(5)
for n, (c, r, ce) in enumerate(keys):
    z = np.load(os.path.join(root, 'body_cache_v1', c + '.npz')); k = np.load(os.path.join(root, 'codes_t2', c + '.npz'))
    sc = Scan({q: z[q] for q in ('idx', 'feat', 'shell', 'seg', 'segpos', 'skel')}, k['tok'].astype(np.float32), mean, std, I['scans'][c], len(segs))
    nodes = z['nodes']; grid = k['grid'].astype(np.float32)
    ii, ss, cc = window(sc, W, rng, centre=ce); idx = sc.idx[ii].astype(np.int64); lo = idx.min(0); hi = idx.max(0) + 1
    box = tuple(slice(2 * a, 2 * b) for a, b in zip(lo, hi)); vbox = tuple(slice(8 * a, 8 * b) for a, b in zip(lo, hi))
    win = np.zeros(nodes[vbox].shape, bool)
    for q in idx - lo: win[q[0] * 8:(q[0] + 1) * 8, q[1] * 8:(q[1] + 1) * 8, q[2] * 8:(q[2] + 1) * 8] = True
    tg = np.where(win, nodes[vbox].astype(np.int64), NONE)
    def score(zn):
        g = grid.copy(); ungroup_into(g, idx, zn * std + mean)
        p = decode_grid(ae, torch.tensor(g[(slice(None),) + box]), dev=dev, amp=AMP).astype(np.int64)
        return {d: dscore(p, tg, d) for d in DEPTHS}
    noskel = copy.copy(sc); noskel.skel = sc.skel[:0]; none_s = ss[:0]
    z0 = rng.standard_normal((len(ii), 64)).astype(np.float32); z1 = sc.z1[ii]
    out = {}
    pr = decode_grid(ae, torch.tensor(grid[(slice(None),) + box]), dev=dev, amp=AMP).astype(np.int64); out['ae'] = {d: dscore(pr, tg, d) for d in DEPTHS}
    out['euler32'] = score(euler(sc, ii, ss, cc, z0.copy(), 32))
    out['euler128'] = score(euler(sc, ii, ss, cc, z0.copy(), 128))
    out['heun32'] = score(heun(sc, ii, ss, cc, z0.copy(), 32))
    out['no_shell'] = score(euler(sc, ii, none_s, cc, z0.copy(), 32))
    out['no_skeleton'] = score(euler(noskel, ii, ss, cc, z0.copy(), 32))
    out['no_both'] = score(euler(noskel, ii, none_s, cc, z0.copy(), 32))
    for t in TS:
        zt = (1 - t) * z0 + t * z1; v = vel(sc, ii, ss, cc, zt, np.full(len(ii), t, np.float32)); out['onestep_t%.2f' % t] = score(zt + (1 - t) * v)
    res['%s|%s' % (c, r)] = out
    if n % 5 == 0: log(n, len(keys), c, r, 'euler32 d1 %.3f | onestep t0 d1 %.3f | no_both d1 %.3f' % (np.mean(out['euler32'][1]), np.mean(out['onestep_t0.00'][1]), np.mean(out['no_both'][1])))
summ = {m: {d: float(np.mean([v for w in res.values() for v in w[m][d]])) for d in DEPTHS} for m in next(iter(res.values()))}
json.dump(dict(arm=ARM, windows=len(res), depths=DEPTHS, summary=summ, per_window=res), open(os.path.join(OUT, 'diag.json'), 'w'))
for m, s in summ.items(): log('%-16s' % m, ' '.join('d%d %.3f' % (d, s[d]) for d in DEPTHS))
if not os.environ.get('NOUP'):
    HfApi().upload_file(path_or_fileobj=os.path.join(OUT, 'diag.json'), path_in_repo=OUT + '/diag.json', repo_id=R, repo_type='dataset', commit_message='G4 diagnostics'); log('uploaded', OUT + '/diag.json')
