"""The elf's whole-body interior from the body generator (BodyFlow + T2 autoencoder), on her elf_body.py input.

Windows: centres by farthest-point sampling over her tokens until every token lies in some centre's W nearest; visited
from the pelvis outwards (next = the unvisited centre nearest a visited one). Each window samples its new tokens from
noise (Euler, shared t), with the tokens earlier windows already generated given as clean (t = 1): the per-token noise
level of diffusion forcing, as in training. Codes outside her body: the median code of outside cells of a validation
scan. Decoded by the T2 autoencoder on the whole grid.
env: ARM (300m), CKPT (repo path of flow.pt, t3_flow_long/300m/flow.pt), HINT (1: a generator with the C3 hint input gets
her hair/cloth share per token, elf_body/elf_hint.npy; 0: zeros), STEPS (32), W (4000), SEED (0), LIMIT (windows; smoke only)
args: <elf_body dir> <checkpoint dir on a large disk>
Writes <elf_body dir>/gen_<tag>.npz: pred (leaf per 2 mm voxel), codes (N, 64), window order and centres."""
import os, sys, json, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, 'jobs'), os.path.join(HERE, '..', '..', 'model_to_vrm', 'common')]
from body_flow import BodyFlow, Scan, window, batch
from body_ae import BodyAE, decode_grid
from t3_encode_job import ungroup_into
from huggingface_hub import hf_hub_download, HfApi
t0 = time.time()
def log(*a): print('EG %5.0fs' % (time.time() - t0), *a, flush=True)
ed, ckdir = sys.argv[1:3]
import torch as _t; log('gpu', _t.cuda.get_device_name(0))
ARM = os.environ.get('ARM', '300m'); CK = os.environ.get('CKPT', 't3_flow_long/300m/flow.pt'); STEPS = int(os.environ.get('STEPS', '32')); W = int(os.environ.get('W', '4000'))
SEED = int(os.environ.get('SEED', '0')); LIMIT = int(os.environ.get('LIMIT', '0')); SIZES = {'30m': (512, 10), '100m': (768, 14), '300m': (1024, 24)}
tok = os.environ.get('HF_TOKEN') or __import__('vault').get('huggingface')                       # Colab: HF_TOKEN; local: the vault
R = os.environ.get('REPO') or HfApi(token=tok).whoami()['name'] + '/totalsegmentator-ct-v201'
dl = lambda f, **k: hf_hub_download(R, f, repo_type='dataset', token=tok, **k)
CODES = os.environ.get('CODES', 'codes_t2'); CACHE = os.environ.get('CACHE', 'body_cache_v1'); AEF = os.environ.get('AE', 't2_ae/8_set_rk8/ae.pt')
st = json.load(open(dl(CODES + '/stats.json'))); mean, std = np.array(st['mean'], np.float32), np.array(st['std'], np.float32)
I = json.load(open(dl(CACHE + '/index.json'))); segs = I['segments']
dev = 'cuda'; AMP = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16       # trained in bf16; T4 (Turing) has none
z = dict(np.load(os.path.join(ed, 'elf.npz'))); meta = json.load(open(os.path.join(ed, 'elf_meta.json')))
sc = Scan(z, np.zeros((len(z['idx']), 64), np.float32), mean, std, dict(age=meta['age'], sex=meta['sex']), len(segs)); N = len(sc.idx)
log('elf tokens', N, 'shell', int(sc.shell.sum()), 'skeleton tokens', len(sc.skel))

# outside code: median over the outside 8 mm cells of one validation scan
c0 = st['val'][0]; g0 = np.load(dl(CODES + '/%s.npz' % c0))['grid'].astype(np.float32); i0 = np.load(dl(CACHE + '/%s.npz' % c0))['idx'].astype(np.int64)
inb = np.zeros(g0.shape[1:], bool); o = np.arange(2)
for a in o:
    for b in o:
        for c in o: inb[2 * i0[:, 0] + a, 2 * i0[:, 1] + b, 2 * i0[:, 2] + c] = True
OUTC = np.median(g0[:, ~inb], 1); del g0

fp = dl(CK, local_dir=ckdir); c = torch.load(fp, map_location='cpu', weights_only=False)
FD = c['state_dict']['fin.0.weight'].shape[1]
if FD == 66:                                                                                    # C3 hint input
    hint = np.load(dl('elf_body/elf_hint.npy')) if os.environ.get('HINT', '1') == '1' else np.zeros(N, np.float32)
    sc.feat = np.c_[sc.feat, hint].astype(np.float32); log('hint input', 'on' if hint.any() else 'zero', 'tokens with hint', int((hint > 0).sum()))
d_, L_ = SIZES[ARM]; fl = BodyFlow(C=64, fdim=FD, nseg=len(segs), d=d_, layers=L_).to(dev); fl.load_state_dict(c['state_dict']); fl.eval(); log('generator', CK, 'step', c.get('step')); del c
ck = torch.load(dl(AEF), map_location=dev, weights_only=False)
ae = BodyAE(ck['NT'], ck['nout'], C=ck['C'], P=ck['P'], d=ck['d'], depth=ck['depth'], curve=ck['curve'], nref=ck.get('nref', 1)).to(dev); ae.load_state_dict(ck['state_dict']); ae.eval()

# windows
rng = np.random.default_rng(SEED); near = lambda ce: np.argsort(np.linalg.norm(sc.cen - sc.cen[ce], axis=1), kind='stable')[:W]
pel = segs.index('pelvis'); po = next((k[1:4] * 10.0 for k in sc.skel if int(k[0]) == pel), None)
first = int(np.argmin(np.linalg.norm(sc.cen * 100.0 - po, axis=1))) if po is not None else int(np.argmin(sc.cen[:, 2]))
cent = [first]; cov = np.zeros(N, bool); cov[near(first)] = True; dmin = np.linalg.norm(sc.cen - sc.cen[first], axis=1)
while not cov.all():
    nxt = int(np.argmax(np.where(cov, -1, dmin))); cent.append(nxt); cov[near(nxt)] = True; dmin = np.minimum(dmin, np.linalg.norm(sc.cen - sc.cen[nxt], axis=1))
order = [0]; rest = list(range(1, len(cent))); C3 = sc.cen[cent]
while rest:
    k = min(rest, key=lambda r: np.linalg.norm(C3[order] - C3[r], axis=1).min()); order.append(k); rest.remove(k)
log('windows', len(cent))

@torch.no_grad()
def vel(ii, ss, ce, zz, t):
    b = batch([(sc, ii, ss, ce, zz, t)], dev); b['zt'] = torch.tensor(zz, device=dev)[None]
    with torch.autocast('cuda', dtype=AMP): return fl(b).float()[0].cpu().numpy()
Z = np.zeros((N, 64), np.float32); done = np.zeros(N, bool)
for n, k in enumerate(order[:LIMIT or None]):
    tw = time.time(); ii, ss, ce = window(sc, W, rng, centre=cent[k]); known = done[ii]
    zz = np.where(known[:, None], Z[ii], rng.standard_normal((len(ii), 64)).astype(np.float32))
    for s in range(STEPS):
        t = np.where(known, 1.0, s / STEPS).astype(np.float32); v = vel(ii, ss, ce, zz, t)
        if not np.isfinite(v).all(): raise SystemExit('non-finite velocity (fp16 overflow?)')
        zz = np.where(known[:, None], zz, zz + v / STEPS)
        if n == 0 and s == 0: log('first step %.1fs' % (time.time() - tw))
    Z[ii[~known]] = zz[~known]; done[ii] = True
    log('window %d/%d new %d context %d shell %d  %.0fs' % (n + 1, len(cent), int((~known).sum()), int(known.sum()), len(ss), time.time() - tw))
grid = np.repeat(OUTC[:, None], np.prod(2 * np.array(z['body_shape']) // 8), 1).reshape(8, *(2 * np.array(z['body_shape']) // 8)).astype(np.float32)
ungroup_into(grid, sc.idx[done], Z[done] * std + mean)
tw = time.time(); TL = 8; occ = np.zeros(tuple(z['body_shape'] // 8), bool); occ[tuple(sc.idx.T)] = True    # decode only tiles holding body tokens
pred = np.full(tuple(z['body_shape']), I['none'], np.uint16); tiles = [(i, j, k) for i in range(0, occ.shape[0], TL) for j in range(0, occ.shape[1], TL) for k in range(0, occ.shape[2], TL) if occ[i:i + TL, j:j + TL, k:k + TL].any()]
gt = torch.tensor(grid)
for n_, (i, j, k) in enumerate(tiles):                                                         # same tiles as decode_grid (tile = 8 cache tokens)
    sl = (slice(None), slice(2 * i, 2 * (i + TL)), slice(2 * j, 2 * (j + TL)), slice(2 * k, 2 * (k + TL))); p = decode_grid(ae, gt[sl], tile=TL, dev=dev, amp=AMP)
    pred[8 * i:8 * i + p.shape[0], 8 * j:8 * j + p.shape[1], 8 * k:8 * k + p.shape[2]] = p
    if n_ % 20 == 0: log('decode tile', n_, len(tiles), '%.0fs' % (time.time() - tw))
log('decoded', len(tiles), 'tiles', '%.0fs' % (time.time() - tw))
tag = os.environ.get('TAG', '%s_%s_s%d' % (ARM, os.path.basename(os.path.dirname(CK)) if '/' in CK else 'x', SEED))
np.savez_compressed(os.path.join(ed, 'gen_%s.npz' % tag), pred=pred, codes=Z, done=done, centres=np.array(cent), order=np.array(order))
log('saved', 'gen_%s.npz' % tag)
