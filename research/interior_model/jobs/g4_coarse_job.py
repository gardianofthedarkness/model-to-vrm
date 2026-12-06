"""G4 of plan-generator-scaling: coarse vs fine. Decodes the saved G3 samples (and the autoencoder's own codes) per final
evaluation window and scores them at every depth of the label tree: a leaf's class at depth d is its ancestor at d; targets
whose allowed leaves span several depth-d classes are skipped. Uploads <OUT>/coarse_fine.json and <OUT>/dec/<window>.npz
(target, window mask, decoded leaves per arm and the autoencoder) for the report's pictures.
env: COMMIT, ARMS (30m,100m,300m), OUT (t3_flow/g4). args: <repo>"""
import sys, os, json, time, urllib.request, numpy as np, torch
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
R = sys.argv[1]; C_ = os.environ.get('COMMIT', 'main'); OUT = os.environ.get('OUT', 't3_flow/g4'); os.makedirs(OUT + '/dec', exist_ok=True)
os.makedirs('code', exist_ok=True); raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C_
for f in ('tvae.py', 'body_ae.py', 'body_flow.py', 'jobs/t3_encode_job.py'): urllib.request.urlretrieve(raw + f, 'code/' + os.path.basename(f))
sys.path.insert(0, 'code')
from body_ae import BodyAE, decode_grid
from t3_encode_job import ungroup_into
tok = None
ARMS = os.environ.get('ARMS', '30m,100m,300m').split(',')
st = json.load(open(hf_hub_download(R, 'codes_t2/stats.json', repo_type='dataset', token=tok))); va = st['val']
root = snapshot_download(R, repo_type='dataset', token=tok, max_workers=8,
    allow_patterns=['body_cache_v1/index.json'] + ['body_cache_v1/%s.npz' % c for c in va] + ['codes_t2/%s.npz' % c for c in va] + ['t3_flow/%s/samples.npz' % a for a in ARMS] + ['t2_ae/8_set_rk8/ae.pt'])
I = json.load(open(os.path.join(root, 'body_cache_v1/index.json'))); NT = len(I['target_leaves']); NL = len(I['leaves']); NONE = I['none']
U = np.zeros((NT, NL), bool)
for t, ls in enumerate(I['target_leaves']): U[t, ls] = True
par = I['parent']; depth = np.zeros(NT, int)
def dep(t):
    d = 0
    if t >= len(par): return 0
    while par[t] is not None and par[t] >= 0: t = par[t]; d += 1
    return d
depth = np.array([dep(t) for t in range(NT)]); leaf_node = np.array(I['leaves']); MAXD = int(depth[leaf_node].max())
def anc(t, d):
    while depth[t] > d: t = par[t]
    return t
A = {d: np.array([anc(n, d) for n in leaf_node]) for d in range(MAXD + 1)}          # leaf index -> class node at depth d
TC = {}
for d in A:                                                                        # target node -> class at depth d, or -1 if ambiguous
    tc = np.full(NT + 1, -1, np.int64)
    for t in range(NT):
        s = np.unique(A[d][U[t]]); tc[t] = s[0] if len(s) == 1 else -1
    TC[d] = tc
print('max depth', MAXD, 'classes per depth', {d: len(np.unique(A[d])) for d in A}, flush=True)
dev = 'cuda'; AMP = torch.bfloat16; ck = torch.load(os.path.join(root, 't2_ae/8_set_rk8/ae.pt'), map_location=dev, weights_only=False)
ae = BodyAE(ck['NT'], ck['nout'], C=ck['C'], P=ck['P'], d=ck['d'], depth=ck['depth'], curve=ck['curve'], nref=ck.get('nref', 1)).to(dev); ae.load_state_dict(ck['state_dict']); ae.eval()
def dscore(pred, tgt, d):
    m = tgt != NONE; t = TC[d][tgt[m]]; p = A[d][pred[m]]; k = t >= 0; t, p = t[k], p[k]
    nt = np.bincount(t, minlength=NT); npd = np.bincount(p, minlength=NT); tp = np.bincount(t[t == p], minlength=NT)
    return {int(c): float(2 * tp[c] / (nt[c] + npd[c])) for c in np.flatnonzero(nt >= 10)}
S = {a: np.load(os.path.join(root, 't3_flow/%s/samples.npz' % a)) for a in ARMS}
keys = sorted(S[ARMS[0]].files); res = {}; t0 = time.time()
for n, key in enumerate(keys):
    c, r = key.split('|'); nodes = np.load(os.path.join(root, 'body_cache_v1', c + '.npz'))['nodes']; grid = np.load(os.path.join(root, 'codes_t2', c + '.npz'))['grid'].astype(np.float32)
    idx = S[ARMS[0]][key][:, :3].astype(np.int64); lo = idx.min(0); hi = idx.max(0) + 1
    box = tuple(slice(2 * a, 2 * b) for a, b in zip(lo, hi)); vbox = tuple(slice(8 * a, 8 * b) for a, b in zip(lo, hi))
    win = np.zeros(nodes[vbox].shape, bool)
    for q in idx - lo: win[q[0] * 8:(q[0] + 1) * 8, q[1] * 8:(q[1] + 1) * 8, q[2] * 8:(q[2] + 1) * 8] = True
    tg = np.where(win, nodes[vbox].astype(np.int64), NONE)
    preds = {'ae': decode_grid(ae, torch.tensor(grid[(slice(None),) + box]), dev=dev, amp=AMP).astype(np.int64)}
    for a in ARMS:
        z = S[a][key]; assert (z[:, :3].astype(np.int64) == idx).all()
        g = grid.copy(); ungroup_into(g, idx, z[:, 3:].astype(np.float32)); preds[a] = decode_grid(ae, torch.tensor(g[(slice(None),) + box]), dev=dev, amp=AMP).astype(np.int64)
    res[key] = {p: {d: dscore(v, tg, d) for d in A} for p, v in preds.items()}
    np.savez_compressed(OUT + '/dec/%s.npz' % key.replace('|', '_'), tg=tg.astype(np.uint16), win=win, **{p: v.astype(np.uint16) for p, v in preds.items()})
    if n % 10 == 0: print(n, len(keys), key, '%.0fs' % (time.time() - t0), flush=True)
json.dump(dict(maxd=MAXD, classes={d: int(len(np.unique(A[d]))) for d in A}, windows=res), open(OUT + '/coarse_fine.json', 'w'))
for p in ['ae'] + ARMS:
    print(p, ' '.join('d%d %.3f' % (d, np.mean([v for k in res for v in res[k][p][d].values()])) for d in A), flush=True)
HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=R, repo_type='dataset', commit_message='G4 coarse vs fine')
print('uploaded', OUT, flush=True)
