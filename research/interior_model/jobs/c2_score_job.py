"""C2 of plan-body-compartments, scoring the small A/B on the 117 final windows of G3 (57 val scans, one window per
region centre): both arms judged as body units against the units truth (body_units_v1).
  units arm  t3u_flow/30m samples, decoded by the units autoencoder (t2u_ae) -> units directly
  leaf arm   t3_flow/30m samples (G3), decoded by T2 -> leaves -> units by the same labeller (body_units.py: intensity
             pieces and sub-token pieces join the unit holding most of their border)
  ceilings   each autoencoder on the true codes (the leaf one cut to units the same way)
Per window: unit Dice (mean over units with >= 10 truth voxels), pieces per unit present, stray share (volume outside
each unit's largest piece). The units arm is also scored after the sub-token piece rule (as the labeller applies it
to the truth). Then the elf with both arms (elf_body_gen.py) for the eye. Uploads <OUT>/score.json, <OUT>/elf_*.npz.
env: COMMIT, OUT (c2), STEPS (32 Euler steps). args: <repo>"""
import os, sys, json, time, subprocess, urllib.request, numpy as np, torch, cc3d
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
t0 = time.time()
def log(*a): print('C2S %6.0fs' % (time.time() - t0), *a, flush=True)
R = sys.argv[1]; C_ = os.environ.get('COMMIT', 'main'); OUT = os.environ.get('OUT', 'c2'); os.makedirs(OUT, exist_ok=True)
os.makedirs('code', exist_ok=True); raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C_
for f in ('tvae.py', 'body_ae.py', 'body_flow.py', 'jobs/t3_encode_job.py', 'body_units.py', 'elf_body_gen.py'): urllib.request.urlretrieve(raw + f, 'code/' + os.path.basename(f))
sys.path.insert(0, 'code')
from body_ae import BodyAE, decode_grid
from t3_encode_job import ungroup_into
import body_units as bu
dev = 'cuda'; AMP = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16; log('gpu', torch.cuda.get_device_name(0))
va = json.load(open(hf_hub_download(R, 'codes_t2/stats.json', repo_type='dataset')))['val']
root = snapshot_download(R, repo_type='dataset', max_workers=8, allow_patterns=['body_cache_v1/index.json', 'body_units_v1/index.json', 't2_ae/8_set_rk8/ae.pt', 't2u_ae/8_set_rk8/ae.pt',
    't3_flow/30m/samples.npz', 't3u_flow/30m/samples.npz', 'body_units/body_units_v1.json'] + ['%s/%s.npz' % (d, c) for c in va for d in ('body_cache_v1', 'body_units_v1', 'codes_t2', 'codes_t2u')])
P = lambda *a: os.path.join(root, *a)
def load_ae(f):
    ck = torch.load(f, map_location=dev, weights_only=False)
    ae = BodyAE(ck['NT'], ck['nout'], C=ck['C'], P=ck['P'], d=ck['d'], depth=ck['depth'], curve=ck['curve'], nref=ck.get('nref', 1)).to(dev); ae.load_state_dict(ck['state_dict']); ae.eval(); return ae
aeL, aeU = load_ae(P('t2_ae/8_set_rk8/ae.pt')), load_ae(P('t2u_ae/8_set_rk8/ae.pt'))
IL = json.load(open(P('body_cache_v1/index.json'))); IU = json.load(open(P('body_units_v1/index.json'))); NONE = IL['none']
rules = json.load(open(P('body_units/body_units_v1.json'))); Cut = bu.Cutter(P('body_cache_v1'), rules); fu = rules['final_units']
to_final = np.array([fu.index(rules['merge'].get(u, u)) for u in Cut.units], np.int64)                # labeller's base unit -> final unit index
OUTU = fu.index('outside'); NU = len(fu); leafL = np.array(IL['leaves'])
SL, SU = np.load(P('t3_flow/30m/samples.npz')), np.load(P('t3u_flow/30m/samples.npz'))

def leaves_to_units(pred_leaf, z, box):
    """decoded leaf indices in a box of a scan -> final unit index per voxel (labeller on a scan-sized node map)"""
    nodes = np.full(z['nodes'].shape, NONE, np.int64); nodes[box] = leafL[pred_leaf]
    zz = dict(nodes=nodes.astype(np.uint16), idx=z['idx'], seg=z['seg'], segpos=z['segpos']); U = Cut.units_of(zz)
    return np.where(U < 0, -1, to_final[np.maximum(U, 0)])[box]
def small_rule(u):
    """the labeller's sub-token piece rule on a unit map (final unit ids, -1 none)"""
    T = bu.TOKEN_ML / bu.VOX_ML; body = (u >= 0) & (u != OUTU)
    lab, n = cc3d.connected_components(np.where(body, u + 1, 0), connectivity=26, return_N=True); lab = lab.astype(np.int64)
    size = np.bincount(lab.ravel(), minlength=n + 1); sm = size < T; sm[0] = False; a = sm[lab]
    if not a.any(): return u
    from scipy import ndimage as ndi
    ring = ndi.binary_dilation(a, np.ones((3, 3, 3), bool)) & ~a; pl = ndi.maximum_filter(np.where(a, lab, 0), 3)[ring]; ul = u[ring]
    ok = (pl > 0) & (ul >= 0) & (ul != OUTU); h = np.bincount(pl[ok] * NU + ul[ok], minlength=(n + 1) * NU).reshape(n + 1, NU)
    best = h.argmax(1); take = h[np.arange(n + 1), best] * 2 > h.sum(1); u = u.copy(); m = a & take[lab]; u[m] = best[lab[m]]; return u
def score(pred, tg, w):
    m = w & (tg >= 0) & (tg != OUTU); dice = []; pieces = []; tot = 0; stray = 0
    for c in np.unique(tg[m]):
        t = (tg == c) & m; p = (pred == c) & w
        if t.sum() >= 10: dice.append(2 * (t & p).sum() / (t.sum() + p.sum()))
    for c in np.unique(pred[w & (pred >= 0)]):
        if c == OUTU: continue
        p = (pred == c) & w; lab, k = cc3d.connected_components(p, connectivity=26, return_N=True)
        if k: big = np.bincount(lab.ravel())[1:].max(); pieces.append(k); tot += p.sum(); stray += p.sum() - big
    return dict(dice=float(np.mean(dice)) if dice else None, pieces=float(np.mean(pieces)) if pieces else None, pieces_total=int(np.sum(pieces)), stray=float(stray / max(tot, 1)))

res = {}; keys = sorted(SU.files)
for n, key in enumerate(keys):
    c, r = key.split('|'); z = np.load(P('body_cache_v1', c + '.npz')); zu = np.load(P('body_units_v1', c + '.npz'))
    gL = np.load(P('codes_t2', c + '.npz'))['grid'].astype(np.float32); gU = np.load(P('codes_t2u', c + '.npz'))['grid'].astype(np.float32)
    idx = SU[key][:, :3].astype(np.int64); assert (SL[key][:, :3].astype(np.int64) == idx).all(), key
    lo = idx.min(0); hi = idx.max(0) + 1; box = tuple(slice(2 * a, 2 * b) for a, b in zip(lo, hi)); vbox = tuple(slice(8 * a, 8 * b) for a, b in zip(lo, hi))
    w = np.zeros(zu['nodes'][vbox].shape, bool)
    for q in idx - lo: w[q[0] * 8:(q[0] + 1) * 8, q[1] * 8:(q[1] + 1) * 8, q[2] * 8:(q[2] + 1) * 8] = True
    tn = zu['nodes'][vbox].astype(np.int64); tg = np.where(tn == NONE, -1, tn - 1)                         # unit node k+1 -> unit k
    dec = lambda ae, g: decode_grid(ae, torch.tensor(g[(slice(None),) + box]), dev=dev, amp=AMP).astype(np.int64)
    out = {}
    out['ceiling_units'] = score(dec(aeU, gU), tg, w)
    out['ceiling_leaf_cut'] = score(leaves_to_units(dec(aeL, gL), z, vbox), tg, w)
    g = gU.copy(); ungroup_into(g, idx, SU[key][:, 3:].astype(np.float32)); pu = dec(aeU, g)
    out['units_arm'] = score(pu, tg, w); out['units_arm_small_rule'] = score(small_rule(pu), tg, w)
    g = gL.copy(); ungroup_into(g, idx, SL[key][:, 3:].astype(np.float32)); out['leaf_arm_cut'] = score(leaves_to_units(dec(aeL, g), z, vbox), tg, w)
    res[key] = out
    if n % 10 == 0: log(n, len(keys), key, {k: (round(v['dice'] or 0, 3), round(v['pieces'] or 0, 1)) for k, v in out.items()})
summ = {k: {m: float(np.nanmean([w[k][m] if w[k][m] is not None else np.nan for w in res.values()])) for m in ('dice', 'pieces', 'pieces_total', 'stray')} for k in next(iter(res.values()))}
json.dump(dict(summary=summ, per_window=res, units=fu), open(os.path.join(OUT, 'score.json'), 'w'), indent=1)
for k, s in summ.items(): log('%-22s dice %.3f  pieces/unit %.2f  pieces %.0f  stray %.3f' % (k, s['dice'], s['pieces'], s['pieces_total'], s['stray']))
HfApi().upload_file(path_or_fileobj=os.path.join(OUT, 'score.json'), path_in_repo=OUT + '/score.json', repo_id=R, repo_type='dataset', commit_message='C2 A/B score')
# the elf with both 30M arms
os.makedirs('elf_body', exist_ok=True)
for f in ('elf.npz', 'elf_meta.json'): hf_hub_download(R, 'elf_body/' + f, repo_type='dataset', local_dir='.')
for tag, ck, ae, cache in (('units30m', 't3u_flow/30m/flow.pt', 't2u_ae/8_set_rk8/ae.pt', 'body_units_v1'), ('leaf30m', 't3_flow/30m/flow.pt', 't2_ae/8_set_rk8/ae.pt', 'body_cache_v1')):
    p = subprocess.run([sys.executable, '-u', 'code/elf_body_gen.py', 'elf_body', 'ck'], env=dict(os.environ, REPO=R, ARM='30m', CKPT=ck, AE=ae, CACHE=cache, CODES='codes_t2u' if cache == 'body_units_v1' else 'codes_t2', TAG=tag, PYTHONWARNINGS='ignore'))
    log('elf', tag, 'exit', p.returncode)
    f = 'elf_body/gen_%s.npz' % tag
    if os.path.exists(f): HfApi().upload_file(path_or_fileobj=f, path_in_repo='elf_body/gen_%s.npz' % tag, repo_id=R, repo_type='dataset', commit_message='C2 elf ' + tag)
log('done')
