"""Is the confetti made by decoding? One validation window decoded by the units autoencoder (t2u_ae) from five sets of
codes, scored against the truth the same way (unit Dice, pieces per unit, stray share), before and after the
labeller's sub-token piece rule:
  true       the scan's own codes (the autoencoder's ceiling)
  noise σ    true codes + Gaussian noise of σ x each channel's spread over the training scans, inside the window
  blend w    (1-w) x true + w x another validation scan's codes, the two aligned at their window centres (what an
             'average of bodies' prediction looks like in code space)
  generated  the 30M covers model's sampled codes for this window (c3_flow/30m_c50/samples.npz)
Writes <out>/decode_check.json and <out>/vol_<version>.bin (unit map of the window at 4 mm, uint8, gzip) for the page.
args: <units cache dir> <codes dir> <ae.pt> <samples.npz> <stats.json> <out dir> [scan|region] [other scan|region]"""
import os, sys, json, gzip, numpy as np, torch, cc3d
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'jobs'))
from body_ae import BodyAE, decode_grid
from t3_encode_job import group, ungroup_into

cdir, kdir, aef, smp, stf, out = sys.argv[1:7]; KEY = sys.argv[7] if len(sys.argv) > 7 else 's0045|pelvis'; OTHER = sys.argv[8] if len(sys.argv) > 8 else 's0095|pelvis'
os.makedirs(out, exist_ok=True)
I = json.load(open(os.path.join(cdir, 'index.json'))); NONE = I['none']; names = I['leaf_names']; OUTU = names.index('outside'); NU = len(names)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; AMP = torch.float16
ck = torch.load(aef, map_location=dev, weights_only=False)
ae = BodyAE(ck['NT'], ck['nout'], C=ck['C'], P=ck['P'], d=ck['d'], depth=ck['depth'], curve=ck['curve'], nref=ck.get('nref', 1)).to(dev); ae.load_state_dict(ck['state_dict']); ae.eval()
S = np.load(smp); st = json.load(open(stf)); SD = np.array(st['std'], np.float32)
VOX_ML = 0.008; TOK = 16 ** 3 / 1000.0                                                     # 2 mm voxel, 16 mm token (ml)

c, r = KEY.split('|'); c2, r2 = OTHER.split('|')
zu = np.load(os.path.join(cdir, c + '.npz')); grid = np.load(os.path.join(kdir, c + '.npz'))['grid'].astype(np.float32)
grid2 = np.load(os.path.join(kdir, c2 + '.npz'))['grid'].astype(np.float32)
sm = S[KEY].astype(np.float32); idx = sm[:, :3].astype(np.int64); zs = sm[:, 3:]
sm2 = S[OTHER].astype(np.float32); idx2 = sm2[:, :3].astype(np.int64)
lo = idx.min(0); hi = idx.max(0) + 1; box = tuple(slice(2 * a, 2 * b) for a, b in zip(lo, hi)); vbox = tuple(slice(8 * a, 8 * b) for a, b in zip(lo, hi))
w = np.zeros(zu['nodes'][vbox].shape, bool)
for q in idx - lo: w[q[0] * 8:(q[0] + 1) * 8, q[1] * 8:(q[1] + 1) * 8, q[2] * 8:(q[2] + 1) * 8] = True
tn = zu['nodes'][vbox].astype(np.int64); tg = np.where(tn == NONE, -1, tn - 1)

def small_rule(u):
    T = TOK / VOX_ML; body = (u >= 0) & (u != OUTU)
    lab, n = cc3d.connected_components(np.where(body, u + 1, 0), connectivity=26, return_N=True); lab = lab.astype(np.int64)
    size = np.bincount(lab.ravel(), minlength=n + 1); sm_ = size < T; sm_[0] = False; a = sm_[lab]
    if not a.any(): return u
    ring = ndi.binary_dilation(a, np.ones((3, 3, 3), bool)) & ~a; pl = ndi.maximum_filter(np.where(a, lab, 0), 3)[ring]; ul = u[ring]
    ok = (pl > 0) & (ul >= 0) & (ul != OUTU); h = np.bincount(pl[ok] * NU + ul[ok], minlength=(n + 1) * NU).reshape(n + 1, NU)
    best = h.argmax(1); take = h[np.arange(n + 1), best] * 2 > h.sum(1); u = u.copy(); m = a & take[lab]; u[m] = best[lab[m]]; return u

def score(pred):
    m = w & (tg >= 0) & (tg != OUTU); dice = []; pcs = {}; tot = 0; stray = 0
    for k in np.unique(tg[m]):
        t = (tg == k) & m; p = (pred == k) & w
        if t.sum() >= 10: dice.append(2 * (t & p).sum() / (t.sum() + p.sum()))
    for k in np.unique(pred[w & (pred >= 0)]):
        if k == OUTU: continue
        p = (pred == k) & w; lab, n = cc3d.connected_components(p, connectivity=26, return_N=True)
        if n: big = np.bincount(lab.ravel())[1:].max(); pcs[names[k]] = int(n); tot += p.sum(); stray += p.sum() - big
    return dict(dice=round(float(np.mean(dice)), 4), pieces_total=int(sum(pcs.values())), stray=round(float(stray / max(tot, 1)), 4),
                top=dict(sorted(pcs.items(), key=lambda x: -x[1])[:6]))

def dec(g): return decode_grid(ae, torch.tensor(g[(slice(None),) + box]), dev=dev, amp=AMP).astype(np.int64)
true_tok = group(grid, idx); rng = np.random.default_rng(0); V = {}
V['true'] = grid
SDt = SD.ravel() if SD.size == 64 else np.repeat(SD.ravel(), 8)                            # per token value (channel-major, 8 sub-cells each)
for s in (0.1, 0.4):
    g = grid.copy(); ungroup_into(g, idx, true_tok + rng.standard_normal(true_tok.shape).astype(np.float32) * s * SDt); V['noise %.1f' % s] = g
c_off = np.round(idx2.mean(0) - idx.mean(0)).astype(np.int64)                                # align the other window's centre onto this one
oi = idx + c_off; okk = np.all((oi >= 0) & (oi < np.array(grid2.shape[1:]) // 2), 1)
other_tok = true_tok.copy(); other_tok[okk] = group(grid2, oi[okk])
for b in (0.25, 0.5):
    g = grid.copy(); ungroup_into(g, idx, (1 - b) * true_tok + b * other_tok); V['blend %.2f' % b] = g
g = grid.copy(); ungroup_into(g, idx, zs); V['generated'] = g

R = dict(window=KEY, other=OTHER, tokens=int(len(idx)), aligned_share=round(float(okk.mean()), 3), truth=score(tg), versions={})
def save(name, u):
    v = np.where(w, u, -1)[::2, ::2, ::2]; v = np.where(v < 0, 255, v).astype(np.uint8)
    open(os.path.join(out, 'vol_%s.bin' % name.replace(' ', '_').replace('.', '')), 'wb').write(gzip.compress(v.tobytes()))
    return list(v.shape)
R['shape4'] = save('truth', tg)
for name, g in V.items():
    u = dec(g); u2 = small_rule(np.where(w, u, -1))
    R['versions'][name] = dict(raw=score(u), rule=score(u2)); save(name, u2)
    print(name, R['versions'][name]['raw']['dice'], R['versions'][name]['raw']['pieces_total'], '| rule', R['versions'][name]['rule']['pieces_total'], flush=True)
R['units'] = names
json.dump(R, open(os.path.join(out, 'decode_check.json'), 'w'), indent=1); print('truth pieces', R['truth']['pieces_total'])
