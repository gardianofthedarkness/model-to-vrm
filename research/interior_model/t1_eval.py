"""T1 follow-up (plan v8 14.22): per-structure quality of a trained body autoencoder, beyond the mean Dice.
For every leaf in every scan: Dice, surface agreement (share of boundary within one grid step, 95th-percentile surface
distance), topology (pieces b0, tunnels b1, cavities b2 of the truth and of the reconstruction) and the structure's
size, thickness (largest inscribed diameter) and how many training scans hold it. Run on the validation scans and on
the training scans: a leaf that fails on both is a capacity / resolution limit, one that fails only on validation is
too rare to generalise. Also the Dice after each clean-up candidate (largest piece, filled cavities, both) so the
clean-up can be chosen per leaf on validation data. Inputs: a local copy of body_cache_v1 and t1_ae/<arm>/ae.pt.
usage: t1_eval.py <data dir> <arm> [<arm> ...]   (writes <data dir>/t1_eval.json; env WORKERS, NTRAIN_EVAL, SPLITS, SHARD i/n, OUTNAME,
PRED=1: read the saved validation reconstructions instead of running the model, CPU only)"""
import os, sys, json, time, numpy as np   # torch only in main(): pool workers re-import this file on Windows
from multiprocessing import Pool
from scipy import ndimage as ndi
from skimage.measure import euler_number
import cc3d, edt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def topo(m):
    """Betti numbers of a binary volume: b0 pieces (26-connected), b2 enclosed cavities (6-connected background not
    reaching the border), b1 = b0 + b2 - Euler characteristic"""
    if not m.any(): return (0, 0, 0)
    m = np.pad(m, 1); b0 = cc3d.connected_components(m, connectivity=26, return_N=True)[1]
    bg, nb = cc3d.connected_components(~m, connectivity=6, return_N=True); b2 = nb - len(np.unique(np.r_[bg[0].ravel(), bg[-1].ravel(), bg[:, 0].ravel(), bg[:, -1].ravel(), bg[:, :, 0].ravel(), bg[:, :, -1].ravel()]))
    chi = euler_number(m, connectivity=3); return (int(b0), int(b0 + b2 - chi), int(b2))

def border(m): return m & ~ndi.binary_erosion(m)

def surface(t, p, mm):
    """share of each boundary within one grid step of the other (normalised surface Dice) and the 95th-percentile
    symmetric surface distance in mm"""
    if not p.any(): return 0.0, None
    bt, bp = border(t), border(p); an = (mm, mm, mm)
    dt = edt.edt(~bt, anisotropy=an, black_border=False); dp = edt.edt(~bp, anisotropy=an, black_border=False)
    a, b = dp[bt], dt[bp]; return float(((a <= mm).sum() + (b <= mm).sum()) / (len(a) + len(b))), float(np.percentile(np.r_[a, b], 95))

def cleanups(p):
    """post-processing candidates (nnU-Net style; which one a leaf gets is chosen on validation data): keep the largest
    piece, fill enclosed cavities, both"""
    if not p.any(): return dict(lcc=p, fill=p, lcc_fill=p)
    lab = cc3d.connected_components(p, connectivity=26); cnt = np.bincount(lab.ravel()); cnt[0] = 0; lcc = lab == cnt.argmax()
    fill = ndi.binary_fill_holes(p); return dict(lcc=lcc, fill=fill, lcc_fill=ndi.binary_fill_holes(lcc))

def leaf_metrics(job):
    t_, ps, mm = job; dice = lambda p: float(2 * (t_ & p).sum() / (t_.sum() + p.sum()))
    R = dict(vol_ml=float(t_.sum() * mm ** 3 / 1000), thick_mm=float(2 * edt.edt(t_, black_border=True).max() * mm), topo_t=topo(t_))
    for a, p_ in ps.items():
        nsd, hd95 = surface(t_, p_, mm)
        R[a] = dict(dice=dice(p_), nsd=nsd, hd95=hd95, topo_p=topo(p_), post={k: dice(v) for k, v in cleanups(p_).items()})
    return R

def predictor(root, arm, NT, NL, lot, NONE):
    """leaf per voxel for a scan from one arm: the saved validation reconstruction (env PRED=1, no torch / GPU needed)
    or the model itself on the GPU"""
    if os.environ.get('PRED'):
        form = json.load(open(os.path.join(root, arm, 'result.json')))['form']; lo = np.arange(NL) if form == 'set' else lot[:NT]
        return lambda c, n: lo[np.load(os.path.join(root, arm, 'pred_val', c + '.npz'))['pred'].astype(np.int64)]
    import torch
    from body_ae import BodyAE, reconstruct
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    ck = torch.load(os.path.join(root, arm, 'ae.pt'), map_location='cpu', weights_only=False)
    ae = BodyAE(NT, ck['nout'], C=ck['C'], d=ck.get('d', 256), depth=ck.get('depth', 8), curve=ck.get('curve', False), P=ck.get('P', 8), nref=ck.get('nref', 1)).to('cuda'); ae.load_state_dict(ck['state_dict']); ae.eval()
    lo = np.arange(NL) if ck['form'] == 'set' else lot[:NT]
    return lambda c, n: lo[reconstruct(ae, n, NT, NONE, dev='cuda', amp=amp)[1].astype(np.int64)]

def main():
    D = sys.argv[1]; arms = sys.argv[2:]
    I = json.load(open(os.path.join(os.environ.get('CACHE_DIR', os.path.join(D, 'body_cache_v1')), 'index.json'))); sp = json.load(open(os.path.join(os.environ.get('AE_ROOT', os.path.join(D, 't1_ae')), 'split.json')))
    NT = len(I['target_leaves']); NL = len(I['leaves']); NONE = I['none']; mm = I['mm']
    lot = np.full(NT + 1, -1, np.int64)
    for k, l in enumerate(I['leaves']): lot[l] = k
    P, names = I['parent'], I['target_names']
    def family(t):                                                                   # ancestor two levels below the root
        ch = [t]
        while P[ch[-1]] is not None: ch.append(P[ch[-1]])
        return names[ch[-3]] if len(ch) >= 3 else names[ch[0]]
    fam = [family(l) for l in I['leaves']]
    Z = lambda c: np.load(os.path.join(os.environ.get('CACHE_DIR', os.path.join(D, 'body_cache_v1')), c + '.npz'))['nodes']
    freq = np.zeros(NL, int)
    for c in sp['train']:
        n = Z(c); t = np.where(n == NONE, -1, lot[np.minimum(n, NT).astype(np.int64)]); cnt = np.bincount(t[t >= 0], minlength=NL); freq += cnt >= 10
    rare = freq <= np.percentile(freq[freq > 0], 25)                                 # leaves in the rarest quarter
    hold = [c for c in sp['train'] if np.isin(lot[np.minimum(np.unique(Z(c)), NT).astype(np.int64)], np.flatnonzero(rare)).any()]
    NTE = int(os.environ.get('NTRAIN_EVAL', 40)); rest = [c for c in sp['train'] if c not in hold]
    tr = (hold + rest[:: max(1, len(rest) // max(1, NTE - len(hold)))])[:NTE]
    print('train scans evaluated', len(tr), 'holding rare leaves', len(hold), flush=True)
    AE = {arm: predictor(os.environ.get('AE_ROOT', os.path.join(D, 't1_ae')), arm, NT, NL, lot, NONE) for arm in arms}
    rows = []; t0 = time.time(); pool = Pool(int(os.environ.get('WORKERS', 10)))
    SPL = os.environ.get('SPLITS', 'val,train').split(','); sh, ns = map(int, os.environ.get('SHARD', '0/1').split('/'))   # e.g. SPLITS=train SHARD=1/3
    for split, scans in ((s_, l_[sh::ns]) for s_, l_ in (('val', sp['val']), ('train', tr)) if s_ in SPL):
        for c in scans:
            n = Z(c); tl = np.where(n != NONE, lot[np.minimum(n, NT).astype(np.int64)], -1).astype(np.int16); M = tl >= 0
            PL = {a: np.where(M, f(c, n), -2).astype(np.int16) for a, f in AE.items()}
            new = []
            def gen():                                                               # crops made one at a time as workers ask (all at once ran out of memory)
                for k in np.flatnonzero(np.bincount(tl[M], minlength=NL) >= 10):
                    T = tl == k; U_ = T.copy()
                    for p in PL.values(): U_ |= p == k
                    bb = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in ndi.find_objects(U_.astype(np.uint8))[0])
                    new.append(dict(scan=c, split=split, leaf=I['leaf_names'][k], fam=fam[k], freq=int(freq[k])))
                    yield (T[bb], {a: p[bb] == k for a, p in PL.items()}, mm)
            res = list(pool.imap(leaf_metrics, gen()))
            for r, x in zip(new, res): r.update(x)
            rows += new
            print('%s %s %d rows %.0fs' % (split, c, len(rows), time.time() - t0), flush=True)
            json.dump(rows, open(os.path.join(D, os.environ.get('OUTNAME', 't1_eval.json')), 'w'))                       # after every scan: a crash keeps what is done
    json.dump(rows, open(os.path.join(D, os.environ.get('OUTNAME', 't1_eval.json')), 'w'))

if __name__ == '__main__': main()
