"""T1 follow-up: what the extra pieces and holes of a reconstruction are. Per leaf and scan, every 26-connected piece of
the reconstruction is a stray island (touches no truth voxel of that leaf) or part of the structure; for islands: size and
distance from the true structure. Every truth piece covered by two or more reconstruction pieces is a split. Every enclosed
cavity of the reconstruction that does not meet a truth cavity is an extra hole (size). Sizes are also given relative to
the structure's volume, so no size threshold is set by hand.
usage: t1_islands.py <data dir> <arm> <n val scans>   (writes <data dir>/t1_islands_<arm>.json)"""
import os, sys, json, time, numpy as np   # torch only in main(): pool workers re-import this file on Windows
from multiprocessing import Pool
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
K26 = np.ones((3, 3, 3))

def cavities(m):
    m = np.pad(m, 1); bg, nb = ndi.label(~m); edge = np.unique(np.r_[bg[0].ravel(), bg[-1].ravel(), bg[:, 0].ravel(), bg[:, -1].ravel(), bg[:, :, 0].ravel(), bg[:, :, -1].ravel()])
    keep = np.setdiff1d(np.arange(1, nb + 1), edge); return np.isin(bg, keep)[1:-1, 1:-1, 1:-1], bg[1:-1, 1:-1, 1:-1], keep

def leaf(job):
    t, p, mm = job; v = mm ** 3 / 1000; R = dict(vol_ml=float(t.sum() * v))
    lp, npc = ndi.label(p, K26); lt, ntc = ndi.label(t, K26); R['pieces_t'], R['pieces_p'] = int(ntc), int(npc)
    if npc:
        sz = ndi.sum(p, lp, np.arange(1, npc + 1)); hit = ndi.maximum(t, lp, np.arange(1, npc + 1)) > 0
        isl = np.flatnonzero(~hit) + 1
        if len(isl):
            dist = ndi.distance_transform_edt(~t, sampling=mm) if t.any() else None
            R['islands'] = [[float(sz[i - 1] * v), float(ndi.minimum(dist, lp, i)) if dist is not None else None] for i in isl]
        else: R['islands'] = []
        R['pred_ml'] = float(p.sum() * v)
    else: R['islands'] = []; R['pred_ml'] = 0.0
    splits = 0
    for j in range(1, ntc + 1):                                                            # truth pieces covered by >= 2 recon pieces
        ids = np.unique(lp[(lt == j) & p]); splits += len(ids) >= 2
    R['splits'] = splits
    ct, _, _ = cavities(t); cp, bgp, kp = cavities(p)
    R['holes'] = [float(s * v) for k, s in zip(kp, ndi.sum(cp, bgp, kp)) if not (ct & (bgp == k)).any()]
    return R

def main():
    import torch
    from body_ae import BodyAE, reconstruct
    D, arm, NV = sys.argv[1], sys.argv[2], int(sys.argv[3]); dev = 'cuda'; amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    I = json.load(open(os.path.join(os.environ.get('CACHE_DIR', os.path.join(D, 'body_cache_v1')), 'index.json'))); sp = json.load(open(os.path.join(os.environ.get('AE_ROOT', os.path.join(D, 't1_ae')), 'split.json')))
    NT = len(I['target_leaves']); NL = len(I['leaves']); NONE = I['none']; mm = I['mm']
    lot = np.full(NT + 1, -1, np.int64)
    for k, l in enumerate(I['leaves']): lot[l] = k
    ck = torch.load(os.path.join(os.environ.get('AE_ROOT', os.path.join(D, 't1_ae')), arm, 'ae.pt'), map_location='cpu', weights_only=False)
    ae = BodyAE(NT, ck['nout'], C=ck['C'], d=ck.get('d', 256), depth=ck.get('depth', 8), curve=ck.get('curve', False)).to(dev); ae.load_state_dict(ck['state_dict']); ae.eval(); lo = np.arange(NL) if ck['form'] == 'set' else lot[:NT]
    rows = []; pool = Pool(int(os.environ.get('WORKERS', 10))); t0 = time.time()
    for c in sp['val'][:: max(1, len(sp['val']) // NV)][:NV]:
        n = np.load(os.path.join(os.environ.get('CACHE_DIR', os.path.join(D, 'body_cache_v1')), c + '.npz'))['nodes']; tl = np.where(n != NONE, lot[np.minimum(n, NT).astype(np.int64)], -1); M = tl >= 0
        pl = np.where(M, lo[reconstruct(ae, n, NT, NONE, dev=dev, amp=amp)[1].astype(np.int64)], -2); jobs = []
        for k in np.flatnonzero(np.bincount(tl[M], minlength=NL) >= 10):
            T = tl == k; Pk = pl == k
            bb = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in ndi.find_objects((T | Pk).astype(np.uint8))[0])
            jobs.append((T[bb], Pk[bb], mm)); rows.append(dict(scan=c, leaf=I['leaf_names'][k]))
        for r, res in zip(rows[len(rows) - len(jobs):], pool.map(leaf, jobs)): r.update(res)
        print(c, len(rows), '%.0fs' % (time.time() - t0), flush=True)
    json.dump(rows, open(os.path.join(D, 't1_islands_%s.json' % arm), 'w'))

if __name__ == '__main__': main()
