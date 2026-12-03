"""Companion to body_cache_v1 for the Skeleton Recall loss (Kirchhoff et al., ECCV 2024): per scan one uint16 map holding,
on each voxel of a leaf's tubed skeleton, that leaf's index (else NONE). Only leaves that are one 26-connected piece in
that scan's truth get a skeleton, so structures cut by the field of view and naturally scattered classes are left out.
The skeleton (skimage 3D thinning) is tubed by one voxel as in the paper and kept inside the leaf, so the leaves' skeletons
never overlap and one map holds them all.
usage: body_skel.py <body_cache_v1 dir> <out dir> [workers] [json with scan ids to do first: {"train": [...], ...}]"""
import os, sys, json, numpy as np
from multiprocessing import Pool
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
import cc3d

def one(args):
    cdir, out, c = args; f = os.path.join(out, c + '.npz')
    if os.path.exists(f): return c, None
    I = json.load(open(os.path.join(cdir, 'index.json'))); NT = len(I['target_leaves']); NONE = I['none']
    lot = np.full(NT + 1, -1, np.int64)
    for k, l in enumerate(I['leaves']): lot[l] = k
    n = np.load(os.path.join(cdir, c + '.npz'))['nodes']; tl = np.where(n != NONE, lot[np.minimum(n, NT).astype(np.int64)], -1)
    sk = np.full(n.shape, NONE, np.uint16); used = 0
    for k, bb in enumerate(ndi.find_objects(tl + 1)):                                     # entry k = label k+1 = leaf k
        if bb is None: continue
        m = tl[bb] == k
        if m.sum() < 10 or cc3d.connected_components(m, connectivity=26, return_N=True)[1] != 1: continue
        s = ndi.binary_dilation(skeletonize(m), np.ones((3, 3, 3), bool)) & m; sk[bb][s] = k; used += 1
    np.savez_compressed(f + '.tmp.npz', skel=sk); os.replace(f + '.tmp.npz', f); return c, used

if __name__ == '__main__':
    cdir, out = sys.argv[1], sys.argv[2]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 10; os.makedirs(out, exist_ok=True)
    scans = sorted(json.load(open(os.path.join(cdir, 'index.json')))['scans'])
    if len(sys.argv) > 4:
        first = [c for v in json.load(open(sys.argv[4])).values() if isinstance(v, list) for c in v]; scans = first + [c for c in scans if c not in set(first)]
    with Pool(W) as p:
        for i, (c, u) in enumerate(p.imap_unordered(one, [(cdir, out, c) for c in scans])):
            if i % 50 == 0: print(i, c, u, flush=True)
    print('done', len(scans))
