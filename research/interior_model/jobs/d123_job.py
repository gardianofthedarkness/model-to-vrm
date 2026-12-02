# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "scipy", "nibabel"]
# ///
"""D1 + D2 + D3 inputs of plan v8 14.20, CPU only, one pass over every TotalSegmentator scan:
  D1  MuscleMap merged into labels_v2t (musclemap_merge.py; parents measured over all MuscleMap scans first)
  D2  metal and its streaks -> unknown (255), except bone labels (data/bone_values.json, from bone_labels.py), whose
      identity stays as in the head stage. v2 (plan v8 14.22): these CTs are resampled, so metal is not a flat ceiling:
      the scanner ceiling is its own peak in the pooled brightness histogram of all scans, above a valley that parts it
      from bone; metal = blocks brighter than the valley that reach the peak (metal_artifacts.ceiling_metal). Streaks:
      on slices holding metal, voxels outside their label's central 99 % brightness range (from the first D1 run's
      label_hu.json) joined in-plane to the metal, widened one voxel in-plane (the head rule's interpolation across slices fails over the 120-160
      slices a hip prosthesis spans)
  D3  inputs for the label tree: label statistics (volume, presence, contact, co-occurrence; as label_stats.py) on all
      scans, and CT brightness per label (as label_hu_job.py) on adults
Uploads to the private repo: labels_v3/<case>.npz (uint16; 255 unknown; new MuscleMap names 256+), labels_v3/label_ids_v2.json,
labels_v3/notes.json (per scan: MuscleMap taken, slice range, flagged names, metal), labels_v3/musclemap_parents.json,
label_tree_v3/label_stats.json, label_hu_v3/label_hu.json.
env: COMMIT, PAR, LIMIT (smoke: first n MuscleMap scans + n others), OUT (default labels_v3). args: <repo>"""
import os, sys, json, time, zipfile, csv, urllib.request, numpy as np
from concurrent.futures import ProcessPoolExecutor
t0 = time.time()
def log(*a): print('D123 %5.0fs' % (time.time() - t0), *a, flush=True)
EDGES = np.arange(-1000, 2001, 10); NB = len(EDGES) - 1
MM_DIRS = ('musclemap_smoke', 'musclemap_e2_200', 'musclemap_rest')
G = {}

def _init(cfg):
    sys.path.insert(0, 'code'); G.update(cfg)
    if cfg.get('zp'): G['Z'] = zipfile.ZipFile(cfg['zp'])

def zrange(c, L):
    if G['mm'][c].startswith('musclemap_smoke'): return [0, int(L.shape[2])]    # the smoke run saw the whole scan
    zs = np.where(np.isin(L, G['zcrop_ids']).any((0, 1)))[0]                     # musclemap_job.py's ZCROP rule
    return [int(zs[0]), int(zs[-1]) + 1] if len(zs) else [0, 0]

def crop_ct(c, L):
    import nibabel as nib
    m = json.load(open(os.path.join(G['snap'], 'codes_v1', c + '.json'))); lo = np.array(m['crop_lo']); hi = lo + np.array(m['crop_shape'])
    p = 'tmp/%s.nii.gz' % c; open(p, 'wb').write(G['Z'].read(G['pre'][c] + 'ct.nii.gz'))
    CT = np.asanyarray(nib.load(p).dataobj).astype(np.float32); os.remove(p)
    pad = [(0, max(0, h - n)) for h, n in zip(hi, CT.shape)]
    if any(q[1] for q in pad): CT = np.pad(CT, pad, constant_values=-1024)
    CT = CT[tuple(slice(x, y) for x, y in zip(lo, hi))]; assert CT.shape == L.shape, (CT.shape, L.shape); return CT

E2 = np.arange(-1000, 8011, 10)
def ct_hist(c):
    """brightness histogram of the scan (top bin = overflow) and of its bone voxels, and the scan's maximum"""
    try:
        L = np.load(os.path.join(G['snap'], 'labels_v2t', c + '.npz'))['labels']; CT = crop_ct(c, L)
        x = np.clip(CT, E2[0], E2[-1] - 1)
        return c, (np.histogram(x, E2)[0], np.histogram(x[np.isin(L, G['bone'])], E2)[0], float(CT.max()))
    except Exception as e: return c, 'failed: %s %s' % (type(e).__name__, str(e)[:200])

def count(c):
    from musclemap_merge import overlap
    try:
        L = np.load(os.path.join(G['snap'], 'labels_v2t', c + '.npz'))['labels']; M = np.load(os.path.join(G['snap'], G['mm'][c]))['labels']
        assert M.shape == L.shape, (M.shape, L.shape)
        z0, z1 = zrange(c, L); M = M.copy(); M[:, :, :z0] = 0; M[:, :, z1:] = 0
        for n in G['flag_names'].get(c, ()):                                          # E3-flagged: not evidence for a parent
            for v in G['name_values'][n]: M[M == v] = 0
        return c, overlap(L, M, G['values'], 256)
    except Exception as e: return c, 'failed: %s %s' % (type(e).__name__, str(e)[:200])

def one(c):
    from musclemap_merge import merge
    from metal_artifacts import ceiling_metal
    from scipy import ndimage as ndi
    try:
        L = np.load(os.path.join(G['snap'], 'labels_v2t', c + '.npz'))['labels']; note = {}
        CT = crop_ct(c, L)
        if c in G['mm']:
            M = np.load(os.path.join(G['snap'], G['mm'][c]))['labels']; z = zrange(c, L)
            out, taken = merge(L, M, G['classes'], G['parents'], set(G['flag_names'].get(c, ())), z)
            note.update(musclemap=taken, mm_z=z, mm_flagged=sorted(G['flag_names'].get(c, ())))
        else: out = L.astype(np.uint16)
        body = (L != 0) & (L != 255)
        metal = ceiling_metal(CT, G['valley'], G['ceiling']); info = dict(scan_max_hu=round(float(CT.max()), 1), metal_ml=round(float(metal.sum()) * 3.375e-3, 1))
        art = metal.copy()
        if metal.any():
            sl = metal.any((0, 1)); Lo = out.astype(np.int64)
            odd = body & ((CT < G['hu_lo'][Lo]) | (CT > G['hu_hi'][Lo])) & sl[None, None, :]
            info.update(slices=int(sl.sum()), odd_share_metal_slices=round(float(odd.sum()) / max(1, int(body[:, :, sl].sum())), 4))
            lab, _ = ndi.label(metal | odd, structure=np.dstack([np.zeros((3, 3)), np.ones((3, 3)), np.zeros((3, 3))]).astype(bool))   # in-plane only
            keep = np.unique(lab[metal]); near = np.isin(lab, keep[keep > 0])                # odd voxels joined in-plane to the metal (v3: all odd voxels of metal slices took up to 11 L on contrast scans)
            art = ndi.binary_dilation(near, structure=np.ones((3, 3, 1), bool)) & (body | metal)
            info['artifact_voxels'] = int(art.sum())
        if art.any():
            hit = art & ~np.isin(out, G['bone']); out[hit] = 255; info['unknown_ml'] = round(float(hit.sum()) * 3.375e-3, 1)
        note['metal'] = info
        np.savez_compressed(os.path.join(G['out'], c + '.npz'), labels=out)
        NV = G['nv']; L64 = out.astype(np.int64)
        vol = np.bincount(L64.ravel(), minlength=NV)
        pairs = np.zeros(NV * NV, np.int64)
        for ax in range(3):
            a = np.moveaxis(L64, ax, 0); u, v = a[:-1].ravel(), a[1:].ravel(); k = u != v
            pairs += np.bincount(np.minimum(u[k], v[k]) * NV + np.maximum(u[k], v[k]), minlength=NV * NV)
        hu, med = None, None
        if c in G['adult']:
            b = np.clip(np.digitize(CT, EDGES) - 1, 0, NB - 1)
            hu = np.bincount((L64 * NB + b).ravel(), minlength=NV * NB).reshape(NV, NB)
            med = {int(v): float(np.median(CT[out == v])) for v in np.nonzero(vol)[0] if v != 255}
        return c, note, vol, pairs, hu, med
    except Exception as e: return c, 'failed: %s %s' % (type(e).__name__, str(e)[:300]), None, None, None, None

if __name__ == '__main__':
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    api = HfApi(); repo = sys.argv[1]; C = os.environ['COMMIT']; OUT = os.environ.get('OUT', 'labels_v3'); PAR = int(os.environ.get('PAR', str(os.cpu_count() or 2)))
    LIMIT = int(os.environ.get('LIMIT', '0'))
    os.makedirs('code/data', exist_ok=True); os.makedirs('tmp', exist_ok=True); os.makedirs(OUT, exist_ok=True)
    raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C
    for f in ('musclemap_merge.py', 'metal_artifacts.py', 'data/bone_values.json'): urllib.request.urlretrieve(raw + f, 'code/' + f)
    sys.path.insert(0, 'code'); from musclemap_merge import parents, ids_v3, mm_name, MM_BONES
    files = api.list_repo_files(repo, repo_type='dataset')
    mm = {}
    for d in MM_DIRS:
        for f in files:
            if f.startswith(d + '/') and f.endswith('.npz'): mm[f.rsplit('/', 1)[-1][:-4]] = f
    allc = sorted(f[len('labels_v2t/'):-4] for f in files if f.startswith('labels_v2t/') and f.endswith('.npz'))
    if LIMIT: allc = sorted([c for c in allc if c in mm][:LIMIT] + [c for c in allc if c not in mm][:LIMIT])
    mm = {c: p for c, p in mm.items() if c in allc}
    log(len(allc), 'scans;', len(mm), 'with MuscleMap; processes', PAR)
    snap = snapshot_download(repo, repo_type='dataset', max_workers=16, allow_patterns=['labels_v2t/%s.npz' % c for c in allc] + ['codes_v1/%s.json' % c for c in allc] +
                             [mm[c] for c in mm] + ['labels_v2t/label_ids_v2.json', 'musclemap_classes.json', 'e3_v7/e3.json'])
    J = json.load(open(os.path.join(snap, 'labels_v2t', 'label_ids_v2.json'))); ids = J['ids']
    classes = [c for c in json.load(open(os.path.join(snap, 'musclemap_classes.json')))['labels'] if c['anatomy'] not in MM_BONES]
    values = sorted(c['value'] for c in classes); name_values = {}
    for c in classes: name_values.setdefault(mm_name(c), []).append(c['value'])
    key = {'%s|%s' % (c['anatomy'], c['side']): mm_name(c) for c in classes}
    flag_names = {c: sorted({key[k] for k in d if k in key}) for c, d in json.load(open(os.path.join(snap, 'e3_v7', 'e3.json')))['flags'].items()}
    zc = [v for k, v in ids.items() if k.startswith(('vertebrae_L', 'vertebrae_S', 'sacrum', 'hip_', 'femur', 'patella', 'tibia', 'fibula', 'tarsal', 'metatarsal', 'phalanges_feet'))]
    v3 = ids_v3(ids, classes); NV = max(v3.values()) + 1
    meta = {m['image_id']: m for m in csv.DictReader(open(hf_hub_download(repo, 'census/meta.csv', repo_type='dataset'), encoding='utf-8-sig'), delimiter=';')}
    adult = {c for c in allc if c in meta and not (meta[c].get('age') and float(meta[c]['age']) < 18)}
    zp = os.path.abspath(hf_hub_download(repo, 'raw/Totalsegmentator_dataset_v201.zip', repo_type='dataset', local_dir='.'))
    pre = {n[:-len('ct.nii.gz')].rstrip('/').rsplit('/', 1)[-1]: n[:-len('ct.nii.gz')] for n in zipfile.ZipFile(zp).namelist() if n.endswith('/ct.nii.gz')}
    bone = json.load(open('code/data/bone_values.json'))['values']
    cfg = dict(snap=snap, mm=mm, values=values, classes=classes, name_values=name_values, flag_names=flag_names, zcrop_ids=zc, zp=zp, pre=pre, bone=bone)
    # pass 1: parents over all MuscleMap scans; brightness over all scans (metal rule)
    S = np.zeros((len(values), 256), np.int64); bad = {}; Hall = np.zeros(len(E2) - 1); Hb = Hall.copy(); mx = []
    with ProcessPoolExecutor(PAR, initializer=_init, initargs=(cfg,)) as ex:
        for c, r in ex.map(count, sorted(mm), chunksize=4):
            if isinstance(r, str): bad[c] = r; log('count failed', c, r)
            else: S += r
        for c, r in ex.map(ct_hist, [c for c in allc if c in pre], chunksize=2):
            if isinstance(r, str): bad[c] = r; log('hist failed', c, r)
            else: Hall += r[0]; Hb += r[1]; mx.append(r[2])
    cen = (E2[:-1] + E2[1:]) / 2; Hall[-1] = 0                                             # overflow bin left out
    bmed = cen[np.searchsorted(np.cumsum(Hb) / Hb.sum(), 0.5)]; mmed = float(np.median(mx))
    # the ceiling peak: above the bone median, the bin that rises most over the lowest count before it (bone's tail
    # falls to a valley, the ceiling peak rises out of it); the valley is that lowest count
    i0 = int(np.searchsorted(cen, bmed)); low = np.minimum.accumulate(np.maximum(Hall[i0:], 0.5))
    ci = i0 + int(np.argmax(Hall[i0:] / low)); vi = i0 + int(np.argmin(Hall[i0:ci + 1]))
    valley, ceiling = float(E2[vi]), float(E2[ci])
    log('metal rule: bone median %.0f, median scan max %.0f -> valley %.0f HU, ceiling peak %.0f HU' % (bmed, mmed, valley, ceiling))
    hu1 = json.load(open(hf_hub_download(repo, 'label_hu_v3/label_hu.json', repo_type='dataset')))           # first D1 run
    P = parents(S, classes, values, ids)
    json.dump(P, open(os.path.join(OUT, 'musclemap_parents.json'), 'w'), indent=1)
    log('parents:', json.dumps({n: (p.get('parent_name') or p['how'], p['share']) for n, p in sorted(P.items())}))
    # pass 2: merge, metal, statistics
    lo = np.full(NV, -np.inf); hi = np.full(NV, np.inf); e1 = np.array(hu1['edges'], float)
    for k, h in hu1['hist'].items():
        h = np.array(h, float); cdf = np.cumsum(h) / h.sum()
        lo[int(k)] = e1[np.searchsorted(cdf, 0.005)]; hi[int(k)] = e1[min(len(e1) - 1, np.searchsorted(cdf, 0.995) + 1)]
    cfg.update(out=OUT, parents=P, nv=NV, adult=adult, valley=valley, ceiling=ceiling, hu_lo=lo, hu_hi=hi)
    log('inputs ready; NV', NV)
    N = {}; failed = dict(bad); vol = np.zeros(NV); present = np.zeros(NV); contact = np.zeros(NV * NV); co = np.zeros((NV, NV))
    H = np.zeros((NV, NB), np.int64); meds = {}
    with ProcessPoolExecutor(PAR, initializer=_init, initargs=(cfg,)) as ex:
        for k, (c, note, v, pr, hu, med) in enumerate(ex.map(one, [c for c in allc if c in pre]), 1):
            if isinstance(note, str): failed[c] = note; log('failed', c, note); continue
            N[c] = note; idx = np.nonzero(v)[0]; vol += v; present[idx] += 1; co[np.ix_(idx, idx)] += 1; contact += pr
            if hu is not None: H += hu; meds[c] = med
            if note['metal'].get('artifact_voxels') and c in ('s0062', 's1125', 's0011'): log('metal', c, json.dumps(note['metal']))
            if k % 50 == 0: log(k, '/', len(allc))
    C2 = contact.reshape(NV, NV); C2 = C2 + C2.T
    d = dict(J); d['ids'] = v3; d['note'] = 'labels_v3 (plan v8 14.20 D1-D2): labels_v2t + MuscleMap (ids 256+), metal artifacts unknown; uint16'
    json.dump(d, open(os.path.join(OUT, 'label_ids_v2.json'), 'w'), indent=1)
    json.dump(dict(scans=N, failed=failed, metal_rule=dict(valley_hu=valley, ceiling_hu=ceiling, bone_median_hu=float(bmed), median_scan_max_hu=mmed,
                   pooled_hist=dict(edges=E2.tolist(), all=Hall.tolist(), bone=Hb.tolist()))), open(os.path.join(OUT, 'notes.json'), 'w'), indent=1)
    os.makedirs('label_tree_v3', exist_ok=True); os.makedirs('label_hu_v3', exist_ok=True)
    json.dump(dict(scans=len(N), voxel_mm=1.5, volume_ml=(vol * 3.375e-3).round(1).tolist(), present=present.tolist(),
                   contact_mm2=(C2 * 2.25).round(0).tolist(), cooccur=co.tolist()), open('label_tree_v3/label_stats.json', 'w'))
    json.dump(dict(labels=OUT, edges=EDGES.tolist(), hist={int(v): H[v].tolist() for v in range(NV) if H[v].sum()}, scan_median=meds, failed=failed),
              open('label_hu_v3/label_hu.json', 'w'))
    for folder in ((OUT,) if LIMIT else ('label_tree_v3', 'label_hu_v3', OUT)):                    # a smoke run never replaces the shared statistics
        for a in range(5):
            try: api.upload_folder(folder_path=folder, path_in_repo=folder, repo_id=repo, repo_type='dataset', commit_message='D1-D3 inputs: %s' % folder); break
            except Exception as e: log('upload retry', folder, a, type(e).__name__); time.sleep(60)
    nm = sum(1 for n in N.values() if n['metal'].get('artifact_voxels'))
    ml = [n['metal'].get('unknown_ml', 0) for n in N.values() if n['metal'].get('artifact_voxels')]
    log('SUMMARY', json.dumps(dict(scans=len(N), failed=len(failed), musclemap=sum('musclemap' in n for n in N.values()), metal_scans=nm, labels=len(v3),
                                   metal_unknown_ml_median=float(np.median(ml)) if ml else 0, metal_unknown_ml_max=float(max(ml)) if ml else 0)))
