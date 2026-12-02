# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "scipy", "nibabel"]
# ///
"""D1 + D2 + D3 inputs of plan v8 14.20, CPU only, one pass over every TotalSegmentator scan:
  D1  MuscleMap merged into labels_v2t (musclemap_merge.py; parents measured over all MuscleMap scans first)
  D2  metal and its streaks (metal_artifacts.detect on the CT) -> unknown (255), except bone labels
      (data/bone_values.json, from bone_labels.py), whose identity stays as in the head stage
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

def count(c):
    from musclemap_merge import overlap
    try:
        L = np.load(os.path.join(G['snap'], 'labels_v2t', c + '.npz'))['labels']; M = np.load(os.path.join(G['snap'], G['mm'][c]))['labels']
        assert M.shape == L.shape, (M.shape, L.shape)
        z0, z1 = zrange(c, L); M = M.copy(); M[:, :, :z0] = 0; M[:, :, z1:] = 0
        for n in G['flag_names'].get(c, ()):                                          # E3-flagged: not evidence for a parent
            for v in G['name_values'][n]: M[M == v] = 0
        return c, overlap(L, M, G['values'], 256, G['own'])
    except Exception as e: return c, 'failed: %s %s' % (type(e).__name__, str(e)[:200])

def one(c):
    import nibabel as nib
    from musclemap_merge import merge
    from metal_artifacts import detect
    try:
        L = np.load(os.path.join(G['snap'], 'labels_v2t', c + '.npz'))['labels']; note = {}
        m = json.load(open(os.path.join(G['snap'], 'codes_v1', c + '.json'))); lo = np.array(m['crop_lo']); hi = lo + np.array(m['crop_shape'])
        p = 'tmp/%s.nii.gz' % c; open(p, 'wb').write(G['Z'].read(G['pre'][c] + 'ct.nii.gz'))
        CT = np.asanyarray(nib.load(p).dataobj).astype(np.float32); os.remove(p)
        pad = [(0, max(0, h - n)) for h, n in zip(hi, CT.shape)]
        if any(q[1] for q in pad): CT = np.pad(CT, pad, constant_values=-1024)
        CT = CT[tuple(slice(x, y) for x, y in zip(lo, hi))]; assert CT.shape == L.shape, (CT.shape, L.shape)
        if c in G['mm']:
            M = np.load(os.path.join(G['snap'], G['mm'][c]))['labels']; z = zrange(c, L)
            out, taken = merge(L, M, G['classes'], G['parents'], set(G['flag_names'].get(c, ())), z)
            note.update(musclemap=taken, mm_z=z, mm_flagged=sorted(G['flag_names'].get(c, ())))
        else: out = L.astype(np.uint16)
        body = (L != 0) & (L != 255)
        art, info = detect(CT, body); info['ceiling_hu'] = round(float(CT.max()), 1)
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
    own = {i: ids[mm_name(c)] for i, v in enumerate(values) for c in classes if c['value'] == v and mm_name(c) in ids}
    cfg = dict(snap=snap, mm=mm, values=values, classes=classes, name_values=name_values, flag_names=flag_names, zcrop_ids=zc, own=own)
    # pass 1: parents over all MuscleMap scans
    S = np.zeros((len(values), 256), np.int64); A = S.copy(); bad = {}
    with ProcessPoolExecutor(PAR, initializer=_init, initargs=(cfg,)) as ex:
        for c, r in ex.map(count, sorted(mm), chunksize=4):
            if isinstance(r, str): bad[c] = r; log('count failed', c, r)
            else: S += r[0]; A += r[1]
    P = parents(S, A, classes, values, ids)
    json.dump(P, open(os.path.join(OUT, 'musclemap_parents.json'), 'w'), indent=1)
    log('parents:', json.dumps({n: (p.get('parent_name') or p['how'], p['share']) for n, p in sorted(P.items())}))
    # pass 2: merge, metal, statistics
    zp = os.path.abspath(hf_hub_download(repo, 'raw/Totalsegmentator_dataset_v201.zip', repo_type='dataset', local_dir='.'))
    pre = {n[:-len('ct.nii.gz')].rstrip('/').rsplit('/', 1)[-1]: n[:-len('ct.nii.gz')] for n in zipfile.ZipFile(zp).namelist() if n.endswith('/ct.nii.gz')}
    bone = json.load(open('code/data/bone_values.json'))['values']
    cfg.update(zp=zp, pre=pre, out=OUT, parents=P, bone=bone, nv=NV, adult=adult)
    log('inputs ready; NV', NV)
    N = {}; failed = dict(bad); vol = np.zeros(NV); present = np.zeros(NV); contact = np.zeros(NV * NV); co = np.zeros((NV, NV))
    H = np.zeros((NV, NB), np.int64); meds = {}
    with ProcessPoolExecutor(PAR, initializer=_init, initargs=(cfg,)) as ex:
        for k, (c, note, v, pr, hu, med) in enumerate(ex.map(one, [c for c in allc if c in pre]), 1):
            if isinstance(note, str): failed[c] = note; log('failed', c, note); continue
            N[c] = note; idx = np.nonzero(v)[0]; vol += v; present[idx] += 1; co[np.ix_(idx, idx)] += 1; contact += pr
            if hu is not None: H += hu; meds[c] = med
            if note['metal'].get('artifact_voxels'): log('metal', c, json.dumps(note['metal']))
            if k % 50 == 0: log(k, '/', len(allc))
    C2 = contact.reshape(NV, NV); C2 = C2 + C2.T
    d = dict(J); d['ids'] = v3; d['note'] = 'labels_v3 (plan v8 14.20 D1-D2): labels_v2t + MuscleMap (ids 256+), metal artifacts unknown; uint16'
    json.dump(d, open(os.path.join(OUT, 'label_ids_v2.json'), 'w'), indent=1)
    json.dump(dict(scans=N, failed=failed), open(os.path.join(OUT, 'notes.json'), 'w'), indent=1)
    os.makedirs('label_tree_v3', exist_ok=True); os.makedirs('label_hu_v3', exist_ok=True)
    json.dump(dict(scans=len(N), voxel_mm=1.5, volume_ml=(vol * 3.375e-3).round(1).tolist(), present=present.tolist(),
                   contact_mm2=(C2 * 2.25).round(0).tolist(), cooccur=co.tolist()), open('label_tree_v3/label_stats.json', 'w'))
    json.dump(dict(labels=OUT, edges=EDGES.tolist(), hist={int(v): H[v].tolist() for v in range(NV) if H[v].sum()}, scan_median=meds, failed=failed),
              open('label_hu_v3/label_hu.json', 'w'))
    for folder in ('label_tree_v3', 'label_hu_v3', OUT):
        for a in range(5):
            try: api.upload_folder(folder_path=folder, path_in_repo=folder, repo_id=repo, repo_type='dataset', commit_message='D1-D3 inputs: %s' % folder); break
            except Exception as e: log('upload retry', folder, a, type(e).__name__); time.sleep(60)
    nm = sum(1 for n in N.values() if n['metal'].get('artifact_voxels'))
    log('SUMMARY', json.dumps(dict(scans=len(N), failed=len(failed), musclemap=sum('musclemap' in n for n in N.values()), metal_scans=nm, labels=len(v3))))
