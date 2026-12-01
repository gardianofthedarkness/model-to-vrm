# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "nibabel"]
# ///
"""E4-E6 (plan v8 14.19) training cache, CPU only. One npz per scan that has a muscle teacher, on the labels_v1 crop:
  ct     int16 HU
  trunk  uint8, TotalSegmentator abdominal_muscles classes 0..22 (only scans the trunk teacher ran on)
  mm     uint8, MuscleMap muscles renumbered 1..K (bones dropped; only scans MuscleMap ran on)
  mm_z   [z0, z1) slices MuscleMap saw: the 200-scan run used ZCROP (top of the lumbar spine to the feet, the same rule
         as musclemap_job.py); the 20 smoke scans saw the whole scan. Outside it MuscleMap's classes are unknown.
index.json: scans, which teacher each has, class lists, E3 v5 flags per scan (MuscleMap classes to treat as unknown),
held-out sets, nested training arms, CT normalisation.
- Normalisation as nnU-Net does for CT: clip to the 0.5 / 99.5 percentiles of the labelled voxels' HU over the training
  pool, then subtract their mean and divide by their standard deviation.
- Held out: MuscleMap's 20 smoke scans (never in the 200-scan run) and HELD_TRUNK trunk scans drawn from trunk scans
  outside the MuscleMap pool; no held-out scan is in any training pool.
- Arms: nested subsets (first n of one seeded order) of each pool, n in ARMS.
env: OUT (default e4_cache), PAR, LIMIT (smoke). args: <repo>"""
import os, sys, json, time, zipfile, numpy as np
from concurrent.futures import ProcessPoolExecutor
t0 = time.time()
def log(*a): print('E4C %5.0fs' % (time.time() - t0), *a, flush=True)
ARMS = (25, 50, 100, 200)
HELD_TRUNK = 40          # trunk held-out scans; MuscleMap's held-out is its 20 smoke scans, so the two sets are of a size
MM_BONES = ('femur', 'tibia', 'fibula', 'patella', 'ilium', 'sacrum')
G = {}

def _init(cfg):
    G.update(cfg); G['Z'] = zipfile.ZipFile(cfg['zp'])

def one(c):
    import nibabel as nib
    try:
        m = json.load(open(os.path.join(G['snap'], 'codes_v1', c + '.json'))); lo = np.array(m['crop_lo']); hi = lo + np.array(m['crop_shape'])
        p = 'tmp/%s.nii.gz' % c; open(p, 'wb').write(G['Z'].read(G['pre'][c] + 'ct.nii.gz'))
        CT = np.asanyarray(nib.load(p).dataobj).astype(np.float32); os.remove(p)
        pad = [(0, max(0, h - n)) for h, n in zip(hi, CT.shape)]
        if any(q[1] for q in pad): CT = np.pad(CT, pad, constant_values=-1024)
        CT = np.clip(CT[tuple(slice(x, y) for x, y in zip(lo, hi))], -1024, 3071).astype(np.int16)
        d = dict(ct=CT); info = {}
        if c in G['trunk']:
            T = np.load(os.path.join(G['snap'], G['trunk'][c]))['labels'].astype(np.uint8)
            assert T.shape == CT.shape, ('trunk', T.shape, CT.shape); d['trunk'] = T
        if c in G['mm']:
            M = np.load(os.path.join(G['snap'], G['mm'][c]))['labels']; assert M.shape == CT.shape, ('mm', M.shape, CT.shape)
            lut = np.zeros(int(max(M.max(), max(G['mm_values'])) + 1), np.uint8)
            for i, v in enumerate(G['mm_values'], 1): lut[v] = i
            d['mm'] = lut[M]
            if G['mm'][c].startswith('musclemap_smoke'): z0, z1 = 0, CT.shape[2]
            else:   # the ZCROP rule of musclemap_job.py, on the same labels_v2
                L = np.load(os.path.join(G['snap'], 'labels_v2', c + '.npz'))['labels']; zs = np.where(np.isin(L, G['zcrop_ids']).any((0, 1)))[0]
                z0, z1 = (int(zs[0]), int(zs[-1]) + 1) if len(zs) else (0, 0)
            d['mm_z'] = np.array([z0, z1]); info['mm_z'] = [z0, z1]
        # labelled voxels' HU for the normalisation (a fixed-size sample per scan, so every scan counts alike)
        lab = np.zeros(CT.shape, bool)
        for k in ('trunk', 'mm'):
            if k in d: lab |= d[k] > 0
        hu = CT[lab]; rng = np.random.default_rng(int(c[1:])); hu = hu[rng.integers(0, len(hu), min(len(hu), 20000))] if len(hu) else hu
        np.savez_compressed(os.path.join(G['out'], c + '.npz'), **d)
        return c, dict(info, shape=list(CT.shape), hu=hu.tolist())
    except Exception as e: return c, 'failed: %s %s' % (type(e).__name__, str(e)[:300])

if __name__ == '__main__':
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    api = HfApi(); repo = sys.argv[1]; OUT = os.environ.get('OUT', 'e4_cache'); PAR = int(os.environ.get('PAR', '4')); LIMIT = int(os.environ.get('LIMIT', '0'))
    os.makedirs(OUT, exist_ok=True); os.makedirs('tmp', exist_ok=True)
    files = api.list_repo_files(repo, repo_type='dataset')
    trunk = {f.rsplit('/', 1)[-1][:-4]: f for f in files if f.startswith('ts_tasks_native/abdominal_muscles/') and f.endswith('.npz')}
    mm = {}
    for tdir in ('musclemap_smoke', 'musclemap_e2_200'):
        for f in files:
            if f.startswith(tdir + '/') and f.endswith('.npz'): mm[f.rsplit('/', 1)[-1][:-4]] = f
    cases = sorted(set(trunk) | set(mm)); log(len(trunk), 'trunk-teacher scans,', len(mm), 'MuscleMap scans,', len(cases), 'together')
    held_mm = sorted(c for c in mm if mm[c].startswith('musclemap_smoke'))
    rng = np.random.default_rng(0)
    cand = sorted(c for c in trunk if c not in mm); held_trunk = sorted(rng.permutation(cand)[:HELD_TRUNK].tolist())
    held = set(held_mm) | set(held_trunk)
    pool_trunk = [c for c in rng.permutation(sorted(trunk)).tolist() if c not in held]
    pool_mm = [c for c in rng.permutation(sorted(mm)).tolist() if c not in held]
    if LIMIT:   # smoke: a few scans of each kind
        keep = set(held_mm[:2] + held_trunk[:2] + pool_trunk[:LIMIT] + pool_mm[:LIMIT]); cases = [c for c in cases if c in keep]
    snap = snapshot_download(repo, repo_type='dataset', allow_patterns=['codes_v1/%s.json' % c for c in cases] + ['labels_v2/%s.npz' % c for c in cases if c in mm] +
                             [trunk[c] for c in cases if c in trunk] + [mm[c] for c in cases if c in mm] + ['labels_v2/label_ids_v2.json', 'musclemap_classes.json', 'e3_v5/e3.json'])
    ids = json.load(open(os.path.join(snap, 'labels_v2', 'label_ids_v2.json')))['ids']
    zc = [v for k, v in ids.items() if k.startswith(('vertebrae_L', 'vertebrae_S', 'sacrum', 'hip_', 'femur', 'patella', 'tibia', 'fibula', 'tarsal', 'metatarsal', 'phalanges_feet'))]
    C = json.load(open(os.path.join(snap, 'musclemap_classes.json')))['labels']
    mmc = sorted((c for c in C if c['anatomy'] not in MM_BONES), key=lambda c: c['value'])
    mm_names = ['%s|%s' % (c['anatomy'], c['side']) for c in mmc]; mm_values = [c['value'] for c in mmc]
    ABD = ['pectoralis_major', 'rectus_abdominis', 'serratus_anterior', 'latissimus_dorsi', 'trapezius', 'external_oblique',
           'internal_oblique', 'erector_spinae', 'transversospinalis', 'psoas_major', 'quadratus_lumborum']
    trunk_names = [n + '|' + s for n in ABD for s in ('right', 'left')]
    E3 = json.load(open(os.path.join(snap, 'e3_v5', 'e3.json')))['flags']
    flags = {c: sorted(mm_names.index(k) + 1 for k in d if k in mm_names) for c, d in E3.items()}
    zp = os.path.abspath(hf_hub_download(repo, 'raw/Totalsegmentator_dataset_v201.zip', repo_type='dataset', local_dir='.'))
    pre = {n[:-len('ct.nii.gz')].rstrip('/').rsplit('/', 1)[-1]: n[:-len('ct.nii.gz')] for n in zipfile.ZipFile(zp).namelist() if n.endswith('/ct.nii.gz')}
    cfg = dict(zp=zp, pre=pre, snap=snap, out=OUT, trunk=trunk, mm=mm, mm_values=mm_values, zcrop_ids=zc)
    log('inputs ready;', len(cases), 'scans to pack')
    R, failed = {}, {}
    with ProcessPoolExecutor(PAR, initializer=_init, initargs=(cfg,)) as ex:
        for k, (c, r) in enumerate(ex.map(one, cases), 1):
            if isinstance(r, str): failed[c] = r; log('failed', c, r)
            else: R[c] = r
            if k % 25 == 0: log(k, '/', len(cases))
    tr = [c for c in R if c not in held]
    hu = np.concatenate([np.array(R[c]['hu']) for c in tr if R[c]['hu']]) if tr else np.zeros(1)
    lo, hi = np.percentile(hu, [0.5, 99.5]); h = np.clip(hu, lo, hi)
    norm = dict(clip=[float(lo), float(hi)], mean=float(h.mean()), std=float(h.std()))
    ok = set(R)
    index = dict(scans={c: dict(teachers=[t for t, s in (('trunk', trunk), ('mm', mm)) if c in s], shape=R[c]['shape'], **({'mm_z': R[c]['mm_z']} if 'mm_z' in R[c] else {})) for c in sorted(R)},
                 trunk_names=trunk_names, mm_names=mm_names, mm_flags={c: f for c, f in flags.items() if c in ok and f},
                 held=dict(trunk=[c for c in held_trunk if c in ok], mm=[c for c in held_mm if c in ok]),
                 pools=dict(trunk=[c for c in pool_trunk if c in ok], mm=[c for c in pool_mm if c in ok]), arms=list(ARMS),
                 norm=norm, failed=failed, note='E4-E6 cache (plan v8 14.19); arms take the first n of each pool')
    json.dump(index, open(os.path.join(OUT, 'index.json'), 'w'), indent=1)
    log('norm', norm, '| pools', {k: len(v) for k, v in index['pools'].items()}, '| held', {k: len(v) for k, v in index['held'].items()})
    for a in range(5):
        try: api.upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='E4 training cache'); break
        except Exception as e: log('upload retry', a, type(e).__name__); time.sleep(60)
    log('SUMMARY', json.dumps(dict(scans=len(R), failed=len(failed), norm=norm)))
