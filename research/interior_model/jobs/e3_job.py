# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "scipy", "nibabel"]
# ///
"""E3 (plan v8 14.19) on every MuscleMap scan in the private repo, CPU only: label_filter.per_scan on the CT read from
the dataset zip (local here, so fast), then label_filter.judge over all scans at once (the volume spread is taken over
all of them). Uploads <OUT>/e3.json (flags) and <OUT>/per_scan.json (every muscle's measures, for later spreads).
env: COMMIT (code version), TEACHERS (comma list of repo folders holding <case>.npz, searched recursively), OUT, PAR.
args: <repo>"""
import os, sys, json, time, zipfile, urllib.request, numpy as np
from concurrent.futures import ProcessPoolExecutor
t0 = time.time()
def log(*a): print('E3 %5.0fs' % (time.time() - t0), *a, flush=True)
G = {}

def _init(cfg):
    sys.path.insert(0, 'code'); G.update(cfg); G['Z'] = zipfile.ZipFile(cfg['zp'])

def one(a):
    c, tpath = a
    import nibabel as nib
    from label_filter import per_scan
    try:
        m = json.load(open(os.path.join(G['snap'], 'codes_v1', c + '.json'))); lo = np.array(m['crop_lo']); hi = lo + np.array(m['crop_shape'])
        p = 'tmp/%s.nii.gz' % c; open(p, 'wb').write(G['Z'].read(G['pre'][c] + 'ct.nii.gz'))
        CT = np.asanyarray(nib.load(p).dataobj).astype(np.float32); os.remove(p)
        pad = [(0, max(0, h - n)) for h, n in zip(hi, CT.shape)]
        if any(q[1] for q in pad): CT = np.pad(CT, pad, constant_values=-1024)
        CT = CT[tuple(slice(x, y) for x, y in zip(lo, hi))]
        L = np.load(os.path.join(G['snap'], 'labels_v2', c + '.npz'))['labels']; M = np.load(os.path.join(G['snap'], tpath))['labels']
        return c, per_scan(L, M, G['classes'], G['ids'], CT)
    except Exception as e: return c, 'failed: %s %s' % (type(e).__name__, str(e)[:200])

if __name__ == '__main__':
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    api = HfApi(); repo = sys.argv[1]; C = os.environ['COMMIT']; OUT = os.environ.get('OUT', 'e3_v1'); PAR = int(os.environ.get('PAR', str(os.cpu_count() or 2)))
    os.makedirs('code', exist_ok=True); os.makedirs('tmp', exist_ok=True)
    for f in ('label_filter.py', 'edge_band.py'): urllib.request.urlretrieve('https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/%s' % (C, f), 'code/' + f)
    files = api.list_repo_files(repo, repo_type='dataset')
    T = {}
    for tdir in os.environ.get('TEACHERS', 'musclemap_smoke,musclemap_e2_200').split(','):
        for f in files:
            if f.startswith(tdir + '/') and f.endswith('.npz'): T[f.rsplit('/', 1)[-1][:-4]] = f
    cases = sorted(T); log(len(cases), 'scans with MuscleMap labels; processes', PAR)
    snap = snapshot_download(repo, repo_type='dataset', allow_patterns=['codes_v1/%s.json' % c for c in cases] + ['labels_v2/%s.npz' % c for c in cases] +
                             [T[c] for c in cases] + ['labels_v2/label_ids_v2.json', 'musclemap_classes.json'])
    zp = os.path.abspath(hf_hub_download(repo, 'raw/Totalsegmentator_dataset_v201.zip', repo_type='dataset', local_dir='.'))
    pre = {n[:-len('ct.nii.gz')].rstrip('/').rsplit('/', 1)[-1]: n[:-len('ct.nii.gz')] for n in zipfile.ZipFile(zp).namelist() if n.endswith('/ct.nii.gz')}
    cfg = dict(zp=zp, pre=pre, snap=snap, ids=json.load(open(os.path.join(snap, 'labels_v2', 'label_ids_v2.json')))['ids'],
               classes=json.load(open(os.path.join(snap, 'musclemap_classes.json')))['labels'])
    log('inputs ready')
    R, failed = {}, {}
    with ProcessPoolExecutor(PAR, initializer=_init, initargs=(cfg,)) as ex:
        for k, (c, r) in enumerate(ex.map(one, [(c, T[c]) for c in cases]), 1):
            if isinstance(r, str): failed[c] = r; log('failed', c, r)
            else: R[c] = r
            if k % 20 == 0: log(k, '/', len(cases))
    sys.path.insert(0, 'code'); from label_filter import judge
    D = judge(R); D['failed'] = failed; os.makedirs(OUT, exist_ok=True)
    json.dump(D, open(os.path.join(OUT, 'e3.json'), 'w'), indent=1); json.dump(R, open(os.path.join(OUT, 'per_scan.json'), 'w'))
    api.upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='E3 on %d MuscleMap scans' % len(R))
    log('SUMMARY', json.dumps(dict(scans=len(R), failed=len(failed), total=D['total'], flagged=D['flagged'], by_rule=D['by_rule'])))
