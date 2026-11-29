# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "nibabel"]
# ///
"""H0 (plan v8 14.17): CT brightness per label, CPU only. For every adult TotalSegmentator scan: the CT on the
labels_v1 crop (same crop as ts_tasks_job), labels_v2 from the private repo, and per label a histogram of HU in 10 HU
bins from -1000 to 2000 (outside clipped into the end bins). Summed over all scans, plus per-scan medians (so a label's
spread across people is visible). Output: <OUT>/label_hu.json in the private repo.
env: OUT (default label_hu_v1), PAR (processes), LIMIT (scans, for a smoke run), LABELS (comma list of label folders,
     default labels_v2; scans present in all of them)"""
import os, sys, json, time, zipfile, csv, numpy as np
t0 = time.time(); G = {}
EDGES = np.arange(-1000, 2001, 10)
def log(*a): print('HU %5.0fs' % (time.time() - t0), *a, flush=True)

def _init(cfg): G.update(cfg); G['Z'] = zipfile.ZipFile(cfg['zp'])

def one(c):
    import nibabel as nib
    from huggingface_hub import hf_hub_download
    try:
        m = json.load(open(os.path.join(G['snap'], 'codes_v1', c + '.json'))); lo = np.array(m['crop_lo']); hi = lo + np.array(m['crop_shape'])
        p = 'tmp/%s.nii.gz' % c; open(p, 'wb').write(G['Z'].read(G['pre'][c] + 'ct.nii.gz'))
        CT = np.asanyarray(nib.load(p).dataobj).astype(np.float32); os.remove(p)
        pad = [(0, max(0, h - n)) for h, n in zip(hi, CT.shape)]
        if any(q[1] for q in pad): CT = np.pad(CT, pad, constant_values=-1024)
        CT = CT[tuple(slice(x, y) for x, y in zip(lo, hi))]
        b = np.clip(np.digitize(CT, EDGES) - 1, 0, len(EDGES) - 2); Hs, meds = {}, {}
        for folder in G['labels']:
            L = np.load(hf_hub_download(G['repo'], '%s/%s.npz' % (folder, c), repo_type='dataset', local_dir='tmp'))['labels'].astype(np.int64)
            assert L.shape == CT.shape, (folder, L.shape, CT.shape)
            k = L * (len(EDGES) - 1) + b
            Hs[folder] = np.bincount(k.ravel(), minlength=256 * (len(EDGES) - 1)).reshape(256, -1)
            meds[folder] = {int(v): float(np.median(CT[L == v])) for v in np.unique(L) if v != 255}
        return c, Hs, meds
    except Exception as e: return c, None, '%s %s' % (type(e).__name__, str(e)[:200])

if __name__ == '__main__':
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from concurrent.futures import ProcessPoolExecutor
    api = HfApi(); repo = sys.argv[1]; OUT = os.environ.get('OUT', 'label_hu_v1'); PAR = int(os.environ.get('PAR', str(os.cpu_count() or 2)))
    meta = {m['image_id']: m for m in csv.DictReader(open(hf_hub_download(repo, 'census/meta.csv', repo_type='dataset'), encoding='utf-8-sig'), delimiter=';')}
    zp = os.path.abspath(hf_hub_download(repo, 'raw/Totalsegmentator_dataset_v201.zip', repo_type='dataset', local_dir='.'))
    pre = {n[:-len('ct.nii.gz')].rstrip('/').rsplit('/', 1)[-1]: n[:-len('ct.nii.gz')] for n in zipfile.ZipFile(zp).namelist() if n.endswith('/ct.nii.gz')}
    LABELS = os.environ.get('LABELS', 'labels_v2').split(',')     # label folders in the repo, each <folder>/<case>.npz on the labels_v1 crop
    files = api.list_repo_files(repo, repo_type='dataset')
    have = set.intersection(*[{f[len(x) + 1:-4] for f in files if f.startswith(x + '/') and f.endswith('.npz') and f.count('/') == x.count('/') + 1} for x in LABELS])
    cases = sorted(c for c in pre if c in have and c in meta and not (meta[c].get('age') and float(meta[c]['age']) < 18))
    if os.environ.get('LIMIT'): cases = cases[:int(os.environ['LIMIT'])]
    log(len(cases), 'scans; processes', PAR)
    snap = snapshot_download(repo, repo_type='dataset', allow_patterns=['codes_v1/%s.json' % c for c in cases]); os.makedirs('tmp', exist_ok=True)
    H = {x: np.zeros((256, len(EDGES) - 1), np.int64) for x in LABELS}; meds = {x: {} for x in LABELS}; failed = {}
    with ProcessPoolExecutor(PAR, initializer=_init, initargs=(dict(zp=zp, pre=pre, snap=snap, repo=repo, labels=LABELS),)) as ex:
        for k, (c, h, med) in enumerate(ex.map(one, cases, chunksize=2), 1):
            if h is None: failed[c] = med; log('failed', c, med)
            else:
                for x in LABELS: H[x] += h[x]; meds[x][c] = med[x]
            if k % 50 == 0: log(k, '/', len(cases))
    os.makedirs(OUT, exist_ok=True)
    for x in LABELS:
        name = 'label_hu.json' if len(LABELS) == 1 else 'label_hu_%s.json' % x.replace('/', '__')
        json.dump(dict(labels=x, edges=EDGES.tolist(), hist={int(v): H[x][v].tolist() for v in range(256) if H[x][v].sum()}, scan_median=meds[x], failed=failed),
                  open(os.path.join(OUT, name), 'w'))
    api.upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='label HU histograms (%d scans)' % len(meds))
    log('SUMMARY', json.dumps(dict(scans=len(meds[LABELS[0]]), failed=len(failed))))
