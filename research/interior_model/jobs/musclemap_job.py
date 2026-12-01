# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "nibabel"]
# ///
"""M1 of plan v8 14.18: MuscleMap v1.4 (MIT, Zenodo 21929873) whole-body muscle model on TotalSegmentator CT scans.
Per scan: the CT from the private copy -> `mm_segment` (its own defaults except overlap 75 % and memory-safe chunks, as
its README recommends for whole-body images) -> labels cut to the labels_v1 crop (same crop as ts_tasks_job) -> npz
(uint16, MuscleMap's own label values). Records seconds per scan and the model's JSON sidecar.
env: CASES (comma list) or CASES_FILE (json list in the repo), UPLOAD_EVERY (scans), OUT (default musclemap_smoke), OVERLAP (sliding-window overlap %, default 75),
     ZCROP=1 (only the slices from the top of the lumbar spine to the feet)"""
import os, sys, json, time, zipfile, csv, subprocess, shutil, numpy as np
t0 = time.time()
def log(*a): print('MM %5.0fs' % (time.time() - t0), *a, flush=True)

MM = os.path.abspath('mmenv/bin/mm_segment')

def install():
    """MuscleMap in its own environment exactly as its README asks (Python 3.11, its pinned requirements): with newer
    MONAI/numpy its inverse transform fails (first smoke run). uv makes the environment; the Linux torch 2.4.1 wheel
    includes CUDA."""
    if os.path.exists(MM): return
    if not os.path.exists('MuscleMap'):
        subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/MuscleMap/MuscleMap'], check=True)
    if not shutil.which('uv'): subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], check=True)   # HF Jobs' uv environments have uv but no pip; Colab has pip
    subprocess.run(['uv', 'venv', '-q', '-p', '3.11', 'mmenv'], check=True)
    py = os.path.abspath('mmenv/bin/python')
    subprocess.run(['uv', 'pip', 'install', '-q', '-p', py, '-e', 'MuscleMap'], check=True)
    r = subprocess.run([py, '-c', 'import torch; print(torch.__version__, torch.cuda.is_available())'], capture_output=True, text=True)
    log('MuscleMap env: torch', r.stdout.strip(), r.stderr.strip()[-200:])

def one(c, G):
    import nibabel as nib
    m = json.load(open(os.path.join(G['snap'], 'codes_v1', c + '.json'))); lo = np.array(m['crop_lo']); hi = lo + np.array(m['crop_shape'])
    d = os.path.abspath(os.path.join('tmp', c)); os.makedirs(d, exist_ok=True); p = os.path.join(d, 'ct.nii.gz')
    open(p, 'wb').write(G['Z'].read(G['pre'][c] + 'ct.nii.gz'))
    img = nib.load(p); full = img.shape[:3]; z0, z1 = 0, full[2]
    if os.environ.get('ZCROP') == '1':
        # only the slices from the top of the lumbar spine down to the feet (the muscles this run is for), from the
        # scan's own labels_v2; the labels grid is the CT grid shifted by crop_lo
        from huggingface_hub import hf_hub_download
        L = np.load(hf_hub_download(G['repo'], 'labels_v2/%s.npz' % c, repo_type='dataset', local_dir='tmp'))['labels']
        keep = np.isin(L, G['zcrop_ids'])
        zs = np.where(keep.any((0, 1)))[0]
        if len(zs) == 0: return dict(skipped='no lumbar, pelvis or leg structures')
        z0, z1 = int(lo[2] + zs[0]), int(min(full[2], lo[2] + zs[-1] + 1))
        A = img.affine.copy(); A[:3, 3] = A[:3, 3] + A[:3, 2] * z0
        nib.save(nib.Nifti1Image(np.asanyarray(img.dataobj)[:, :, z0:z1], A, img.header), p)
    t1 = time.time()
    r = subprocess.run([MM, '-i', p, '-o', d, '-v', '1.4', '-s', os.environ.get('OVERLAP', '75'), '-c', 'auto'], capture_output=True, text=True,
                       env=dict(os.environ, MPLBACKEND='Agg'))   # Colab's inline plotting backend does not exist in MuscleMap's environment
    secs = time.time() - t1
    out = [f for f in os.listdir(d) if f.endswith('_dseg.nii.gz')]
    if not out: return dict(error='no output: ' + (r.stderr or r.stdout)[-400:])
    S0 = np.asanyarray(nib.load(os.path.join(d, out[0])).dataobj).astype(np.uint16)
    S = np.zeros(full, np.uint16); S[:, :, z0:z0 + S0.shape[2]] = S0
    pad = [(0, max(0, h - n)) for h, n in zip(hi, S.shape)]
    if any(q[1] for q in pad): S = np.pad(S, pad)
    S = S[tuple(slice(x, y) for x, y in zip(lo, hi))]
    np.savez_compressed(os.path.join(G['out'], c + '.npz'), labels=S)
    side = [f for f in os.listdir(d) if f.endswith('_dseg.json')]
    meta = json.load(open(os.path.join(d, side[0]))) if side else {}
    shutil.rmtree(d, ignore_errors=True)
    return dict(seconds=round(secs, 1), labels_present=int(len(np.unique(S)) - 1), sidecar=meta)

if __name__ == '__main__':
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    api = HfApi(); repo = sys.argv[1]; OUT = os.environ.get('OUT', 'musclemap_smoke')
    install()
    meta = {m['image_id']: m for m in csv.DictReader(open(hf_hub_download(repo, 'census/meta.csv', repo_type='dataset'), encoding='utf-8-sig'), delimiter=';')}
    zp = os.path.abspath(hf_hub_download(repo, 'raw/Totalsegmentator_dataset_v201.zip', repo_type='dataset', local_dir='.'))
    Z = zipfile.ZipFile(zp)
    pre = {n[:-len('ct.nii.gz')].rstrip('/').rsplit('/', 1)[-1]: n[:-len('ct.nii.gz')] for n in Z.namelist() if n.endswith('/ct.nii.gz')}
    if os.environ.get('CASES_FILE'):   # a json list in the repo (long runs)
        cases = [c for c in json.load(open(hf_hub_download(repo, os.environ['CASES_FILE'], repo_type='dataset'))) if c in pre]
    else: cases = [c for c in os.environ['CASES'].split(',') if c in pre]
    have = {f.rsplit('/', 1)[-1][:-4] for f in api.list_repo_files(repo, repo_type='dataset') if f.startswith(OUT + '/') and f.endswith('.npz')}
    if have: log(len(have), 'already in', OUT, '- skipped (resume)'); cases = [c for c in cases if c not in have]
    EVERY = int(os.environ.get('UPLOAD_EVERY', '0'))   # upload every N scans, so a dropped session loses little
    snap = snapshot_download(repo, repo_type='dataset', allow_patterns=['codes_v1/%s.json' % c for c in cases])
    out = os.path.abspath(OUT); os.makedirs(out, exist_ok=True)
    ids = json.load(open(hf_hub_download(repo, 'labels_v2/label_ids_v2.json', repo_type='dataset')))['ids']
    zc = [v for k, v in ids.items() if k.startswith(('vertebrae_L', 'vertebrae_S', 'sacrum', 'hip_', 'femur', 'patella', 'tibia', 'fibula', 'tarsal', 'metatarsal', 'phalanges_feet'))]
    G = dict(Z=Z, pre=pre, snap=snap, out=out, repo=repo, zcrop_ids=zc); stats = {}
    for k, c in enumerate(cases, 1):
        try: stats[c] = one(c, G)
        except Exception as e: stats[c] = dict(error='%s %s' % (type(e).__name__, str(e)[:300]))
        log(k, '/', len(cases), c, json.dumps({x: y for x, y in stats[c].items() if x != 'sidecar'}))
        if k == 1:
            log('sidecar', json.dumps(stats[c].get('sidecar', {}))[:600])
            if 'error' in stats[c]: log('first scan failed: stopping (setup problem, not a scan problem)'); break
        if EVERY and k % EVERY == 0 and k < len(cases):
            json.dump(stats, open(os.path.join(out, 'stats_%s.json' % c), 'w'), indent=1)
            for a in range(5):
                try: api.upload_folder(folder_path=out, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='MuscleMap v1.4, %d scans so far' % k); break
                except Exception as e: log('upload retry', a, type(e).__name__); time.sleep(30)
    json.dump(stats, open(os.path.join(out, 'stats.json' if not have else 'stats_%s.json' % time.strftime('%H%M%S')), 'w'), indent=1)
    api.upload_folder(folder_path=out, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='MuscleMap v1.4 on %d scans' % len(stats))
    secs = [v['seconds'] for v in stats.values() if 'seconds' in v]
    log('SUMMARY', json.dumps(dict(scans=len(stats), ok=len(secs), median_seconds=float(np.median(secs)) if secs else None)))
