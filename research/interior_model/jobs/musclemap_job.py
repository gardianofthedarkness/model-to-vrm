# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "nibabel"]
# ///
"""M1 of plan v8 14.18: MuscleMap v1.4 (MIT, Zenodo 21929873) whole-body muscle model on TotalSegmentator CT scans.
Per scan: the CT from the private copy -> `mm_segment` (its own defaults except overlap 75 % and memory-safe chunks, as
its README recommends for whole-body images) -> labels cut to the labels_v1 crop (same crop as ts_tasks_job) -> npz
(uint16, MuscleMap's own label values). Records seconds per scan and the model's JSON sidecar.
env: CASES (comma list), OUT (default musclemap_smoke), PAR (scans at once, default 1)"""
import os, sys, json, time, zipfile, csv, subprocess, shutil, numpy as np
t0 = time.time()
def log(*a): print('MM %5.0fs' % (time.time() - t0), *a, flush=True)

def install():
    if shutil.which('mm_segment'): return
    if not os.path.exists('MuscleMap'):
        subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/MuscleMap/MuscleMap'], check=True)
    # keep Colab's CUDA torch: install MuscleMap's own requirements without replacing torch
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-e', 'MuscleMap', '--no-deps'], check=True)
    req = os.path.join('MuscleMap', 'requirements.txt')
    if os.path.exists(req):
        # its pins (numpy 1.24, torch 2.4.1) do not install on Colab's Python: same packages unpinned, Colab's CUDA torch kept, no GUI toolkit
        pk = [l.split('==')[0].strip() for l in open(req) if l.strip() and not l.startswith('#')
              and not l.lower().startswith(('torch', 'torchvision', 'torchaudio', 'customtkinter'))]
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q'] + pk, check=False)

def one(c, G):
    import nibabel as nib
    m = json.load(open(os.path.join(G['snap'], 'codes_v1', c + '.json'))); lo = np.array(m['crop_lo']); hi = lo + np.array(m['crop_shape'])
    d = os.path.abspath(os.path.join('tmp', c)); os.makedirs(d, exist_ok=True); p = os.path.join(d, 'ct.nii.gz')
    open(p, 'wb').write(G['Z'].read(G['pre'][c] + 'ct.nii.gz'))
    t1 = time.time()
    r = subprocess.run(['mm_segment', '-i', p, '-o', d, '-v', '1.4', '-s', '75', '-c', 'auto'], capture_output=True, text=True)
    secs = time.time() - t1
    out = [f for f in os.listdir(d) if f.endswith('_dseg.nii.gz')]
    if not out: return dict(error='no output: ' + (r.stderr or r.stdout)[-400:])
    S = np.asanyarray(nib.load(os.path.join(d, out[0])).dataobj).astype(np.uint16)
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
    cases = [c for c in os.environ['CASES'].split(',') if c in pre]
    snap = snapshot_download(repo, repo_type='dataset', allow_patterns=['codes_v1/%s.json' % c for c in cases])
    out = os.path.abspath(OUT); os.makedirs(out, exist_ok=True)
    G = dict(Z=Z, pre=pre, snap=snap, out=out); stats = {}
    for k, c in enumerate(cases, 1):
        try: stats[c] = one(c, G)
        except Exception as e: stats[c] = dict(error='%s %s' % (type(e).__name__, str(e)[:300]))
        log(k, '/', len(cases), c, json.dumps({x: y for x, y in stats[c].items() if x != 'sidecar'}))
        if k == 1: log('sidecar', json.dumps(stats[c].get('sidecar', {}))[:600])
    json.dump(stats, open(os.path.join(out, 'stats.json'), 'w'), indent=1)
    api.upload_folder(folder_path=out, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='MuscleMap v1.4 on %d scans' % len(stats))
    secs = [v['seconds'] for v in stats.values() if 'seconds' in v]
    log('SUMMARY', json.dumps(dict(scans=len(stats), ok=len(secs), median_seconds=float(np.median(secs)) if secs else None)))
