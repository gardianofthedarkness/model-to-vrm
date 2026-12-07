# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "scipy", "connected-components-3d"]
# ///
"""C1 of plan-body-compartments, CPU: every cached body scan -> body units (body_units.py at COMMIT, rules fitted on
training scans: <repo>/body_units/body_units_v1.json). Writes <OUT>/<scan>.npz (body_cache format, nodes = unit ids)
and <OUT>/index.json, and uploads <OUT>/. env: COMMIT, CACHE (body_cache_v1), RULES (body_units/body_units_v1.json),
OUT (body_units_v1), PAR (processes, 8). args: <repo>"""
import os, sys, json, time, urllib.request
from concurrent.futures import ProcessPoolExecutor
t0 = time.time()
def log(*a): print('BU %5.0fs' % (time.time() - t0), *a, flush=True)
R = sys.argv[1]; C_ = os.environ.get('COMMIT', 'main'); CACHE = os.environ.get('CACHE', 'body_cache_v1'); OUT = os.environ.get('OUT', 'body_units_v1')
os.makedirs('code', exist_ok=True); urllib.request.urlretrieve('https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/body_units.py' % C_, 'code/body_units.py')
sys.path.insert(0, 'code')
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
import body_units as bu
G = {}
def _init(cdir, rules):
    G['C'] = bu.Cutter(cdir, rules)
def _one(c):
    try: bu.apply_one(G['C'], c, OUT); return c, None
    except Exception as e: return c, '%s %s' % (type(e).__name__, str(e)[:200])
if __name__ == '__main__':
    rules = json.load(open(hf_hub_download(R, os.environ.get('RULES', 'body_units/body_units_v1.json'), repo_type='dataset')))
    root = snapshot_download(R, repo_type='dataset', allow_patterns=[CACHE + '/*'], max_workers=16); cdir = os.path.join(root, CACHE)
    I = json.load(open(os.path.join(cdir, 'index.json'))); scans = sorted(c for c in I['scans'] if os.path.exists(os.path.join(cdir, c + '.npz')))
    log('scans', len(scans)); os.makedirs(OUT, exist_ok=True); json.dump(bu.units_index(I, rules), open(os.path.join(OUT, 'index.json'), 'w'))
    bad = {}
    with ProcessPoolExecutor(int(os.environ.get('PAR', '8')), initializer=_init, initargs=(cdir, rules)) as ex:
        for i, (c, err) in enumerate(ex.map(_one, scans, chunksize=4)):
            if err: bad[c] = err
            if i % 100 == 0: log(i, len(scans), c, 'failed so far', len(bad))
    json.dump(dict(failed=bad, n=len(scans)), open(os.path.join(OUT, 'apply_notes.json'), 'w'), indent=1); log('failed', len(bad), list(bad.items())[:3])
    HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=R, repo_type='dataset', commit_message='C1 body units cache'); log('uploaded', OUT)
