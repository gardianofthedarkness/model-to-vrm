"""Batch version of body_rectify.rectify: labels_v1 (local) + ts_tasks_v1 (private repo) -> labels_v2, one scan at a time
(downloads each scan's task outputs, merges, keeps only the result, deletes the inputs: the laptop disk is small).
Skips scans already in <out>. Writes <out>/label_ids_v2.json and <out>/notes.json (per scan: what the merge changed).
args: <labels_v1 dir> <out dir> [workers] [limit]"""
import os, sys, json, time, shutil, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r'E:\code\model-to-vrm\model_to_vrm\common')
from concurrent.futures import ProcessPoolExecutor
REPO = 'gardianofthedarkness/totalsegmentator-ct-v201'; SRC = os.environ.get('MERGE_SRC', 'ts_tasks_native')   # ts_tasks_v1 = the 3 mm pre-shrink run (superseded, plan v8 14.19)
TASKS = (('body', 'labels'), ('fov', 'fov'), ('tissue_types', 'labels'), ('appendicular_bones', 'labels'), ('thigh_shoulder_muscles', 'labels'))

def one(args):
    c, v1, out, tok = args
    from huggingface_hub import hf_hub_download
    from body_rectify import rectify
    tmp = os.path.join(out, '_tmp_' + c); os.makedirs(tmp, exist_ok=True)
    try:
        ids = json.load(open(os.path.join(v1, 'label_ids.json')))['ids']
        arr = {t: np.load(hf_hub_download(REPO, '%s/%s/%s.npz' % (SRC, t, c), repo_type='dataset', token=tok, local_dir=tmp))[k] for t, k in TASKS}
        L = np.load(os.path.join(v1, c + '.npz'))['labels']
        lab, notes, v2 = rectify(L, arr['body'], arr['fov'], arr['tissue_types'], arr['appendicular_bones'], arr['thigh_shoulder_muscles'], ids)
        np.savez_compressed(os.path.join(out, c + '.npz'), labels=lab)
        return c, notes
    except Exception as e: return c, 'failed: %s %s' % (type(e).__name__, str(e)[:200])
    finally: shutil.rmtree(tmp, ignore_errors=True)

if __name__ == '__main__':
    from vault import get
    from huggingface_hub import HfApi
    v1, out = sys.argv[1:3]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 4; LIM = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    os.makedirs(out, exist_ok=True); tok = get('huggingface')
    files = HfApi(token=tok).list_repo_files(REPO, repo_type='dataset')
    have = [{f.rsplit('/', 1)[-1][:-4] for f in files if f.startswith('%s/%s/' % (SRC, t)) and f.endswith('.npz')} for t, _ in TASKS]
    ready = sorted(set.intersection(*have)); done = {f[:-4] for f in os.listdir(out) if f.endswith('.npz')}
    todo = [c for c in ready if c not in done and os.path.exists(os.path.join(v1, c + '.npz'))]
    if LIM: todo = todo[:LIM]
    print(len(ready), 'scans with every task;', len(done), 'merged already;', len(todo), 'to do', flush=True)
    npath = os.path.join(out, 'notes.json'); N = json.load(open(npath)) if os.path.exists(npath) else {}
    t0 = time.time()
    with ProcessPoolExecutor(W) as ex:
        for k, (c, n) in enumerate(ex.map(one, [(c, v1, out, tok) for c in todo]), 1):
            N[c] = n
            if isinstance(n, str) or k % 25 == 0: print(k, c, n if isinstance(n, str) else '', '%.1f s per scan' % ((time.time() - t0) / k), flush=True)
            if k % 50 == 0: json.dump(N, open(npath, 'w'), indent=1)
    json.dump(N, open(npath, 'w'), indent=1)
    from body_rectify import ids_v2
    ids = json.load(open(os.path.join(v1, 'label_ids.json')))['ids']
    json.dump(dict(ids=ids_v2(ids), classes={0: 'outside', 1: 'subcutaneous fat', 2: 'other fat', 3: 'other lean', 4: 'gas', 5: 'dense unlabelled',
                                            6: 'skeletal muscle (unnamed)', 255: 'unknown (outside the scan or its field of view)'}), open(os.path.join(out, 'label_ids_v2.json'), 'w'), indent=1)
    print('done', len(N), 'scans; failed', sum(isinstance(v, str) for v in N.values()), flush=True)
