# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "scipy"]
# ///
"""D4 of plan v8 14.20/14.21, CPU: every body scan -> its training form (body_cache.py) on one 2 mm grid.
Inputs from the private repo: labels_v3/ (D1 v2), label_tree_v3/label_tree_groups.json (label tree with group nodes),
labels_v3/musclemap_parents.json + notes.json (MuscleMap's slice range per scan), labels_v2t/notes.json (teachers),
b0_v2n/b0_frames.json (segment frames), census/meta.csv (split, age, sex).
Uploads <OUT>/<case>.npz and <OUT>/index.json (targets: tree nodes, outside leaf and partial-label sets, each as the
leaves it allows; segment names; per scan split, age, sex, token count).
env: COMMIT, PAR, OUT (default body_cache_v1), LIMIT (n training scans + n/4 validation scans, spread over the sorted
lists; 0 = all). args: <repo>"""
import os, sys, json, time, csv, urllib.request, numpy as np
from concurrent.futures import ProcessPoolExecutor
t0 = time.time()
def log(*a): print('BC %5.0fs' % (time.time() - t0), *a, flush=True)
G = {}

def _init(cfg):
    sys.path.insert(0, 'code'); G.update(cfg)
    from body_cache import Tree, partial_sets
    G['tree'] = Tree(cfg['tree_json']); G['sets'] = partial_sets(G['tree'], cfg['rules'])

def one(c):
    from body_cache import one_scan
    try:
        L = np.load(os.path.join(G['snap'], 'labels_v3', c + '.npz'))['labels']
        r = one_scan(L, G['ids'], G['tree'], G['rules'], G['sets'], G['mmz'].get(c), G['teachers'].get(c, []), G['frames'].get(c, {}))
        np.savez_compressed(os.path.join(G['out'], c + '.npz'), **r)
        return c, dict(tokens=int(len(r['idx'])), shell=int(r['shell'].sum()), grid=list(r['nodes'].shape), segments=int(len(r['skel'])))
    except Exception as e: return c, 'failed: %s %s' % (type(e).__name__, str(e)[:300])

if __name__ == '__main__':
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    api = HfApi(); repo = sys.argv[1]; C = os.environ['COMMIT']; OUT = os.environ.get('OUT', 'body_cache_v1'); PAR = int(os.environ.get('PAR', str(os.cpu_count() or 2)))
    LIMIT = int(os.environ.get('LIMIT', '0')); os.makedirs('code', exist_ok=True); os.makedirs(OUT, exist_ok=True)
    raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C
    for f in ('body_cache.py', 'musclemap_merge.py', 'teacher_merge.py'): urllib.request.urlretrieve(raw + f, 'code/' + f)
    sys.path.insert(0, 'code'); from body_cache import Tree, fill_rules, partial_sets, SEGS, NONE
    dl = lambda f: json.load(open(hf_hub_download(repo, f, repo_type='dataset')))
    ids = dl('labels_v3/label_ids_v2.json')['ids']; P = dl('labels_v3/musclemap_parents.json'); TJ = dl('label_tree_v3/label_tree_groups.json')
    notes = dl('labels_v3/notes.json')['scans']; teachers = {c: v.get('teachers', []) for c, v in dl('labels_v2t/notes.json').items()}; frames = dl('b0_v2n/b0_frames.json')
    meta = {m['image_id']: m for m in csv.DictReader(open(hf_hub_download(repo, 'census/meta.csv', repo_type='dataset'), encoding='utf-8-sig'), delimiter=';')}
    allc = sorted(c for c in notes if c in meta)
    if LIMIT:
        tr = [c for c in allc if meta[c]['split'] == 'train']; va = [c for c in allc if meta[c]['split'] == 'val']
        nv = max(1, LIMIT // 4); allc = tr[:: max(1, len(tr) // LIMIT)][:LIMIT] + va[:: max(1, len(va) // nv)][:nv]
    log(len(allc), 'scans; processes', PAR)
    snap = snapshot_download(repo, repo_type='dataset', max_workers=16, allow_patterns=['labels_v3/%s.npz' % c for c in allc])
    rules = fill_rules(P, ids); mmz = {c: notes[c]['mm_z'] for c in allc if notes[c].get('mm_z')}
    cfg = dict(snap=snap, out=OUT, ids=ids, rules=rules, tree_json=TJ, mmz=mmz, teachers=teachers, frames=frames)
    T = Tree(TJ); S = partial_sets(T, rules)
    R = {}; failed = {}
    with ProcessPoolExecutor(PAR, initializer=_init, initargs=(cfg,)) as ex:
        for k, (c, r) in enumerate(ex.map(one, allc, chunksize=2), 1):
            if isinstance(r, str): failed[c] = r; log('failed', c, r); continue
            m = meta[c]; R[c] = dict(r, split=m['split'], age=float(m['age']) if m.get('age') else None, sex=m.get('gender') or None, source='totalsegmentator')
            if k % 50 == 0 or k <= 3: log(k, '/', len(allc), c, json.dumps(R[c]))
    names = [n['name'] for n in T.nodes] + ['set: %s' % ' + '.join(map(str, k[1])) + ' / class %d' % k[0] for k in sorted(S, key=S.get)]
    json.dump(dict(note='body training form (plan v8 14.21 D4): 2 mm grid, 16 mm tokens; target ids = tree nodes, then the outside leaf, then partial-label sets',
                   mm=2.0, F=8, none=NONE, outside=T.outside, leaves=T.leaves, target_names=names,
                   target_leaves=[np.flatnonzero(r).tolist() for r in T.under], leaf_names=[T.nodes[l]['name'] for l in T.leaves],
                   parent=T.parent, segments=SEGS, scans=R, failed=failed), open(os.path.join(OUT, 'index.json'), 'w'))
    for a in range(5):
        try: api.upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='D4 body cache %s' % OUT); break
        except Exception as e: log('upload retry', a, type(e).__name__); time.sleep(60)
    tk = [r['tokens'] for r in R.values()]
    log('SUMMARY', json.dumps(dict(scans=len(R), failed=len(failed), targets=len(T.under), leaves=len(T.leaves), tokens_median=float(np.median(tk)) if tk else 0, tokens_max=max(tk) if tk else 0)))
