"""Teacher labels into labels_v2 (plan v8 14.19, options 1+3): TotalSegmentator `abdominal_muscles` (300 trunk scans) and
`breasts` (928 chest scans), both on the CT's own grid, -> labels_v2t. One pass per scan, rules about what each label is:

- A teacher muscle may take voxels labels_v2 calls unnamed skeletal muscle (6) or other lean tissue (3), and voxels of
  its own parent: erector spinae and transversospinalis inside autochthon, psoas major inside iliopsoas (labels_v1's
  coarse groups; what the teacher leaves of a parent keeps the parent's name). Never fat, bone, organ or another muscle.
- trapezius and serratus anterior already exist (thigh_shoulder_muscles); the teacher's copy only fills unnamed muscle.
- breast may take fat (1, 2) and other lean tissue (3) - gland is lean, the rest is fat; split by side with the scan's
  own left/right (body_rectify.side_of).
- Scans without a teacher keep labels_v2 as is; notes.json records which teachers each scan has, so training can treat
  the missing names as unknown (partial labels), never as absent.
args: <labels_v2 dir> <out dir> [workers] [limit]"""
import os, sys, json, time, shutil, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r'E:\code\model-to-vrm\model_to_vrm\common')
from concurrent.futures import ProcessPoolExecutor
REPO = 'gardianofthedarkness/totalsegmentator-ct-v201'; SRC = 'ts_tasks_native'
ABD = ['pectoralis_major', 'rectus_abdominis', 'serratus_anterior', 'latissimus_dorsi', 'trapezius', 'external_oblique',
       'internal_oblique', 'erector_spinae', 'transversospinalis', 'psoas_major', 'quadratus_lumborum']   # class 2i+1 right, 2i+2 left
PARENT = {'erector_spinae': 'autochthon', 'transversospinalis': 'autochthon', 'psoas_major': 'iliopsoas'}
LEAN, MUSCLE = 3, 6

def ids_v2t(v2):
    v = dict(v2); k = 188
    for n in ABD:
        if n + '_left' in v: continue
        v[n + '_left'], v[n + '_right'] = k, k + 1; k += 2
    v['breast_left'], v['breast_right'] = k, k + 1; k += 2
    assert k < 255
    return v

def merge_teachers(L, abd, br, v2):
    from body_rectify import side_of
    v = ids_v2t(v2); out = L.copy(); notes = {}
    if abd is not None:
        for i, n in enumerate(ABD):
            for s, c in (('right', 2 * i + 1), ('left', 2 * i + 2)):
                m = abd == c
                if not m.any(): continue
                ok = (L == MUSCLE) | ((L == LEAN) if n not in ('trapezius', 'serratus_anterior') else False)
                if n in PARENT: ok = ok | (L == v[PARENT[n] + '_' + s])
                take = m & ok; out[take] = v[n + '_' + s]
                notes[n + '_' + s] = [round(float(take.sum()) * 3.375e-3, 1), round(float(take.sum()) / m.sum(), 3)]   # mL taken, share of the teacher's mask taken
    if br is not None:
        m = br == 1
        if m.any():
            sign, mid = side_of(L, v2); X = np.arange(L.shape[0])[:, None, None]
            left = (X > mid) if sign is not None and sign > 0 else (X < mid)
            take = m & np.isin(L, (1, 2, LEAN))
            out[take & left] = v['breast_left']; out[take & ~left] = v['breast_right']
            notes['breast'] = [round(float(take.sum()) * 3.375e-3, 1), round(float(take.sum()) / m.sum(), 3)]
    return out, notes, v

def one(args):
    c, src, out, tok, have = args
    from huggingface_hub import hf_hub_download
    tmp = os.path.join(out, '_tmp_' + c); os.makedirs(tmp, exist_ok=True)
    try:
        v2 = json.load(open(os.path.join(src, 'label_ids_v2.json')))['ids']
        L = np.load(os.path.join(src, c + '.npz'))['labels']
        get = lambda t: np.load(hf_hub_download(REPO, '%s/%s/%s.npz' % (SRC, t, c), repo_type='dataset', token=tok, local_dir=tmp))['labels'] if c in have[t] else None
        abd, br = get('abdominal_muscles'), get('breasts')
        for a in (abd, br):
            if a is not None and a.shape != L.shape: raise ValueError('grid %s vs %s' % (a.shape, L.shape))
        lab, notes, _ = merge_teachers(L, abd, br, v2)
        notes['teachers'] = [t for t in have if c in have[t]]
        np.savez_compressed(os.path.join(out, c + '.npz'), labels=lab)
        return c, notes
    except Exception as e: return c, 'failed: %s %s' % (type(e).__name__, str(e)[:200])
    finally: shutil.rmtree(tmp, ignore_errors=True)

if __name__ == '__main__':
    from vault import get
    from huggingface_hub import HfApi
    src, out = sys.argv[1:3]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 4; LIM = sys.argv[4] if len(sys.argv) > 4 else ''
    os.makedirs(out, exist_ok=True); tok = get('huggingface')
    files = HfApi(token=tok).list_repo_files(REPO, repo_type='dataset')
    have = {t: {f.rsplit('/', 1)[-1][:-4] for f in files if f.startswith('%s/%s/' % (SRC, t)) and f.endswith('.npz')} for t in ('abdominal_muscles', 'breasts')}
    allc = sorted(f[:-4] for f in os.listdir(src) if f.endswith('.npz')); done = {f[:-4] for f in os.listdir(out) if f.endswith('.npz')}
    todo = [c for c in allc if c not in done]
    if LIM: todo = LIM.split(',') if ',' in LIM or LIM.startswith('s') else todo[:int(LIM)]
    print(len(allc), 'scans;', len(done), 'done already;', len(todo), 'to do;', {t: len(h) for t, h in have.items()}, flush=True)
    npath = os.path.join(out, 'notes.json'); N = json.load(open(npath)) if os.path.exists(npath) else {}
    t0 = time.time()
    with ProcessPoolExecutor(W) as ex:
        for k, (c, n) in enumerate(ex.map(one, [(c, src, out, tok, have) for c in todo]), 1):
            N[c] = n
            if isinstance(n, str) or k % 25 == 0: print(k, c, n if isinstance(n, str) else '', '%.1f s per scan' % ((time.time() - t0) / k), flush=True)
            if k % 50 == 0: json.dump(N, open(npath, 'w'), indent=1)
    json.dump(N, open(npath, 'w'), indent=1)
    d = json.load(open(os.path.join(src, 'label_ids_v2.json'))); d['ids'] = ids_v2t(d['ids'])
    json.dump(d, open(os.path.join(out, 'label_ids_v2.json'), 'w'), indent=1)
    print('done', len(N), 'scans; failed', sum(isinstance(v, str) for v in N.values()), flush=True)
