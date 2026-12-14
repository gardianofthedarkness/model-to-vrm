# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "scipy", "torch", "edt"]
# ///
"""C3 of plan-body-compartments, step 1: covered copies of the body-units scans (body_covers.py) and their codes.

Per training scan COPIES_TRAIN (2) covered copies, per validation scan COPIES_VAL (1), each on the scan's grid extended
by the measured reach (data/cover_measure_v1.json: ceil(99th percentile reach / 16 mm) tokens per side; none below
the body, where every scan ends at the scanner's edge). CPU workers make the covers and the copies' token fields; the
main process encodes each extended node grid with the units autoencoder (the same tiled encoding as t3_encode_job), so
the new cells' codes are the autoencoder's own. MODE=covers runs the CPU part only (copies without tok/grid), MODE=encode
adds the codes later on a GPU, MODE=all (default) does both. Writes <OUT>/<case>~c<k>.npz:
  idx feat (66: the cache's 65 + hint) shell seg segpos skel pad  as the cache, on the extended grid
  tok (N, 64) float16                                            the generator's targets
  cover (packed bits), shape                                     validation copies only, for scoring (with grid
  grid (8, ...) float16                                          (the extended code grid) for decoding)
and <OUT>/index.json (per copy: kinds, cover litres, tokens). Uploads every 20 minutes and at the end; a case whose
copies are already in the repo is skipped. env: MODE, COMMIT, CACHE (body_units_v1), CODES (codes_t2u, for the split),
AE (t2u_ae/8_set_rk8/ae.pt), OUT (cov_v1), COPIES_TRAIN, COPIES_VAL, PROCS (cpu count), NCASES (smoke), LOCAL (cache
dir; LOCAL_CODES, AE as a path; no upload), CODE_DIR. args: <repo>"""
import os, sys, json, time, zlib, threading, urllib.request, numpy as np
t0 = time.time()
E = lambda k, d: type(d)(os.environ.get(k, d))
def log(*a): print('C3P %6.0fs' % (time.time() - t0), *a, flush=True)
if os.environ.get('CODE_DIR'): sys.path.insert(0, os.environ['CODE_DIR'])                # spawned workers import body_covers from there

def work(a):
    """one case: its covered copies (no codes yet) -> tmp files; returns what the main process needs"""
    case, n, cdir, out, M, pad, val = a
    import body_covers as bc
    from body_depth import outline_depth
    I = json.load(open(os.path.join(cdir, 'index.json'))); z = np.load(os.path.join(cdir, case + '.npz'))
    B = bc.Body(z['nodes'], I['outside'], I['none'], pad, z['idx'], z['seg'], I['segments']); res = []
    for k in range(n):
        rng = np.random.default_rng([zlib.crc32(case.encode()), k])
        d, cover, kinds = bc.covered_copy(B, z, rng, M)
        dep, foot = outline_depth((B.body | cover)[::2, ::2, ::2], d['idx']); d['dep'] = dep.astype(np.float16); d['foot'] = foot.astype(np.float16)   # depth below the covered outline: what a clothed character's input gives
        if val: d['cover'] = np.packbits(cover); d['shape'] = np.array(cover.shape)
        f = os.path.join(out, '%s~c%d' % (case, k)); np.savez_compressed(f + '.tmp.npz', **d); os.replace(f + '.tmp.npz', f + '.npz')
        res.append(dict(copy='%s~c%d' % (case, k), kinds=kinds, cover_litres=round(float(cover.sum()) * 8e-6, 3), tokens=int(len(d['idx'])), cached_tokens=int(len(z['idx']))))
    return case, res

if __name__ == '__main__':
    repo = sys.argv[1] if len(sys.argv) > 1 else None; LOCAL = os.environ.get('LOCAL'); C_ = os.environ.get('COMMIT', 'main'); OUT = E('OUT', 'cov_v1'); os.makedirs(OUT, exist_ok=True)
    if not os.environ.get('CODE_DIR'):
        os.makedirs('code/data', exist_ok=True); raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C_
        for f in ('tvae.py', 'body_ae.py', 'body_covers.py', 'body_cache.py', 'body_depth.py', 'jobs/t3_encode_job.py', 'data/cover_measure_v1.json'): urllib.request.urlretrieve(raw + f, 'code/' + os.path.basename(f) if f.startswith('jobs/') else 'code/' + f)
        os.environ['CODE_DIR'] = os.path.abspath('code')
    sys.path.insert(0, os.environ['CODE_DIR'])
    M = json.load(open(os.path.join(os.environ['CODE_DIR'], 'data', 'cover_measure_v1.json')))
    R = int(np.ceil(M['reach_mm_q99'] / 16.0)); pad = [[R, R], [R, R], [0, R]]
    CACHE, CODES = E('CACHE', 'body_units_v1'), E('CODES', 'codes_t2u')
    if LOCAL: cdir, kdir, aef = LOCAL, E('LOCAL_CODES', ''), E('AE', '')
    else:
        from huggingface_hub import snapshot_download, hf_hub_download
        root = snapshot_download(repo, repo_type='dataset', allow_patterns=[CACHE + '/*', CODES + '/stats.json'], max_workers=16)
        cdir, kdir = os.path.join(root, CACHE), os.path.join(root, CODES); aef = hf_hub_download(repo, E('AE', 't2u_ae/8_set_rk8/ae.pt'), repo_type='dataset')
    st = json.load(open(os.path.join(kdir, 'stats.json'))); tr, va = st['train'], st['val']
    if E('NCASES', 0): tr, va = tr[:E('NCASES', 0)], va[:max(1, E('NCASES', 0) // 2)]
    NTR, NVA = E('COPIES_TRAIN', 2), E('COPIES_VAL', 1)
    todo = [(c, NTR, False) for c in tr] + [(c, NVA, True) for c in va]
    MODE = E('MODE', 'all')                                                              # covers (CPU only) | encode (codes for copies made earlier) | all
    have = set()
    if repo and not LOCAL:
        from huggingface_hub import HfApi
        fl = set(HfApi().list_repo_files(repo, repo_type='dataset'))
        if OUT + '/index.json' in fl: hf_hub_download(repo, OUT + '/index.json', repo_type='dataset', local_dir='.')
        have = {c for c, n, _ in todo if all('%s/%s~c%d.npz' % (OUT, c, k) in fl for k in range(n))}
        if MODE == 'encode' and have: snapshot_download(repo, repo_type='dataset', allow_patterns=[OUT + '/*'], local_dir='.', max_workers=16)
    stop = threading.Event()
    def upload():
        from huggingface_hub import HfApi
        HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='C3 covered copies (%s)' % MODE, ignore_patterns=['*.tmp.npz'])
    def uploader():
        while not stop.wait(1200):
            if LOCAL or not repo or MODE == 'encode': continue                                # encode rewrites files in place: a mid-upload rewrite left a broken file on the hub
            try: upload()
            except Exception as ex: log('upload failed', type(ex).__name__)
    threading.Thread(target=uploader, daemon=True).start()
    idxf = os.path.join(OUT, 'index.json'); INDEX = json.load(open(idxf)) if os.path.exists(idxf) else dict(measure=M, pad_tokens=pad, copies={})
    import body_covers as bc
    I = json.load(open(os.path.join(cdir, 'index.json'))); NT = len(I['target_leaves'])
    if MODE in ('encode', 'all'):
        import torch
        from body_ae import BodyAE, reconstruct
        from t3_encode_job import group
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'; AMP = torch.bfloat16 if dev == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
        ck = torch.load(aef, map_location=dev, weights_only=False)
        ae = BodyAE(ck['NT'], ck['nout'], C=ck['C'], P=ck['P'], d=ck['d'], depth=ck['depth'], curve=ck['curve'], nref=ck.get('nref', 1)).to(dev); ae.load_state_dict(ck['state_dict']); ae.eval()
    def encode(case, copies):
        """codes of the case's extended grid; added to each copy file that has none yet"""
        fs = [os.path.join(OUT, c + '.npz') for c in copies]; fs = [f for f in fs if os.path.exists(f) and 'tok' not in np.load(f).files]
        if not fs: return 0
        Q = bc.extend(np.load(os.path.join(cdir, case + '.npz'))['nodes'], I['outside'], I['none'], pad)
        with torch.no_grad(): grid = reconstruct(ae, Q, NT, I['none'], dev=dev, amp=AMP, codes_only=True)[0].numpy()
        for f in fs:
            d = dict(np.load(f)); d['tok'] = group(grid, d['idx']).astype(np.float16)
            if 'cover' in d: d['grid'] = grid.astype(np.float16)
            np.savez_compressed(f[:-4] + '.tmp.npz', **d); os.replace(f[:-4] + '.tmp.npz', f)
        return len(fs)
    done = 0
    if MODE in ('covers', 'all'):
        todo = [t for t in todo if t[0] not in have and not all(os.path.exists(os.path.join(OUT, '%s~c%d.npz' % (t[0], k))) for k in range(t[1]))]
        log('mode', MODE, 'pad (tokens)', pad, 'cases to do', len(todo), 'already in the repo', len(have))
        import multiprocessing as mp
        os.environ['EDT_PAR'] = '1'; PROCS = E('PROCS', os.cpu_count() or 4)
        with mp.get_context('spawn').Pool(PROCS) as pool:
            for case, res in pool.imap_unordered(work, [(c, n, cdir, OUT, M, pad, v) for c, n, v in todo]):
                for r in res: INDEX['copies'][r['copy']] = r
                if MODE == 'all': encode(case, [r['copy'] for r in res])
                done += 1
                if done % 25 == 0 or done == len(todo):
                    json.dump(INDEX, open(idxf, 'w'), indent=1); cl = [r['cover_litres'] for r in INDEX['copies'].values()]
                    log('done %d of %d | cover litres median %.2f, empty %d of %d copies | %.1f s per case' % (done, len(todo), np.median(cl), sum(c == 0 for c in cl), len(cl), (time.time() - t0) / done))
    else:
        log('mode encode: cases', len(todo))
        for c, n, _ in todo:
            done += encode(c, ['%s~c%d' % (c, k) for k in range(n)])
            if done and done % 100 == 0: log('encoded copies', done)
        log('encoded copies', done)
    stop.set(); json.dump(INDEX, open(idxf, 'w'), indent=1)
    if repo and not LOCAL:
        for k in range(5):
            try: upload(); break
            except Exception as ex: log('upload retry', k, type(ex).__name__); time.sleep(60)
        from huggingface_hub import HfApi                                                    # check: every local copy is on the hub at its local size; re-send the rest
        api = HfApi()
        for k in range(3):
            hub = {x.path.split('/')[-1]: x.size for x in api.list_repo_tree(repo, OUT, repo_type='dataset', recursive=True) if hasattr(x, 'size')}
            diff = [f for f in os.listdir(OUT) if f.endswith('.npz') and not f.endswith('.tmp.npz') and hub.get(f) != os.path.getsize(os.path.join(OUT, f))]
            log('hub check: copies differing from local', len(diff), diff[:5])
            if not diff: break
            from huggingface_hub import CommitOperationAdd
            for i in range(0, len(diff), 200):
                api.create_commit(repo, [CommitOperationAdd(OUT + '/' + f, os.path.join(OUT, f)) for f in diff[i:i + 200]], repo_type='dataset', commit_message='C3 covered copies: re-sent %d' % len(diff[i:i + 200]))
    log('C3 prep done')
