"""Runs ON a Hugging Face CPU Job.  Mirrors one public ScienceDB dataset, unchanged, into a private HF dataset repo.
args: <repo> <dataSetId> <version> <root path> [only-substring,...]
env:  PART_GB (default 10: files bigger than this are stored as numbered byte parts, since HF refuses files over 50 GB),
      CONNS (parallel range requests, default 16), MAX_PARTS (stop after this many uploads; smoke tests).
Resumable: anything already in the repo is skipped.  Small files are MD5-checked against ScienceDB; split files get
per-part MD5s in manifest.json and a whole-file MD5 check when all parts are fetched in one run.
Join a split file with:  cat NAME.part000 NAME.part001 ... > NAME"""
# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "requests"]
# ///
import os, sys, json, time, hashlib, threading, requests
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi
api = HfApi(); t0 = time.time()
def log(*a): print('SM %6.0fs' % (time.time() - t0), *a, flush=True)
repo, dsid, ver, root = sys.argv[1:5]
only = [s for s in (sys.argv[5].split(',') if len(sys.argv) > 5 else []) if s]
PART = int(float(os.environ.get('PART_GB', '10')) * 1e9); CONNS = int(os.environ.get('CONNS', '16'))
MAX_PARTS = int(os.environ.get('MAX_PARTS', '0')); CHUNK = 64 << 20
LIST = 'https://www.scidb.cn/api/gin-sdb-filetree/public/file/childrenFileListByPath'
DL = 'https://download.scidb.cn/download?fileId=%s&dataSetType=personal&fileName=%s'

def ls(path):
    r = requests.post(LIST, json={'datasetId': dsid, 'version': ver, 'path': path, 'lastFileName': '', 'pageSize': 500}, timeout=60)
    out = []
    for f in r.json()['data']:
        out += ls(f['path']) if f['dir'] else [f]
    return out

def fetch_range(url, a, b, fh, lock):
    """bytes a..b inclusive into fh at offset a, retrying."""
    pos = a
    for attempt in range(30):
        try:
            with requests.get(url, headers={'Range': 'bytes=%d-%d' % (pos, b)}, stream=True, timeout=120) as r:
                if r.status_code != 206: raise IOError('status %d' % r.status_code)
                for blk in r.iter_content(1 << 20):
                    with lock: fh.seek(pos); fh.write(blk)
                    pos += len(blk)
            if pos == b + 1: return
            raise IOError('short read')
        except Exception as e:
            time.sleep(min(60, 2 ** min(attempt, 6)))
    raise IOError('range %d-%d failed' % (a, b))

def fetch(url, a, b, dest):
    n = b - a + 1
    with open(dest, 'wb') as fh:
        fh.truncate(n)
    lock = threading.Lock(); t = time.time()
    with open(dest, 'r+b') as fh, ThreadPoolExecutor(CONNS) as ex:
        class Off:  # writes go to offset relative to this part
            def __init__(s, f, base): s.f, s.base = f, base
            def seek(s, p): s.f.seek(p - s.base)
            def write(s, d): s.f.write(d)
        o = Off(fh, a)
        list(ex.map(lambda s: fetch_range(url, s, min(s + CHUNK - 1, b), o, lock), range(a, b + 1, CHUNK)))
    assert os.path.getsize(dest) == n
    return n / max(time.time() - t, 1e-6)

def md5file(p, h=None):
    h = h or hashlib.md5()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(16 << 20), b''): h.update(blk)
    return h

have = set(api.list_repo_files(repo, repo_type='dataset'))
man = json.load(open(api.hf_hub_download(repo, 'manifest.json', repo_type='dataset'))) if 'manifest.json' in have else {}
files = [f for f in ls('/%s/%s' % (ver, root)) if not only or any(s in f['fileName'] for s in only)]
log('%d files, %.2f GB, %d already-held paths' % (len(files), sum(f['size'] for f in files) / 1e9, len(have)))
uploads = 0; os.makedirs('/tmp/sm', exist_ok=True)
for f in files:
    rel = f['path'].split('/%s/' % ver, 1)[1]; url = DL % (f['id'], f['fileName']); size = f['size']
    nparts = 1 if size <= PART else -(-size // PART)
    ent = man.setdefault(rel, {'size': size, 'md5': f['md5'], 'parts': nparts, 'part_bytes': PART if nparts > 1 else size, 'part_md5': {}})
    whole = hashlib.md5(); whole_ok = True
    for i in range(nparts):
        name = rel if nparts == 1 else '%s.part%03d' % (rel, i)
        if name in have: whole_ok = False; continue
        if MAX_PARTS and uploads >= MAX_PARTS: log('MAX_PARTS reached'); whole_ok = False; break
        a = i * PART; b = min(size, a + PART) - 1; tmp = '/tmp/sm/part'
        speed = fetch(url, a, b, tmp)
        pm = md5file(tmp).hexdigest()
        if nparts == 1 and f['md5'] and pm != f['md5']: raise SystemExit('MD5 mismatch on %s' % rel)
        if nparts > 1 and whole_ok: md5file(tmp, whole)
        ent['part_md5'][name] = pm
        api.upload_file(path_or_fileobj=tmp, path_in_repo=name, repo_id=repo, repo_type='dataset', commit_message='mirror ' + name)
        os.remove(tmp); uploads += 1; have.add(name)
        log('%s  %.2f GB at %.1f MB/s' % (name, (b - a + 1) / 1e9, speed / 1e6))
        api.upload_file(path_or_fileobj=json.dumps(man, indent=1).encode(), path_in_repo='manifest.json', repo_id=repo, repo_type='dataset', commit_message='manifest')
    if nparts > 1 and whole_ok:
        ok = whole.hexdigest() == f['md5']; ent['whole_md5_checked'] = ok; log('%s whole-file MD5 %s' % (rel, 'OK' if ok else 'MISMATCH'))
        api.upload_file(path_or_fileobj=json.dumps(man, indent=1).encode(), path_in_repo='manifest.json', repo_id=repo, repo_type='dataset', commit_message='manifest')
log('done: %d uploads' % uploads)
