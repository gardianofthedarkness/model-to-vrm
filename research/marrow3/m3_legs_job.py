"""MARROW 3.0 stage S0 (legs): cut leg sections for every adult ENHANCE.PET scan and store them in the private data set.
Runs on a Colab CPU runtime. Reads single scans out of the mirror's split zip by range reads; resumes from what is stored.
python m3_legs_job.py <private dataset repo> <order.json> [workers]"""
import sys, os, io, json, time, zipfile, gzip, traceback, numpy as np
from multiprocessing import Pool
OUT = 'm3_legs_v1'; W = '/content/m3'
def setup():
    from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
    tok = os.environ['HF_TOKEN']; api = HfApi(token=tok); mirror = '%s/enhance-pet-1.6k' % api.whoami()['name']
    return tok, api, mirror
class Cat(io.RawIOBase):
    def __init__(s, fs, base, m): s.fs, s.base, s.n, s.pb, s.size, s.pos, s.f = fs, base, m['parts'], m['part_bytes'], m['size'], 0, {}
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.pos
    def seek(s, o, w=0): s.pos = o if w == 0 else (s.pos + o if w == 1 else s.size + o); return s.pos
    def readinto(s, b):
        if s.pos >= s.size: return 0
        i = s.pos // s.pb; off = s.pos - i * s.pb
        if i not in s.f: s.f[i] = s.fs.open('%s.part%03d' % (s.base, i), 'rb', block_size=8 << 20)
        f = s.f[i]; f.seek(off); d = f.read(min(len(b), s.pb - off, s.size - s.pos)); b[:len(d)] = d; s.pos += len(d); return len(d)
G = {}
def init():
    import nibabel as nib
    from huggingface_hub import HfFileSystem
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import leg_chain, enhance_io
    tok, api, mirror = setup(); fs = HfFileSystem(token=tok); man = json.load(open(W + '/manifest.json')); pre = 'ENHANCE-PET_1.6k/imaging-data/'
    G.update(LC=leg_chain, IO=enhance_io, nib=nib, N=enhance_io.names_pb(open(W + '/ENHANCE-PET_1.6k/labels.json').read()),
             Z={g: zipfile.ZipFile(W + '/' + pre + 'ground-truth/%s.zip' % g) for g in ('Peripheral-Bones', 'Vertebrae', 'Ribs')},
             C={k: zipfile.ZipFile(io.BufferedReader(Cat(fs, 'datasets/%s/%simages/%s.zip' % (mirror, pre, k), man[pre + 'images/%s.zip' % k]), buffer_size=8 << 20)) for k in ('CT_0001-1000', 'CT_1001-1683')})
def one(pid):
    t = time.time()
    try:
        LC, IO, nib = G['LC'], G['IO'], G['nib']
        pb, Ap = IO.label(G['Z']['Peripheral-Bones'], 'Peripheral-Bones', pid)
        idx = {v: k for k, v in G['N'].items()}
        if not ((pb == idx['femur_left']).any() or (pb == idx['femur_right']).any()): return pid, 'no femur', 0
        key = 'CT_0001-1000' if pid <= 1000 else 'CT_1001-1683'
        raw = G['C'][key].read('%s/%04d.nii.gz' % (key[3:], pid))
        im = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(gzip.decompress(raw))); del raw
        ct = np.asarray(im.dataobj, dtype=np.int16); A = im.affine
        if pb.shape != ct.shape or not np.allclose(Ap, A, atol=1e-2): return pid, 'grid mismatch %s %s' % (pb.shape, ct.shape), 0
        vt, _ = IO.label(G['Z']['Vertebrae'], 'Vertebrae', pid); rb, _ = IO.label(G['Z']['Ribs'], 'Ribs', pid)
        arrays, meta = LC.cut_legs(ct, A, pb, vt, rb, G['N'])
        if not arrays: return pid, 'nothing cut', 0
        meta['spacing'] = [float(x) for x in np.sqrt((A[:3, :3] ** 2).sum(0))]; meta['shape'] = list(ct.shape)
        np.savez_compressed(W + '/out/%04d.npz' % pid, **arrays); json.dump(meta, open(W + '/out/%04d.json' % pid, 'w'))
        return pid, 'ok ' + ' '.join(sorted(arrays)), time.time() - t
    except Exception as e:
        return pid, 'ERROR %s: %s | %s' % (type(e).__name__, str(e)[:160], traceback.format_exc().splitlines()[-2][:160]), 0
if __name__ == '__main__':
    repo, order = sys.argv[1], json.load(open(sys.argv[2])); nw = int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count()
    from huggingface_hub import snapshot_download
    tok, api, mirror = setup(); os.makedirs(W + '/out', exist_ok=True)
    snapshot_download(mirror, repo_type='dataset', token=tok, local_dir=W, allow_patterns=['manifest.json', '*labels.json', '*Peripheral-Bones.zip', '*Vertebrae.zip', '*Ribs.zip'])
    have = {f.split('/')[-1][:4] for f in api.list_repo_files(repo, repo_type='dataset') if f.startswith(OUT + '/') and f.endswith('.json') and 'log' not in f}
    todo = [p for p in order if '%04d' % p not in have]; print('workers', nw, 'stored', len(have), 'to do', len(todo), flush=True)
    log = {}; t0 = time.time(); n = 0
    def flush():
        # one small log file per store: the Hub refuses a plain file once it grows past its line limit
        json.dump({k: log[k] for k in list(log)[flush.done:]}, open(W + '/out/_log_%d_%04d.json' % (int(t0), n), 'w')); flush.done = len(log)
        api.upload_folder(folder_path=W + '/out', path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='m3 legs')
        for f in os.listdir(W + '/out'): os.remove(W + '/out/' + f)
    flush.done = 0
    with Pool(nw, initializer=init) as P:
        for pid, msg, dt in P.imap_unordered(one, todo):
            n += 1; log[pid] = msg; print(n, len(todo), pid, msg, '%.0fs' % dt, 'elapsed %.0f min' % ((time.time() - t0) / 60), flush=True)
            if n % 24 == 0: flush()
    flush(); print('done', n, 'errors', sum(m.startswith('ERROR') for m in log.values()), flush=True)
