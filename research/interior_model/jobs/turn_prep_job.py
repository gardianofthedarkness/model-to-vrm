# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "scipy", "torch"]
# ///
"""Plan v9 4i (user, 2026-12-13): turned arm crops for direction-aware training (body_turn.py).

Every training scan holding an arm (body_turn.arms) gives KTRAIN (4) copies of each arm crop, turned by uniform random
rotations whose arm direction falls outside the held-out cone (within CONE_DEG of the grid's left-right axis: where a
T-pose arm lies). Every validation scan's arm gives KVAL (3) copies inside the cone and KVAL outside. Each copy is
tokenised as the cache (cut faces are not skin), given its depth, and encoded with the frozen autoencoder.
Arms are rare (body_turn.arms: 59 of 1,226 scans) and validation has two scans with one, so every HOLD-th (4)
training scan with an arm is held out too and treated as validation here (index.json: held).
Writes <OUT>/<scan>~<side>~t<k>.npz: idx, feat, shell, seg, segpos, skel, dep, foot, tok (N, 64), R; validation copies
also nodes and grid (for decoding and scoring). <OUT>/index.json: copies {name: scan, side, cone, dir (turned arm
direction), cm, split}, natural_cone (training scans whose own arm lies in the cone), counts, and the encoder check
(an unturned scan encoded again against its stored codes).
env: COMMIT, CACHE (body_units_v1), CODES (codes_t2u), AE (t2u_ae_nz/8_set_rk8n/ae.pt), OUT (turn_v1), KTRAIN, KVAL,
PAR (processes), CONE (held-out half-angle in degrees, 30), ARM_CACHE (repo folder whose labels locate the arms when CACHE is a merged copy; local: ARM_CACHE_DIR), HOLD, ONLY (comma list of scans: smoke), NSCAN (first N scans of each split: smoke), LOCAL / LOCAL_CODES / AE as paths (local run, no upload).
args: <repo>"""
import os, sys, json, time, urllib.request, numpy as np
from concurrent.futures import ProcessPoolExecutor
t0 = time.time()
E = lambda k, d: type(d)(os.environ.get(k, d))
def log(*a): print('TP %6.0fs' % (time.time() - t0), *a, flush=True)
G = {}

def _init(cdir, code_dir, out):
    sys.path.insert(0, code_dir); import body_turn as bt
    bt.CONE_DEG = float(os.environ.get('CONE', bt.CONE_DEG))                               # CONE: half-angle of the held-out region (second test: 60)
    I = json.load(open(os.path.join(cdir, 'index.json'))); G.update(bt=bt, cdir=cdir, I=I, out=out)
    ad = os.environ.get('ARM_CACHE_DIR'); G.update(adir=ad, Ia=json.load(open(os.path.join(ad, 'index.json'))) if ad else I)   # ARM_CACHE: arms are found on that cache's labels (a merged cache has no arm-bone unit), crops cut from CACHE

def _one(a):
    c, split, ktrain, kval, held = a; bt, I = G['bt'], G['I']; segs = I['segments']
    z = np.load(os.path.join(G['cdir'], c + '.npz')); z = {k: z[k] for k in ('nodes', 'idx', 'seg', 'segpos', 'skel')}
    import zlib; rng = np.random.default_rng(zlib.crc32(c.encode())); rows = {}; nat = False
    za = z
    if G['adir']:
        with np.load(os.path.join(G['adir'], c + '.npz')) as q: za = dict(z, nodes=q['nodes'])
    ALL = os.environ.get('TRAIN_ALL') == '1'; LIMBS = ('humerus', 'femur') if os.environ.get('LEGS') == '1' and split == 'train' else ('humerus',)   # TRAIN_ALL: training copies in every direction (no held-out region: the final recipe); LEGS: training scans' legs too
    fr = bt.arm_frames(za, segs, G['Ia'])[0]                                               # the arms' frames from the labels that can locate them; a leg keeps the cache's femur frame
    for limb, side, ii, d, ln in [(lb,) + a for lb in LIMBS for a in bt.arms(za, segs, G['Ia'], lb)]:
        nat = nat or (bt.in_cone(d) and not ALL and limb == 'humerus')
        if split == 'train' and held < 0: rows[limb + '~' + side] = None; continue   # first pass: which training scans hold an arm (or, with LEGS, a leg)
        plan = [False] * ktrain if split == 'train' else [True] * kval + [False] * kval
        for k, cone in enumerate(plan):
            name = '%s~%s~t%d' % (c, side[0] if limb == 'humerus' else 'leg' + side[0], k); f = os.path.join(G['out'], name + '.npz'); R = bt.random_turn(rng) if ALL and split == 'train' else bt.draw_turn(rng, d, cone)
            if not os.path.exists(f) and not os.path.exists(f + '.cpu.npz'):
                T = bt.turned(z, ii, R, segs, I, fr)
                if len(T['idx']) < 16: continue
                np.savez_compressed(f + '.cpu.tmp.npz', **T); os.replace(f + '.cpu.tmp.npz', f + '.cpu.npz')
            rows[name] = dict(scan=c, limb=limb, side=side, cone=bool(cone), dir=[round(float(x), 4) for x in R @ d], cm=round(ln, 1), split=split)
    return c, rows, nat

if __name__ == '__main__':
    repo = sys.argv[1] if len(sys.argv) > 1 else None; LOCAL = os.environ.get('LOCAL'); C_ = os.environ.get('COMMIT', 'main')
    CACHE, CODES, OUT = E('CACHE', 'body_units_v1'), E('CODES', 'codes_t2u'), E('OUT', 'turn_v1'); os.makedirs(OUT, exist_ok=True)
    if not os.environ.get('CODE_DIR'):
        os.makedirs('code/jobs', exist_ok=True); raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C_
        for f in ('tvae.py', 'body_ae.py', 'body_turn.py', 'body_coords.py', 'body_cache.py', 'body_depth.py', 'jobs/t3_encode_job.py'): urllib.request.urlretrieve(raw + f, 'code/' + f)
        os.environ['CODE_DIR'] = os.path.abspath('code')
    CD = os.environ['CODE_DIR']; sys.path[:0] = [CD, os.path.join(CD, 'jobs')]
    import torch
    from body_ae import BodyAE, reconstruct
    from t3_encode_job import group
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; AMP = torch.bfloat16 if dev == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    if LOCAL: cdir, kdir, aef = LOCAL, E('LOCAL_CODES', ''), E('AE', '')
    else:
        from huggingface_hub import hf_hub_download, snapshot_download
        root = snapshot_download(repo, repo_type='dataset', allow_patterns=[CACHE + '/*', CODES + '/stats.json'] + ([os.environ['ARM_CACHE'] + '/*'] if os.environ.get('ARM_CACHE') else []), max_workers=16); cdir, kdir = os.path.join(root, CACHE), os.path.join(root, CODES)
        if os.environ.get('ARM_CACHE'): os.environ['ARM_CACHE_DIR'] = os.path.join(root, os.environ['ARM_CACHE'])
        aef = hf_hub_download(repo, E('AE', 't2u_ae_nz/8_set_rk8n/ae.pt'), repo_type='dataset')
    I = json.load(open(os.path.join(cdir, 'index.json'))); NT = len(I['target_leaves']); NONE = I['none']; st = json.load(open(os.path.join(kdir, 'stats.json')))
    have = lambda c: os.path.exists(os.path.join(cdir, c + '.npz')); N = E('NSCAN', 0)
    tr = [c for c in st['train'] if have(c)]; va = [c for c in st['val'] if have(c)]
    if N: tr, va = tr[:N], va[:N]
    ONLY = [c for c in os.environ.get('ONLY', '').split(',') if c]
    if ONLY: tr = [c for c in tr if c in ONLY]; va = [c for c in va if c in ONLY]
    with ProcessPoolExecutor(E('PAR', 4), initializer=_init, initargs=(cdir, CD, OUT)) as ex: first = {c: rows for c, rows, _ in ex.map(_one, [(c, 'train', 0, 0, -1) for c in tr], chunksize=4) if rows}
    armed = sorted(c for c, r in first.items() if any(k.startswith('humerus') for k in r)); legged = sorted(c for c, r in first.items() if any(k.startswith('femur') for k in r) and c not in armed)   # LEGS: scans with a leg and no arm give leg crops too (2026-12-14: the first run listed arm scans only and made no leg crop)
    held = armed[::E('HOLD', 4)]                                                            # arms are rare (A16), validation has 2 scans with one: every HOLD-th training scan with an arm is held out for the test
    log('training scans with an arm', len(armed), '| with a leg and no arm', len(legged), '| held out for the test', len(held), held[:6])
    jobs = [(c, 'train', E('KTRAIN', 4), E('KVAL', 3), 0) for c in armed + legged if c not in held] + [(c, 'val', E('KTRAIN', 4), E('KVAL', 3), 0) for c in held + va]
    log('scans: train %d val %d; processes %d' % (len(tr), len(va), E('PAR', 4))); copies = {}; nat = []
    with ProcessPoolExecutor(E('PAR', 4), initializer=_init, initargs=(cdir, CD, OUT)) as ex:
        for i, (c, rows, nc) in enumerate(ex.map(_one, jobs, chunksize=2)):
            copies.update(rows)
            if nc and c in set(tr) and c not in held: nat.append(c)
            if i % 100 == 0: log('turned', i, 'of', len(jobs), 'scans; copies', len(copies))
    copies = {n: v for n, v in copies.items() if os.path.exists(os.path.join(OUT, n + '.npz')) or os.path.exists(os.path.join(OUT, n + '.npz.cpu.npz'))}
    log('copies', len(copies), 'train', sum(v['split'] == 'train' for v in copies.values()), 'val in cone', sum(v['split'] == 'val' and v['cone'] for v in copies.values()), 'val outside', sum(v['split'] == 'val' and not v['cone'] for v in copies.values()), '| training scans with their own arm in the cone', len(nat))
    ck = torch.load(aef, map_location=dev, weights_only=False)
    ae = BodyAE(ck['NT'], ck['nout'], C=ck['C'], P=ck['P'], d=ck['d'], depth=ck['depth'], curve=ck['curve'], nref=ck.get('nref', 1)).to(dev); ae.load_state_dict(ck['state_dict']); ae.eval()
    check = None
    kf = os.path.join(kdir, tr[0] + '.npz')
    if os.path.exists(kf) or not LOCAL:                                                  # the encoder must be the one the stored codes came from
        if not os.path.exists(kf): kf = hf_hub_download(repo, '%s/%s.npz' % (CODES, tr[0]), repo_type='dataset')
        z = np.load(os.path.join(cdir, tr[0] + '.npz')); g, _ = reconstruct(ae, z['nodes'], NT, NONE, dev=dev, amp=AMP, codes_only=True)
        a = group(g.numpy(), z['idx']).astype(np.float32); b = np.load(kf)['tok'].astype(np.float32); sd = np.array(st['std'], np.float32)
        check = dict(scan=tr[0], rms_in_spreads=float(np.sqrt((((a - b) / sd) ** 2).mean()))); log('encoder check against stored codes: rms difference %.4f spreads' % check['rms_in_spreads'])
    for i, (n, v) in enumerate(sorted(copies.items())):
        f = os.path.join(OUT, n + '.npz')
        if os.path.exists(f): continue
        with np.load(f + '.cpu.npz') as z: T = {k: z[k] for k in z.files}
        g, _ = reconstruct(ae, T['nodes'], NT, NONE, dev=dev, amp=AMP, codes_only=True); g = g.numpy(); T['tok'] = group(g, T['idx']).astype(np.float16)
        if v['split'] == 'val': T['grid'] = g.astype(np.float16)
        else: del T['nodes']
        np.savez_compressed(f + '.tmp.npz', **T); os.replace(f + '.tmp.npz', f); os.remove(f + '.cpu.npz')
        if i % 200 == 0: log('encoded', i, 'of', len(copies), n, 'tokens', len(T['idx']))
    import body_turn as bt
    bt.CONE_DEG = float(os.environ.get('CONE', bt.CONE_DEG))
    json.dump(dict(copies=copies, natural_cone=sorted(nat), held=held, arm_scans_train=armed, leg_scans_train=legged, cone_deg=bt.CONE_DEG, min_cm=bt.MIN_CM, margin_tokens=bt.MARGIN, encoder_check=check, autoencoder=E('AE', 't2u_ae_nz/8_set_rk8n/ae.pt'),
                   tokens_train=int(sum(len(np.load(os.path.join(OUT, n + '.npz'))['idx']) for n, v in copies.items() if v['split'] == 'train'))), open(os.path.join(OUT, 'index.json'), 'w'), indent=1)
    if repo and not LOCAL:
        from huggingface_hub import HfApi
        for k in range(5):
            try: HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='turned arm crops (plan v9 4i)', ignore_patterns=['*.tmp*', '*.cpu.npz']); break
            except Exception as ex: log('upload retry', k, type(ex).__name__); time.sleep(60)
    log('DONE')
