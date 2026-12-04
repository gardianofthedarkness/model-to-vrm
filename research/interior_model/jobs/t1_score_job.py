"""Scoring of body autoencoder runs on a CPU machine (a Colab CPU runtime), apart from the GPU training job: the training
job (t1_ae_job.py) saves each arm's validation reconstructions as <OUT>/<arm>/pred_val/<scan>.npz, and this job runs the
per-structure scores (t1_eval.py) and the pieces breakdown (t1_islands.py) on them, with no model and no GPU.
usage: t1_score_job.py <hf dataset repo>
env: COMMIT (code version), CACHE (body_cache_v1), OUT (the training run's folder in the repo, e.g. t1c_ae),
ARMS (arm folder names, e.g. 64_set_rc,64_set_rk; default: every arm folder with pred_val), NISL (scans for the pieces
breakdown; default all validation scans), WORKERS (default: all CPUs). Writes <OUT>/eval_val_cpu.json and
<OUT>/t1_islands_<arm>.json and uploads them to the repo."""
import os, sys, json, time, subprocess, urllib.request

def log(*a): print('T1S %.0fs' % (time.time() - T0), *a, flush=True)
T0 = time.time()
E = lambda k, d: os.environ.get(k, d)

if __name__ == '__main__':
    repo = sys.argv[1]; C_ = E('COMMIT', 'main'); CACHE = E('CACHE', 'body_cache_v1'); OUT = E('OUT', 't1c_ae')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'edt', 'connected-components-3d', 'scikit-image', 'scipy'], check=True)
    os.makedirs('code', exist_ok=True); raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C_
    for f in ('t1_eval.py', 't1_islands.py'): urllib.request.urlretrieve(raw + f, os.path.join('code', f))
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    fl = HfApi().list_repo_files(repo, repo_type='dataset')
    have = sorted({f.split('/')[1] for f in fl if f.startswith(OUT + '/') and '/pred_val/' in f})
    arms = [a for a in E('ARMS', ','.join(have)).split(',') if a]; miss = [a for a in arms if a not in have]
    if miss: log('no saved reconstructions for', miss); arms = [a for a in arms if a in have]
    sp = json.load(open(hf_hub_download(repo, OUT + '/split.json', repo_type='dataset')))
    root = snapshot_download(repo, repo_type='dataset', max_workers=16, local_dir=os.path.abspath('score_data'), allow_patterns=['%s/%s.npz' % (CACHE, c) for c in sp['train'] + sp['val']] + [CACHE + '/index.json', OUT + '/split.json']
                             + ['%s/%s/result.json' % (OUT, a) for a in arms] + ['%s/%s/pred_val/*' % (OUT, a) for a in arms])
    log('data in', root, 'arms', arms, 'train', len(sp['train']), 'val', len(sp['val']))
    D = os.path.join(root, OUT); env = dict(os.environ, PRED='1', CACHE_DIR=os.path.join(root, CACHE), AE_ROOT=D, SPLITS='val', OUTNAME='eval_val_cpu.json', WORKERS=E('WORKERS', str(os.cpu_count())))
    subprocess.run([sys.executable, '-u', os.path.join('code', 't1_eval.py'), D] + arms, env=env, check=True); log('scores done')
    for a in arms: subprocess.run([sys.executable, '-u', os.path.join('code', 't1_islands.py'), D, a, E('NISL', str(len(sp['val'])))], env=env, check=True); log('pieces done', a)
    res = ['eval_val_cpu.json'] + ['t1_islands_%s.json' % a for a in arms]
    for f in res: HfApi().upload_file(path_or_fileobj=os.path.join(D, f), path_in_repo='%s/%s' % (OUT, f), repo_id=repo, repo_type='dataset', commit_message='T1 CPU scores ' + f)
    log('uploaded', res)
