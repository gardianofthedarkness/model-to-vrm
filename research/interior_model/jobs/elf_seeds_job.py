"""Colab job: is the elf's confetti sampling noise? The same model and input, sampled with several seeds (and once with
more flow steps), each through elf_body_gen_job.py -> <repo>/elf_body/gen_<TAG>_s<k>.npz. The vote across seeds is
taken locally (viewer/elf_vote.py). Runs already in the repo are skipped.
env: COMMIT, GPUS, CKPT (c3_flow/30m_c50/flow.pt), TAG (c3n), SEEDS (1-7), BIGSTEPS (128), and the units CODES / CACHE / AE.
args: <repo>"""
import os, sys, time, subprocess, urllib.request
from huggingface_hub import HfApi
t0 = time.time()
def log(*a): print('ESJ %5.0fs' % (time.time() - t0), *a, flush=True)
R = sys.argv[1]; C = os.environ.get('COMMIT', 'main'); TAG = os.environ.get('TAG', 'c3n')
if os.environ.get('GPUS'):
    import torch; name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
    if not any(g.strip().lower() in name.lower() for g in os.environ['GPUS'].split(',')): log('GPU', name, 'is not one of', os.environ['GPUS'], '- not starting'); sys.exit(3)
os.makedirs('stage', exist_ok=True)
urllib.request.urlretrieve('https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/jobs/elf_body_gen_job.py' % C, 'stage/elf_body_gen_job.py')
have = set(HfApi().list_repo_files(R, repo_type='dataset'))
common = dict(COMMIT=C, ARM='30m', CKPT=os.environ.get('CKPT', 'c3_flow/30m_c50/flow.pt'), HINT='1', CODES=os.environ.get('CODES', 'codes_t2u'),
              CACHE=os.environ.get('CACHE', 'body_units_v1'), AE=os.environ.get('AE', 't2u_ae/8_set_rk8/ae.pt'))
lo, hi = map(int, os.environ.get('SEEDS', '1-7').split('-'))
runs = [dict(SEED=str(k), TAG='%s_s%d' % (TAG, k)) for k in range(lo, hi + 1)] + [dict(SEED='0', STEPS=os.environ.get('BIGSTEPS', '128'), TAG='%s_st%s' % (TAG, os.environ.get('BIGSTEPS', '128')))]
for r in runs:
    if 'elf_body/gen_%s.npz' % r['TAG'] in have: log(r['TAG'], 'already there'); continue
    log('start', r); p = subprocess.run([sys.executable, '-u', 'elf_body_gen_job.py', R], cwd='stage', env=dict(os.environ, **common, **r)); log('exit', p.returncode)
    for f in os.listdir('stage/elf_body'):                                                    # the next run must not re-upload this one's file
        if f.startswith('gen_'): os.remove(os.path.join('stage/elf_body', f))
log('done')
