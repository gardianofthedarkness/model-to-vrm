"""C2 of plan-body-compartments, Colab GPU: the units arm of the small A/B, three stages in one session, each skipped when
its result is already in the repo (so a lost session resumes):
  1. units autoencoder: t1_ae_job.py on the units cache (T2's recipe: 8 mm tokens, 8 channels, set target, curve head,
     leaf-balanced crops; all training scans, all 57 val scans), STEPS_AE steps -> <AE_OUT>/8_set_rk8/
  2. codes: t3_encode_job.py with that autoencoder -> <CODES>/
  3. generator: t3_flow_job.py, the 30M arm, 10k steps, as G3's 30M (same seed, windows, final check) -> <FLOW_OUT>/30m/
The leaf arm is G3's 30M (t3_flow/30m), cut to units afterwards; nothing to train for it.
env: COMMIT, GPUS (allowed cards), STEPS_AE (15000), CACHE (body_units_v1), AE_OUT (t2u_ae), CODES (codes_t2u),
FLOW_OUT (t3u_flow). args: <repo>"""
import os, sys, time, subprocess, urllib.request
from huggingface_hub import HfApi
t0 = time.time()
def log(*a): print('C2 %6.0fs' % (time.time() - t0), *a, flush=True)
R = sys.argv[1]; C_ = os.environ.get('COMMIT', 'main'); api = HfApi()
if os.environ.get('GPUS'):
    import torch; name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
    if not any(g.strip().lower() in name.lower() for g in os.environ['GPUS'].split(',')): log('GPU', name, 'is not one of', os.environ['GPUS'], '- not starting'); sys.exit(3)
CACHE = os.environ.get('CACHE', 'body_units_v1'); AE_OUT = os.environ.get('AE_OUT', 't2u_ae'); CODES = os.environ.get('CODES', 'codes_t2u'); FLOW = os.environ.get('FLOW_OUT', 't3u_flow')
AE = AE_OUT + '/8_set_rk8/ae.pt'
have = lambda f: api.file_exists(R, f, repo_type='dataset')
def run(job, env):
    os.makedirs('stage', exist_ok=True); p = os.path.join('stage', job)
    urllib.request.urlretrieve('https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/jobs/%s' % (C_, job), p)
    log('start', job, env); r = subprocess.run([sys.executable, '-u', job, R], cwd='stage', env=dict(os.environ, COMMIT=C_, **env)); log('exit', job, r.returncode)
    if r.returncode: sys.exit(r.returncode)
if not have(AE_OUT + '/8_set_rk8/result.json'):
    run('t1_ae_job.py', dict(CACHE=CACHE, OUT=AE_OUT, ARMS='8:set:rk8', PAR='1', NTRAIN='2000', NVAL='57', STEPS=os.environ.get('STEPS_AE', '15000'), VAL_CROPS='64', SCORE='0'))
else: log('autoencoder done already')
if not have(CODES + '/stats.json'):
    run('t3_encode_job.py', dict(CACHE=CACHE, AE=AE, E3='e3_v7/e3.json', OUT=CODES, NCHECK='12'))
else: log('codes done already')
run('t3_flow_job.py', dict(CACHE=CACHE, CODES=CODES, AE=AE, OUT=FLOW, ARMS='30m', PAR='1', STEPS='10000', EVAL='2000', CKPT='0'))
log('C2 units arm done')
