"""C2b of plan-body-compartments, Colab GPU: the staging test. One shared 30M generator on body units (C2's units arm,
t3u_flow/30m, 10k steps on the usual window mix, i.e. the trunk stage) fine-tuned for a head stage, four ways, each
STEPS_FT more steps from the same checkpoint:
  30m:h100  every window centred on a head (no replay)
  30m:h75   75% head windows, 25% replay of the usual mix
  30m:h50   50% head, 50% replay
  30m:h0    the usual mix only (control: the same extra steps without a head stage)
plus the stage-1 checkpoint itself scored the same way (arm 30m, evaluation only). Final scoring on all 57 val scans with
head windows added (REGIONS head,thorax,lumbar,pelvis,femur). Forgetting = trunk-region Dice against the control.
Each part skipped when its result is in the repo. env: COMMIT, GPUS, STEPS_FT (4000), PAR (2), OUT (c2b_flow). args: <repo>"""
import os, sys, time, subprocess, urllib.request
from huggingface_hub import HfApi
t0 = time.time()
def log(*a): print('C2b %6.0fs' % (time.time() - t0), *a, flush=True)
R = sys.argv[1]; C_ = os.environ.get('COMMIT', 'main'); api = HfApi(); OUT = os.environ.get('OUT', 'c2b_flow')
if os.environ.get('GPUS'):
    import torch; name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
    if not any(g.strip().lower() in name.lower() for g in os.environ['GPUS'].split(',')): log('GPU', name, 'is not one of', os.environ['GPUS'], '- not starting'); sys.exit(3)
os.makedirs('stage', exist_ok=True); job = os.path.join('stage', 't3_flow_job.py')
urllib.request.urlretrieve('https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/jobs/t3_flow_job.py' % C_, job)
common = dict(COMMIT=C_, CACHE='body_units_v1', CODES='codes_t2u', AE='t2u_ae/8_set_rk8/ae.pt', OUT=OUT, REGIONS='head,thorax,lumbar,pelvis,femur',
              INIT_FROM='t3u_flow/30m%.0s/flow.pt', W='4000', B='4', CKPT='0', EVAL='2000')
def run(env):
    log('start', env); r = subprocess.run([sys.executable, '-u', 't3_flow_job.py', R], cwd='stage', env=dict(os.environ, **common, **env)); log('exit', r.returncode)
    if r.returncode: sys.exit(r.returncode)
S1 = 10000; S2 = S1 + int(os.environ.get('STEPS_FT', '4000'))
run(dict(ARMS='30m', STEPS=str(S1), PAR='1'))                                              # stage 1 scored with head windows (evaluation only)
run(dict(ARMS='30m:h100,30m:h75,30m:h50,30m:h0', STEPS=str(S2), PAR=os.environ.get('PAR', '2')))
log('C2b done')
