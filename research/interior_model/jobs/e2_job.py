"""E2 of plan-em-body-coordinates, Colab GPU: can the generator continue a body past a cut?
1. The completion test (t3_flow_job.py MASKEVAL=1) on G6's control (g6_flow/30m_n) and E1's body-coordinate model
   (g6_flow/30m_nb), evaluation only: what models never trained for it do.
2. ARM (30m:nbm) trained from the units 30M (t3u_flow/30m, 10k steps) for STEPS_FT (4,000) more steps with masked
   windows, then the same test.
Results in <OUT>/<arm>/result.json (final_completion: hidden-part Dice and extent IoU, with the autoencoder's own).
env: COMMIT, GPUS, OUT (e2_flow), ARM (30m:nbm), STEPS_FT (4000), EVAL_ARMS (30m:n,30m:nb). args: <repo>"""
import os, sys, time, subprocess, urllib.request
t0 = time.time()
def log(*a): print('E2J %6.0fs' % (time.time() - t0), *a, flush=True)
R = sys.argv[1]; C_ = os.environ.get('COMMIT', 'main'); OUT = os.environ.get('OUT', 'e2_flow')
if os.environ.get('GPUS'):
    import torch; name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
    if not any(g.strip().lower() in name.lower() for g in os.environ['GPUS'].split(',')): log('GPU', name, 'is not one of', os.environ['GPUS'], '- not starting'); sys.exit(3)
os.makedirs('stage', exist_ok=True)
urllib.request.urlretrieve('https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/jobs/t3_flow_job.py' % C_, 'stage/t3_flow_job.py')
def run(env):
    log('start', env); r = subprocess.run([sys.executable, '-u', 't3_flow_job.py', R], cwd='stage', env=dict(os.environ, **env)); log('exit', r.returncode)
    if r.returncode: sys.exit(r.returncode)
common = dict(COMMIT=C_, CACHE='body_units_v1', CODES='codes_t2u', AE='t2u_ae/8_set_rk8/ae.pt', OUT=OUT, REGIONS='head,thorax,lumbar,pelvis,femur',
              W='4000', B='4', CKPT='0', EVAL='2000', MASKEVAL='1', PAR='1')
S2 = 10000 + int(os.environ.get('STEPS_FT', '4000'))
for a in os.environ.get('EVAL_ARMS', '30m:n,30m:nb').split(','):                                  # evaluation only: their finished checkpoints
    run(dict(common, ARMS=a, STEPS=str(S2), INIT_FROM='g6_flow/' + a.replace(':', '_') + '%.0s/flow.pt'))
run(dict(common, ARMS=os.environ.get('ARM', '30m:nbm'), STEPS=str(S2), INIT_FROM='t3u_flow/30m%.0s/flow.pt'))
log('E2 done')
