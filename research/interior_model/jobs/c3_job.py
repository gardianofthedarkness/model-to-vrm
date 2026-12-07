"""C3 of plan-body-compartments, Colab GPU: the hair-and-cloth test.
1. Codes for the covered copies (c3_prep_job.py MODE=encode; the covers themselves were made on CPU beforehand).
2. Control: C2b's plain arm (c2b_flow/30m_h0, 14k steps), scored again with the covered validation copies (evaluation
   only), so 'before' is measured on the same covers.
3. From the units 30M model (t3u_flow/30m, 10k steps), 4,000 more steps with half the windows covered:
     30m:c50k  with the hint input (share of a cell's surface that is cover; dropped in half the covered windows)
     30m:c50   without it
Scored on the 57 validation scans plain (forgetting gate against the control) and covered (Dice, share of cover decoded
as tissue; the hint arm also without its hint).
4. The elf from each model (elf_body_gen_job.py): control, hint arm with her hair/cloth hint and with it zeroed, plain
   cover arm -> elf_body/gen_c3_*.npz. Each part skipped when its result is in the repo.
env: COMMIT, GPUS, STEPS_FT (4000), PAR (2), OUT (c3_flow), COV (cov_v1). args: <repo>"""
import os, sys, time, subprocess, urllib.request
t0 = time.time()
def log(*a): print('C3 %6.0fs' % (time.time() - t0), *a, flush=True)
R = sys.argv[1]; C_ = os.environ.get('COMMIT', 'main'); OUT = os.environ.get('OUT', 'c3_flow'); COV = os.environ.get('COV', 'cov_v1')
if os.environ.get('GPUS'):
    import torch; name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
    if not any(g.strip().lower() in name.lower() for g in os.environ['GPUS'].split(',')): log('GPU', name, 'is not one of', os.environ['GPUS'], '- not starting'); sys.exit(3)
os.makedirs('stage', exist_ok=True)
for f in ('t3_flow_job.py', 'c3_prep_job.py', 'elf_body_gen_job.py'):
    urllib.request.urlretrieve('https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/jobs/%s' % (C_, f), os.path.join('stage', f))
def run(script, env):
    log('start', script, env); r = subprocess.run([sys.executable, '-u', script, R], cwd='stage', env=dict(os.environ, **env)); log('exit', r.returncode)
    if r.returncode: sys.exit(r.returncode)
run('c3_prep_job.py', dict(MODE='encode', OUT=COV, CACHE='body_units_v1', CODES='codes_t2u', AE='t2u_ae/8_set_rk8/ae.pt'))
common = dict(COMMIT=C_, CACHE='body_units_v1', CODES='codes_t2u', AE='t2u_ae/8_set_rk8/ae.pt', OUT=OUT, COV=COV, REGIONS='head,thorax,lumbar,pelvis,femur',
              W='4000', B='4', CKPT='0', EVAL='2000')
S2 = 10000 + int(os.environ.get('STEPS_FT', '4000'))
run('t3_flow_job.py', dict(common, ARMS='30m', STEPS=str(S2), PAR='1', INIT_FROM='c2b_flow/30m_h0%.0s/flow.pt'))          # control, evaluation only
run('t3_flow_job.py', dict(common, ARMS='30m:c50k,30m:c50', STEPS=str(S2), PAR=os.environ.get('PAR', '2'), INIT_FROM='t3u_flow/30m%.0s/flow.pt'))
from huggingface_hub import HfApi
have = set(HfApi().list_repo_files(R, repo_type='dataset'))
for a in ('30m_c50k', '30m_c50'):                                                         # the elf runs need trained arms: stop if one has no result
    if '%s/%s/result.json' % (OUT, a) not in have: log('arm', a, 'has no result - not running the elf'); sys.exit(1)
for tag, ck, hint in [('c3_ctrl', 'c2b_flow/30m_h0/flow.pt', '1'), ('c3_hint', OUT + '/30m_c50k/flow.pt', '1'), ('c3_hint_off', OUT + '/30m_c50k/flow.pt', '0'), ('c3_nohint', OUT + '/30m_c50/flow.pt', '1')]:
    if 'elf_body/gen_%s.npz' % tag in have: log('elf', tag, 'already there'); continue
    run('elf_body_gen_job.py', dict(COMMIT=C_, ARM='30m', CKPT=ck, HINT=hint, TAG=tag, CODES='codes_t2u', CACHE='body_units_v1', AE='t2u_ae/8_set_rk8/ae.pt'))
log('C3 done')
