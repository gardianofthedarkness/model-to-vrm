"""Colab job: the elf's whole-body interior from the body generator (elf_body_gen.py at COMMIT) on her input
(<repo>/elf_body/elf.npz + elf_meta.json, made by elf_body.py). Uploads <repo>/elf_body/gen_<TAG>.npz and the log.
env: COMMIT, GPUS (allowed card names, comma; others exit at once), and elf_body_gen.py's ARM, CKPT, STEPS, W, SEED, TAG.
args: <repo>"""
import os, sys, time, subprocess, urllib.request
from huggingface_hub import HfApi, hf_hub_download
t0 = time.time()
def log(*a): print('EBJ %5.0fs' % (time.time() - t0), *a, flush=True)
R = sys.argv[1]; C = os.environ.get('COMMIT', 'main')
if os.environ.get('GPUS'):
    import torch; name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
    if not any(g.strip().lower() in name.lower() for g in os.environ['GPUS'].split(',')): log('GPU', name, 'is not one of', os.environ['GPUS'], '- not starting'); sys.exit(3)
os.makedirs('code', exist_ok=True); os.makedirs('elf_body', exist_ok=True)
raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C
for f in ('tvae.py', 'body_ae.py', 'body_flow.py', 'jobs/t3_encode_job.py', 'elf_body_gen.py'): urllib.request.urlretrieve(raw + f, 'code/' + os.path.basename(f))
for f in ('elf.npz', 'elf_meta.json'): hf_hub_download(R, 'elf_body/' + f, repo_type='dataset', local_dir='.')
p = subprocess.run([sys.executable, '-u', 'code/elf_body_gen.py', 'elf_body', 'ck'], env=dict(os.environ, REPO=R, PYTHONWARNINGS='ignore'))
log('exit', p.returncode)
api = HfApi()
for f in os.listdir('elf_body'):
    if f.startswith('gen_'): api.upload_file(path_or_fileobj='elf_body/' + f, path_in_repo='elf_body/' + f, repo_id=R, repo_type='dataset', commit_message='elf whole-body interior ' + f); log('uploaded', f)
sys.exit(p.returncode)
