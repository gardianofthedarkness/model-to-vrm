# /// script
# dependencies = ["huggingface_hub>=1.0"]
# ///
"""Run a job that executes third-party code WITHOUT the Hugging Face token, then upload its output folder.
The inner job (env INNER, a file of research/interior_model/jobs) gets no HF_TOKEN / TOTALSEG_LICENSE and no repo
argument, so it writes to ./<OUT>; this wrapper, which runs none of the third-party code, uploads ./<OUT> to
<repo>/<OUT>. env: INNER, OUT, COMMIT; everything else is passed through. args: <repo>"""
import os, sys, time, subprocess, urllib.request
t0 = time.time(); repo = sys.argv[1] if len(sys.argv) > 1 else None; INNER, OUT, C = os.environ['INNER'], os.environ['OUT'], os.environ.get('COMMIT', 'main')
urllib.request.urlretrieve('https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/jobs/%s' % (C, INNER), INNER)
env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ('TOKEN', 'LICENSE', 'SECRET', 'KEY'))}
env['HOME'] = os.path.abspath('sandbox_home'); os.makedirs(env['HOME'], exist_ok=True)      # no cached credentials either
p = subprocess.Popen([sys.executable, '-u', INNER], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    if 'it/s]' not in line and 'B/s]' not in line: print(line.rstrip()[:1500], flush=True)
p.wait(); print('inner job exit', p.returncode, 'after %.1f min' % ((time.time() - t0) / 60), flush=True)
if repo and os.path.isdir(OUT):
    from huggingface_hub import HfApi
    HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='sandboxed job %s' % INNER); print('uploaded', OUT, flush=True)
sys.exit(p.returncode)
