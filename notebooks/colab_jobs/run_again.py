# Run the queued job again in the same Colab runtime, after the job before it ends: re-reads next.json on GitHub main
# and runs it like the runner's "run the job" cell. Used from a cell queued behind a running job:
#   exec(urllib.request.urlopen('https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/main/notebooks/colab_jobs/run_again.py').read())
# Needs the runner's setup cell to have run (repo, os.environ HF_TOKEN).
import os, sys, json, time, subprocess, urllib.request
_sha = json.load(urllib.request.urlopen('https://api.github.com/repos/gardianofthedarkness/model-to-vrm/commits/main'))['sha']
_p = json.load(urllib.request.urlopen('https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/notebooks/colab_jobs/next.json' % _sha))
JOB, COMMIT, ENV = _p['job'], _p.get('commit', 'main'), _p.get('env', {})
if COMMIT == 'main': COMMIT = _sha
print('job', JOB, '| note:', _p.get('note', '')); print('settings', ENV, 'code version', COMMIT)
work = '/content/run'; os.makedirs(work, exist_ok=True)
urllib.request.urlretrieve('https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/jobs/%s' % (COMMIT, JOB), os.path.join(work, JOB))
env = dict(os.environ, COMMIT=COMMIT, PYTHONUNBUFFERED='1', **ENV); t0 = time.time()
p = subprocess.Popen([sys.executable, '-u', JOB, repo], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    if 'it/s]' not in line and 'B/s]' not in line: print(line.rstrip()[:1500], flush=True)
p.wait(); print('job exit', p.returncode, 'after %.1f min' % ((time.time() - t0) / 60))
