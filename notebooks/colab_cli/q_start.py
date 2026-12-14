# start the queue runner detached on this runtime (the CLI's version of notebooks/colab_runner.ipynb)
import os, subprocess, sys, json, urllib.request
work = '/content/run'; os.makedirs(work, exist_ok=True)
if os.path.exists(work + '/queue.pid') and os.path.exists('/proc/%s' % open(work + '/queue.pid').read().strip()): print('queue already running'); raise SystemExit
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub>=1.0', 'hf_xet', 'scikit-image', 'scipy', 'SimpleITK', 'nibabel'], check=True)
tok = open('/content/.hf').read().strip(); os.remove('/content/.hf')
sha = json.load(urllib.request.urlopen('https://api.github.com/repos/gardianofthedarkness/model-to-vrm/commits/main'))['sha']
p_ = json.load(urllib.request.urlopen('https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/notebooks/colab_jobs/next.json' % sha))
urllib.request.urlretrieve('https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/jobs/%s' % (sha, p_['job']), os.path.join(work, p_['job']))
os.environ['HF_TOKEN'] = tok
from huggingface_hub import HfApi
repo = '%s/%s' % (HfApi().whoami()['name'], p_['repo_suffix']); assert HfApi().repo_info(repo, repo_type='dataset').private
env = dict(os.environ, COMMIT=sha, PYTHONUNBUFFERED='1', **p_.get('env', {}))
p = subprocess.Popen(['nohup', sys.executable, '-u', p_['job'], repo], cwd=work, env=env, stdout=open(work + '/queue.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)
open(work + '/queue.pid', 'w').write(str(p.pid)); print('queue started, pid', p.pid, 'code', sha[:7])
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout)
