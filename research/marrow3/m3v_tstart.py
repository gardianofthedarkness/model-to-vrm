# start the S2 training job detached on this Colab runtime; settings come from /content/m3job/env.json
import os, subprocess, sys, json
w = '/content/m3job'
if 'm3v_train_job' in subprocess.run(['pgrep', '-af', 'm3v_train_job.py'], capture_output=True, text=True).stdout.replace('pgrep', ''): print('already running'); raise SystemExit
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub>=1.0', 'hf_xet', 'imageio', 'imageio-ffmpeg', 'connected-components-3d'], check=True)
tok = open('/content/.hf').read().strip(); os.remove('/content/.hf')
env = dict(os.environ, HF_TOKEN=tok, PYTHONUNBUFFERED='1', **json.load(open(w + '/env.json')))
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout, 'cpus', os.cpu_count())
p = subprocess.Popen(['nohup', sys.executable, '-u', 'm3v_train_job.py', 'gardianofthedarkness/totalsegmentator-ct-v201'], cwd=w, env=env, stdout=open(w + '/train.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)
print('started', p.pid)
