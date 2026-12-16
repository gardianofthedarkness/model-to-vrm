# start the leg cutting job detached on this Colab runtime
import os, subprocess, sys
w = '/content/m3job'
if os.path.exists(w + '/pid') and os.path.exists('/proc/%s' % open(w + '/pid').read().strip()): print('already running'); raise SystemExit
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub>=1.0', 'hf_xet', 'scikit-image', 'scipy', 'nibabel', 'connected-components-3d'], check=True)
tok = open('/content/.hf').read().strip(); os.remove('/content/.hf')
env = dict(os.environ, HF_TOKEN=tok, PYTHONUNBUFFERED='1')
print('cpus', os.cpu_count(), subprocess.run(['free', '-g'], capture_output=True, text=True).stdout.splitlines()[1])
p = subprocess.Popen(['nohup', sys.executable, '-u', 'm3_legs_job.py', 'gardianofthedarkness/totalsegmentator-ct-v201', 'order.json', sys.argv[1] if len(sys.argv) > 1 else '6'], cwd=w, env=env, stdout=open(w + '/job.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)
open(w + '/pid', 'w').write(str(p.pid)); print('started', p.pid)
