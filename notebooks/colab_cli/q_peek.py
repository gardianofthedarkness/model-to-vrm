import os, subprocess
work = '/content/run'; pid = open(work + '/queue.pid').read().strip()
L = [l for l in open(work + '/queue.log', errors='replace').read().split('\n') if l.strip() and 'it/s]' not in l and 'B/s]' not in l and 'http' not in l.lower() and 'token' not in l.lower()]
print('\n'.join(l[:400] for l in L[-int(os.environ.get('N', 25)):])); print('queue alive:', os.path.exists('/proc/' + pid))
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu', '--format=csv,noheader'], capture_output=True, text=True).stdout)
