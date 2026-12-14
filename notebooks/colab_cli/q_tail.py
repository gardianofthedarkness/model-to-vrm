# print new log lines until the queue ends (keeps the runtime busy); safe to interrupt and run again
import os, time, sys
work = '/content/run'; pid = open(work + '/queue.pid').read().strip(); N = int(os.environ.get('TAIL_FROM', '-40')); pos = None
skip = lambda l: 'it/s]' in l or 'B/s]' in l or 'http' in l.lower() or 'token' in l.lower() or not l.strip()
L = [l for l in open(work + '/queue.log', errors='replace').read().split('\n') if not skip(l)]
print('\n'.join(l[:400] for l in L[N:]), flush=True); n = len(L); last = time.time()
while os.path.exists('/proc/' + pid):
    time.sleep(30); L = [l for l in open(work + '/queue.log', errors='replace').read().split('\n') if not skip(l)]
    new = [l for l in L[n:] if ' step ' not in l or time.time() - last > 600 or l.startswith('Q ')]
    if new: print('\n'.join(l[:400] for l in new), flush=True); last = time.time()
    n = len(L)
print('QUEUE ENDED')
