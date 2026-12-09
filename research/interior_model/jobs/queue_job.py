# /// script
# dependencies = ["huggingface_hub>=1.0"]
# ///
"""Run a list of jobs one after another on one Colab runtime, so a GPU that was hard to get is not given back while
work is waiting. The list is notebooks/colab_jobs/queue.json on GitHub main and is read again before every step, so
steps can be added while the queue runs.

queue.json: {"steps": [{"id": ..., "job": ..., "env": {...}, "note": ..., "min_gb": ..., "after": [ids]}]}
  id      unique; a step that ended (exit 0, or failed) is recorded in <DONE>/<id>.json in the private repo and is not
          run again (delete that file, or give a new id, to run it again)
  env     as in next.json. "PAR": "auto" is replaced by how many processes fit: card memory // "GB_EACH" (the measured
          peak of one process, given by the step), at most the number of ARMS
  min_gb  the step is left waiting (not failed) on a card with less memory
  after   ids that must have ended with exit 0 first; otherwise the step is left waiting
When nothing can run, the queue waits IDLE_MIN minutes (30) for new steps, then ends so the runtime can be released.
env: COMMIT, DONE (queue_done), IDLE_MIN, QUEUE_LOCAL (a folder with queue.json and the job files: local test, no
network, no GPU; card memory from FAKE_GB). args: <repo>"""
import os, sys, json, time, subprocess, urllib.request
t0 = time.time()
def log(*a): print('Q %6.0fs' % (time.time() - t0), *a, flush=True)
GH = 'https://api.github.com/repos/gardianofthedarkness/model-to-vrm/commits/main'
RAW = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/%s'

def card():
    if os.environ.get('FAKE_GB'): return 'fake', float(os.environ['FAKE_GB'])
    o = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip().split('\n')[0]
    return o.split(',')[0].strip(), float(o.split(',')[1]) / 1024

if __name__ == '__main__':
    repo = sys.argv[1] if len(sys.argv) > 1 else None; LOC = os.environ.get('QUEUE_LOCAL'); DONE = os.environ.get('DONE', 'queue_done'); IDLE = float(os.environ.get('IDLE_MIN', 30))
    name, gb = card(); log('card', name, '%.0f GB' % gb); ended = {}; idle0 = None
    if not LOC:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi()
    while True:
        try:
            if LOC: sha = 'local'; steps = json.load(open(os.path.join(LOC, 'queue.json')))['steps']
            else:
                sha = json.load(urllib.request.urlopen(GH))['sha']; steps = json.load(urllib.request.urlopen(RAW % (sha, 'notebooks/colab_jobs/queue.json')))['steps']
                for f in api.list_repo_files(repo, repo_type='dataset'):
                    if f.startswith(DONE + '/') and f.endswith('.json') and f[len(DONE) + 1:-5] not in ended: ended[f[len(DONE) + 1:-5]] = json.load(open(hf_hub_download(repo, f, repo_type='dataset')))['exit']
        except Exception as e: log('could not read the queue (%s); trying again' % type(e).__name__); time.sleep(60); continue
        todo = [s for s in steps if s['id'] not in ended]
        run = next((s for s in todo if gb >= s.get('min_gb', 0) and all(ended.get(a) == 0 for a in s.get('after', []))), None)
        if run is None:
            if todo and all(gb < s.get('min_gb', 0) for s in todo): log('this card (%.0f GB) is too small for every waiting step; queue ends' % gb); break
            if idle0 is None: idle0 = time.time(); log('nothing can run now; waiting up to %.0f min for new steps. waiting steps:' % IDLE, [s['id'] for s in todo])
            if time.time() - idle0 > IDLE * 60: log('queue ends'); break
            time.sleep(5 if LOC else 60); continue
        idle0 = None; env = {k: str(v) for k, v in run.get('env', {}).items()}
        if env.get('PAR') == 'auto': env['PAR'] = str(max(1, min(len(env.get('ARMS', 'x').split(',')), int(gb // float(env['GB_EACH'])))))
        log('step', run['id'], '|', run.get('note', ''), '|', run['job'], env); work = os.path.abspath('.'); ts = time.time()
        if LOC: jobf = os.path.join(LOC, run['job'])
        else: jobf = os.path.join(work, run['job']); urllib.request.urlretrieve(RAW % (sha, 'research/interior_model/jobs/' + run['job']), jobf)
        p = subprocess.Popen([sys.executable, '-u', jobf] + ([repo] if repo else []), cwd=work, env=dict(os.environ, COMMIT=sha if not LOC else 'main', PYTHONUNBUFFERED='1', **env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            if 'it/s]' not in line and 'B/s]' not in line: print(line.rstrip()[:1500], flush=True)
        p.wait(); ended[run['id']] = p.returncode; log('step', run['id'], 'exit', p.returncode, 'after %.1f min' % ((time.time() - ts) / 60))
        if not LOC:
            rec = dict(id=run['id'], exit=p.returncode, minutes=(time.time() - ts) / 60, card=name, commit=sha, env=env); json.dump(rec, open('done.json', 'w'))
            for k in range(5):
                try: api.upload_file(path_or_fileobj='done.json', path_in_repo='%s/%s.json' % (DONE, run['id']), repo_id=repo, repo_type='dataset', commit_message='queue: %s exit %d' % (run['id'], p.returncode)); break
                except Exception as e: log('record upload failed', type(e).__name__); time.sleep(20)
