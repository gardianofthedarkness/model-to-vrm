"""Start the ScienceDB mirror (unchanged copy; repo is public + gated) CPU Job for ENHANCE.PET 1.6k and follow it.  args: [only-substrings]   env: MAX_PARTS, FLAVOR, TIMEOUT
Token only from the vault."""
import sys, os, time
sys.path.insert(0, r'E:\code\model-to-vrm\model_to_vrm\common')
from vault import get
from huggingface_hub import HfApi, run_uv_job
tok = get('huggingface'); api = HfApi(token=tok); repo = '%s/enhance-pet-1.6k' % api.whoami()['name']
# Public mirror with access conditions (user decision 2026-12-13: private storage full). The repo must already exist and be gated.
info = api.repo_info(repo, repo_type='dataset')
assert info.private or info.gated, 'repo must be private or gated'
README = """---
license: cc-by-4.0
---
# ENHANCE.PET 1.6k (private copy, unchanged)
Unchanged copy of ScienceDB dataset doi:10.57760/sciencedb.34150 (version V2, 2026-02-25), CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). 1,683 [18F]FDG PET/CT studies in NIfTI with CT-derived segmentations
of 130 regions, plus CT-details.xlsx and PT-details.xlsx.
Ferrara D., Pires M., Gutschmayer S. et al. Sharing a whole-/total-body [18F]FDG-PET/CT dataset with CT-derived
segmentations: an ENHANCE.PET initiative. Scientific Data (2026). doi:10.1038/s41597-026-07218-y
Files over 10 GB are stored as byte parts `NAME.partNNN`; join with `cat NAME.part* > NAME`. MD5s are in manifest.json.
"""
if 'README.md' not in api.list_repo_files(repo, repo_type='dataset'):
    api.upload_file(path_or_fileobj=README.encode(), path_in_repo='README.md', repo_id=repo, repo_type='dataset')
args = [repo, 'c06e548588694eca8477006e806ed70d', 'V2', 'ENHANCE-PET_1.6k'] + sys.argv[1:2]
env = {k: os.environ[k] for k in ('MAX_PARTS', 'PART_GB', 'CONNS') if k in os.environ}
job = run_uv_job(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scidb_mirror_job.py'), script_args=args,
                 flavor=os.environ.get('FLAVOR', 'cpu-upgrade'), secrets={'HF_TOKEN': tok}, env=env,
                 timeout=os.environ.get('TIMEOUT', '2h'), token=tok, name='enhance-pet-mirror')
print('job', job.id, 'started', time.strftime('%H:%M:%S'), flush=True); t0 = time.time(); seen = 0; tail = []
while True:
    try:
        for i, l in enumerate(api.fetch_job_logs(job_id=job.id, follow=True)):
            if i < seen: continue
            seen = i + 1; tail = (tail + [l.rstrip()])[-25:]
            if 'SM ' in l or 'rror' in l or 'Traceback' in l: print(l.rstrip(), flush=True)
    except Exception as e: print('log stream:', type(e).__name__, flush=True)
    st = api.inspect_job(job_id=job.id).status.stage
    if st in ('COMPLETED', 'ERROR', 'CANCELED', 'DELETED'):
        print('job %s after %.1f min' % (st, (time.time() - t0) / 60)); print('\n'.join(tail)); break
    time.sleep(30)
