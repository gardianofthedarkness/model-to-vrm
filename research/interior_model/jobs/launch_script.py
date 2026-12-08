"""Start one fetch/census CPU Job and follow it.  args: <job name> <repo suffix> <script args...>  (token only from the vault)."""
import sys, os, time
sys.path.insert(0, r'E:\code\model-to-vrm\model_to_vrm\common')
from vault import get
from huggingface_hub import HfApi, run_uv_job
name, suffix, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
tok = get('huggingface'); api = HfApi(token=tok); repo = '%s/%s' % (api.whoami()['name'], suffix)
api.create_repo(repo, repo_type='dataset', private=True, exist_ok=True)
print('repo', suffix, 'private:', api.repo_info(repo, repo_type='dataset').private, flush=True)
args = [a.replace('{repo}', repo) for a in rest]
job = run_uv_job(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get('SCRIPT', 'head_job.py')), script_args=args,
                 flavor=os.environ.get('FLAVOR', 'a10g-small'), secrets=dict({'HF_TOKEN': tok}, **({'TOTALSEG_LICENSE': get('totalsegmentator')} if os.environ.get('TSLIC') else {})), env={k: os.environ[k] for k in os.environ if (k in ('HEAD_DIR', 'SOURCE', 'EXTRA_CASES', 'COMMIT', 'AE_STEPS', 'TF_STEPS', 'LIMIT', 'TEST_LIMIT', 'PART', 'STAGE', 'BS', 'TF', 'CFG', 'TASKS', 'ROI', 'COLLECTIONS', 'PER', 'OUTNAME', 'MARGINAL', 'OUTDIR', 'VARIANTS', 'PREP', 'FACE_AE_DIR', 'FACE_AE', 'PARTS', 'OUT', 'TISSUE', 'SHAPE', 'ARCHIVES', 'SRC', 'DEST_PREFIX', 'README', 'PARTIAL', 'CUT_MM', 'INIT', 'PREP_PELVIS', 'STEPS', 'RECORDS', 'SMALL_SHARE', 'OUT_TAG', 'PAR', 'EXTRA_HEADS', 'WORKERS', 'TAG', 'STAGES', 'KIND', 'SEED', 'FIELDS', 'REDO', 'PDDCA_REPO', 'SUITE', 'SEEDS', 'ARMS', 'SHARDS', 'LIMIT_HEADS', 'GPU_LOG', 'TRAIN_SOURCES', 'TEST_SOURCES', 'REUSE', 'MAXPAR', 'REFS', 'GATE_HEADS', 'AE_FROM', 'NL_STEPS', 'NHL_STEPS', 'FLOW_FROM', 'LR', 'GAME_PDDCA', 'GAME_MIRROR', 'GAME_AIRFIX', 'NL_CKPTS', 'GENS', 'AE', 'CASE', 'FLOW', 'PREP', 'CLASSES', 'TOK', 'ARCH', 'HAIR', 'WARMUP', 'KLW', 'HEARTBEAT', 'TRAIN_HAIR', 'ARM', 'N_REF', 'N_TRAIN', 'LIMIT_VAL', 'HANSEG_REPO', 'K', 'N', 'RES', 'UPLOAD_EVERY', 'CASES', 'LABELS', 'ZCROP', 'OVERLAP', 'TEACHERS', 'CACHE', 'SPLIT', 'NTRAIN', 'NVAL', 'CROP', 'SKEL', 'REDO', 'REGIONS') or k.startswith('CASES_')) and k in os.environ}, timeout=os.environ.get('TIMEOUT', '3h'), token=tok, name=name)
print('job', job.id, 'started', time.strftime('%H:%M:%S'), flush=True); t0 = time.time(); seen = 0; tail = []
while True:
    try:
        for i, l in enumerate(api.fetch_job_logs(job_id=job.id, follow=True)):
            if i < seen: continue
            seen = i + 1; tail = (tail + [l.rstrip()])[-25:]
            if 'TS ' in l or 'TT ' in l or 'HU ' in l or 'MM ' in l or 'E3 ' in l or 'E4' in l or 'D123 ' in l or 'BC ' in l or 'T0 ' in l or 'T1 ' in l or 'rror' in l or 'Traceback' in l: print(l.rstrip(), flush=True)
    except Exception as e: print('log stream:', type(e).__name__, flush=True)
    st = api.inspect_job(job_id=job.id).status.stage
    if st in ('COMPLETED', 'ERROR', 'CANCELED', 'DELETED'):
        print('job %s after %.1f min' % (st, (time.time() - t0) / 60)); print('\n'.join(tail)); break
    time.sleep(30)
