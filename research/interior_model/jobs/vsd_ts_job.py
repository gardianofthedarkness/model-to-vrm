# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "scipy", "nibabel", "TotalSegmentator"]
# ///
"""Plan v9 4e step 0: TotalSegmentator labels on a few VSD whole-body post-mortem CTs (decision D2, adults), so the
shell-layout check can be scored on hands, feet and lower limbs. Per scan (ct15/<key>.nii.gz in the VSD repo, 1.5 mm):
each task in TASKS (default total, appendicular_bones, tissue_types, body) as uint8 class ids, the task's class map, and
voxel counts per class, so it is visible whether hands and feet are in the field of view.
Licensed tasks need TOTALSEG_LICENSE (Colab Secrets; never printed).
env: VSD_REPO (default <user>/vsd-fullbody-ct), SCANS (comma list of ct15 keys), TASKS, OUT (folder in the VSD repo,
default ts_tasks_v1). args: <repo> (unused except for the user name; results go to the VSD repo)"""
import os, sys, json, time, subprocess, numpy as np
t0 = time.time()
def log(*a): print('VT %6.0fs' % (time.time() - t0), *a, flush=True)
if __name__ == '__main__':
    try: import totalsegmentator  # noqa: F401
    except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'TotalSegmentator'], check=True)
    import nibabel as nib
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(); user = sys.argv[1].split('/')[0]; VR = os.environ.get('VSD_REPO', user + '/vsd-fullbody-ct')
    TASKS = os.environ.get('TASKS', 'total,appendicular_bones,tissue_types,body').split(','); OUT = os.environ.get('OUT', 'ts_tasks_v1')
    lic = os.environ.get('TOTALSEG_LICENSE')
    if lic: r = subprocess.run(['totalseg_set_license', '-l', lic], capture_output=True, text=True); log('licence set:', r.returncode == 0)
    else: log('no licence key: licensed tasks will fail')
    from totalsegmentator.python_api import totalsegmentator
    from totalsegmentator.map_to_binary import class_map
    os.makedirs(OUT, exist_ok=True)
    for t in TASKS:
        os.makedirs(os.path.join(OUT, t), exist_ok=True)
        if t in class_map: json.dump({str(k): v for k, v in class_map[t].items()}, open(os.path.join(OUT, t, 'classes.json'), 'w'), indent=1)
    have = set(api.list_repo_files(VR, repo_type='dataset')); stats = {}
    for s in os.environ['SCANS'].split(','):
        if all('%s/%s/%s.npz' % (OUT, t, s) in have for t in TASKS): log(s, 'done already'); continue
        p = hf_hub_download(VR, 'ct15/%s.nii.gz' % s, repo_type='dataset', local_dir='.'); st = {}
        for t in TASKS:
            t1 = time.time()
            try:
                seg = np.asanyarray(totalsegmentator(p, None, task=t, ml=True, quiet=True, device='gpu').dataobj).astype(np.uint8)
                np.savez_compressed(os.path.join(OUT, t, s + '.npz'), labels=seg)
                n = np.bincount(seg.ravel()); names = class_map.get(t, {})
                st[t] = dict(seconds=round(time.time() - t1, 1), voxels={names.get(k, str(k)): int(n[k]) for k in range(1, len(n)) if n[k]})
                log(s, t, '%.0f s' % (time.time() - t1), len(st[t]['voxels']), 'classes')
            except Exception as e: st[t] = 'failed: %s %s' % (type(e).__name__, str(e)[:200]); log(s, t, st[t])
        if isinstance(st.get('appendicular_bones'), dict):
            v = st['appendicular_bones']['voxels']
            log(s, 'hand bones', sum(n for k, n in v.items() if any(w in k for w in ('carpal', 'metacarpal', 'phalanges_hand'))),
                '| foot bones', sum(n for k, n in v.items() if any(w in k for w in ('tarsal', 'metatarsal', 'phalanges_feet'))))
        stats[s] = st; json.dump(stats, open(os.path.join(OUT, 'stats_%s.json' % s), 'w'), indent=1)
        for attempt in range(6):
            try: api.upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=VR, repo_type='dataset', allow_patterns=['stats_%s.json' % s] + ['%s/%s.npz' % (t, s) for t in TASKS] + ['%s/classes.json' % t for t in TASKS], commit_message='4e step 0: TotalSegmentator on %s' % s); break
            except Exception as e: log('upload retry', attempt, type(e).__name__); time.sleep(60)
        os.remove(p); log(s, 'uploaded')
    log('all done', len(stats), 'scans')
