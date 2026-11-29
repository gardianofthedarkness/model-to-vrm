# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "scipy", "nibabel", "TotalSegmentator"]
# ///
"""Body data rectification, GPU part (plan v8 14.16, step B2): run TotalSegmentator tasks on the TotalSegmentator CT
scans and record each scan's field of view, on exactly the labels_v1 crop and 1.5 mm grid. The merge into labels_v2
(stray fragments, table, cut edges, unknown outside the field of view) is a separate local CPU step, so it can be
redone without the GPU.

Per scan and task: <OUT>/<task>/<case>.npz with `labels` (uint8 task class ids, 0 = none) and the task's class map in
<OUT>/<task>/classes.json. Per scan: <OUT>/fov/<case>.npz with `fov` (bool: inside the scanner's reconstructed field
of view) and stats on the CT's lowest values (how the scanner padded outside its field of view).
env: TASKS (comma list, e.g. body,tissue_types,appendicular_bones,thigh_shoulder_muscles), CASES (comma list) or
SHARD (i/n) and LIMIT, RES (native, or a voxel size in mm: the CT is resampled for the model, labels sampled back),
OUT (folder in the repo, default ts_tasks_v1). Licensed tasks need TOTALSEG_LICENSE (Colab Secrets / job secret;
never printed). args: <repo>"""
import os, sys, csv, json, time, zipfile, subprocess, numpy as np
t0 = time.time()
def log(*a): print('TT %5.0fs' % (time.time() - t0), *a, flush=True)

def fov_stats(CT):
    """outside the scanner's reconstructed field of view the CT holds one padding value. TotalSegmentator's set was
    resampled to 1.5 mm, which smears that value at the edge but keeps the padded region exactly flat, while real air
    carries scanner noise. So: outside = the region where the CT is exactly constant over a 3x3x3 window, connected to the
    volume's border, grown by the window's half width."""
    from scipy.ndimage import label, minimum_filter, maximum_filter, binary_dilation
    flat = (maximum_filter(CT, 3) == minimum_filter(CT, 3)) & (CT < -500)
    lab, n = label(flat); edge = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel()]))
    out = binary_dilation(np.isin(lab, edge[edge > 0]), np.ones((3, 3, 3), bool)); vals = np.unique(CT[out]) if out.any() else np.array([])
    return ~out, dict(outside_share=round(float(out.mean()), 4), outside_values=[float(v) for v in vals[:6]], flat_share=round(float(flat.mean()), 4), rule='flat padding')

if __name__ == '__main__':
    try: import totalsegmentator  # noqa: F401  (Colab: not preinstalled; HF Jobs: from the script header)
    except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'TotalSegmentator'], check=True)
    import nibabel as nib
    from scipy.ndimage import zoom
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    api = HfApi(); repo = sys.argv[1]
    TASKS = [t for t in os.environ.get('TASKS', 'body').split(',') if t]; RES = os.environ.get('RES', 'native'); OUT = os.environ.get('OUT', 'ts_tasks_v1')
    lic = os.environ.get('TOTALSEG_LICENSE')
    if lic: r = subprocess.run(['totalseg_set_license', '-l', lic], capture_output=True, text=True); log('licence set:', r.returncode == 0)
    else: log('no licence key: licensed tasks will fail')
    from totalsegmentator.python_api import totalsegmentator
    from totalsegmentator.map_to_binary import class_map
    log('tasks asked', TASKS, '| known to this TotalSegmentator:', [t for t in TASKS if t in class_map])
    meta = {m['image_id']: m for m in csv.DictReader(open(hf_hub_download(repo, 'census/meta.csv', repo_type='dataset'), encoding='utf-8-sig'), delimiter=';')}
    zp = hf_hub_download(repo, 'raw/Totalsegmentator_dataset_v201.zip', repo_type='dataset', local_dir='.'); Z = zipfile.ZipFile(zp)
    pre = {n[:-len('ct.nii.gz')].rstrip('/').rsplit('/', 1)[-1]: n[:-len('ct.nii.gz')] for n in Z.namelist() if n.endswith('/ct.nii.gz')}
    adult = lambda c: c in meta and not (meta[c].get('age') and float(meta[c]['age']) < 18)
    if os.environ.get('CASES'): cases = [c for c in os.environ['CASES'].split(',') if c in pre and adult(c)]
    else:
        si, sn = map(int, os.environ.get('SHARD', '0/1').split('/')); cases = sorted(c for c in pre if adult(c))[si::sn]
        if os.environ.get('LIMIT'): cases = cases[:int(os.environ['LIMIT'])]
    snap = snapshot_download(repo, repo_type='dataset', allow_patterns=['codes_v1/%s.json' % c for c in cases])
    out = os.path.join('out', OUT); os.makedirs('tmp', exist_ok=True)
    for t in TASKS + ['fov']: os.makedirs(os.path.join(out, t), exist_ok=True)
    for t in TASKS:
        if t in class_map: json.dump({str(k): v for k, v in class_map[t].items()}, open(os.path.join(out, t, 'classes.json'), 'w'), indent=1)
    stats = {}; log(len(cases), 'scans, res', RES)
    for k, c in enumerate(cases):
        st = stats[c] = {}
        try:
            m = json.load(open(os.path.join(snap, 'codes_v1', c + '.json'))); lo = np.array(m['crop_lo']); hi = lo + np.array(m['crop_shape'])
            def crop(a, fill):
                pad = [(0, max(0, h - n)) for h, n in zip(hi, a.shape)]
                if any(q[1] for q in pad): a = np.pad(a, pad, constant_values=fill)
                return a[tuple(slice(x, y) for x, y in zip(lo, hi))]
            p = 'tmp/%s.nii.gz' % c; open(p, 'wb').write(Z.read(pre[c] + 'ct.nii.gz')); img = nib.load(p); CT = np.asanyarray(img.dataobj).astype(np.float32)
            fov, st['fov'] = fov_stats(CT); np.savez_compressed(os.path.join(out, 'fov', c + '.npz'), fov=crop(fov, False))
            src = p
            if RES != 'native':
                f = np.array(img.header.get_zooms()[:3]) / float(RES); A = img.affine.copy(); A[:3, :3] = A[:3, :3] / f[None, :]
                src = 'tmp/%s_r.nii.gz' % c; nib.save(nib.Nifti1Image(zoom(CT, f, order=1).astype(np.float32), A), src)
            for t in TASKS:
                t1 = time.time()
                try:
                    seg = np.asanyarray(totalsegmentator(src, None, task=t, ml=True, quiet=True, device='gpu').dataobj).astype(np.uint8)
                    if seg.shape != CT.shape: seg = zoom(seg, np.array(CT.shape) / np.array(seg.shape), order=0)[:CT.shape[0], :CT.shape[1], :CT.shape[2]]
                    s = crop(seg, 0); np.savez_compressed(os.path.join(out, t, c + '.npz'), labels=s)
                    st[t] = dict(seconds=round(time.time() - t1, 1), classes_present=int((np.bincount(s.ravel()) > 0).sum() - 1))
                except Exception as e: st[t] = 'failed: %s %s' % (type(e).__name__, str(e)[:200])
            for q in {p, src}: os.remove(q)
        except Exception as e: st['error'] = '%s %s' % (type(e).__name__, str(e)[:200])
        log(c, json.dumps(st))
    json.dump(dict(tasks=TASKS, res=RES, stats=stats), open(os.path.join(out, 'stats_%s.json' % (os.environ.get('SHARD', 'cases').replace('/', '_of_'))), 'w'), indent=1)
    for attempt in range(6):
        try: api.upload_folder(folder_path=out, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='ts tasks %s %s' % (','.join(TASKS), RES)); break
        except Exception as e: log('upload retry', attempt, type(e).__name__); time.sleep(300)
    secs = {t: [v[t]['seconds'] for v in stats.values() if isinstance(v.get(t), dict)] for t in TASKS}
    log('SUMMARY ' + json.dumps(dict(scans=len(cases), res=RES, median_seconds={t: float(np.median(v)) if v else None for t, v in secs.items()},
                                    failed={t: sum(isinstance(v.get(t), str) for v in stats.values()) for t in TASKS}, fov_rules=sorted({v['fov']['rule'] for v in stats.values() if 'fov' in v}))))
