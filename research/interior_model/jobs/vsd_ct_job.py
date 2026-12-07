# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "SimpleITK", "pydicom"]
# ///
"""C4 of plan-body-compartments, CPU: the VSD whole-body post-mortem CTs (decision D2, 2026-12-07) as 1.5 mm NIfTI
scans for labelling. Per archive in <repo>/raw/8270365/: each Thorax, Abdomen and Lower_limb series pair becomes one
scan (regions are separate acquisitions in their own patient frames, so they are kept as separate partial scans, not
stitched). Of the two reconstructions per region the smoother one is used (lower mean absolute Laplacian of HU in the
middle slice: the soft-tissue kernel), as TotalSegmentator expects. Adults only (age from the series name).
Writes <repo>/ct15/<archive>_<region>.nii.gz and <repo>/ct15/index.json (age, sex, region, kernel, native spacing,
patient position, size). Skips scans already in the repo. env: REGIONS (Thorax,Abdomen,Lower_limb), ARCHIVES (comma list), LIMIT. args: <repo>"""
import os, sys, io, re, json, time, zipfile, shutil, tempfile, numpy as np
t0 = time.time()
def log(*a): print('VSD %6.0fs' % (time.time() - t0), *a, flush=True)
import SimpleITK as sitk, pydicom
from huggingface_hub import HfApi, hf_hub_download
R = sys.argv[1]; api = HfApi(); REG = os.environ.get('REGIONS', 'Thorax,Abdomen,Lower_limb').split(',')
fl = set(api.list_repo_files(R, repo_type='dataset'))
zips = sorted(f for f in fl if f.startswith('raw/8270365/') and f.endswith('.zip'))
if int(os.environ.get('LIMIT', '0')): zips = zips[:int(os.environ['LIMIT'])]
if os.environ.get('ARCHIVES'): zips = [z for z in zips if os.path.basename(z)[:-4] in os.environ['ARCHIVES'].split(',')]   # from the inventory: archives holding a wanted region
os.makedirs('ct15', exist_ok=True)
INDEX = json.load(open(hf_hub_download(R, 'ct15/index.json', repo_type='dataset'))) if 'ct15/index.json' in fl else {}

def read_series(z, files, tmp):
    for i, f in enumerate(files): open(os.path.join(tmp, '%05d.dcm' % i), 'wb').write(z.read(f))
    rd = sitk.ImageSeriesReader(); names = rd.GetGDCMSeriesFileNames(tmp); rd.SetFileNames(names); img = rd.Execute()
    for f in os.listdir(tmp): os.remove(os.path.join(tmp, f))
    return img

def roughness(img):
    a = sitk.GetArrayViewFromImage(img); s = np.clip(a[a.shape[0] // 2].astype(np.float32), -1000, 1000)
    return float(np.abs(4 * s[1:-1, 1:-1] - s[:-2, 1:-1] - s[2:, 1:-1] - s[1:-1, :-2] - s[1:-1, 2:]).mean())

def to15(img):
    sp = np.array(img.GetSpacing()); size = np.array(img.GetSize())
    new = np.maximum(1, np.round(size * sp / 1.5)).astype(int).tolist()
    return sitk.Resample(img, new, sitk.Transform(), sitk.sitkLinear, img.GetOrigin(), (1.5, 1.5, 1.5), img.GetDirection(), -1024, sitk.sitkInt16)

pending = []
for zf in zips:
    arch = os.path.basename(zf)[:-4]
    if any(k.startswith(arch + '_') for k in INDEX) and all('ct15/%s.nii.gz' % k in fl or 'skipped' in v for k, v in INDEX.items() if k.startswith(arch + '_')): log(arch, 'done before'); continue
    p = hf_hub_download(R, zf, repo_type='dataset', local_dir='dl'); z = zipfile.ZipFile(p)
    ser = {}
    for i in z.infolist():
        q = i.filename.split('/')
        if len(q) >= 3 and q[-1].endswith('.dcm'): ser.setdefault(q[1], []).append(i.filename)
    groups = {}
    for s, f in ser.items():
        m = re.match(r'SMIR\.(\w+)\.(\d+)Y\.(\w)\.CT\.(\d+)', s)
        if m and m.group(1) in REG: groups.setdefault(m.group(1), []).append((s, int(m.group(2)), m.group(3), sorted(f, key=lambda x: int(x.split('.')[-2]))))
    for reg, ss in groups.items():
        key = '%s_%s' % (arch, reg)
        if 'ct15/%s.nii.gz' % key in fl: log(key, 'already there'); continue
        age, sex = ss[0][1], ss[0][2]
        if age < 18: log(key, 'skipped: age', age); INDEX[key] = dict(skipped='minor'); continue
        tmp = tempfile.mkdtemp(); best = None
        for s, _, _, files in ss:
            try: img = read_series(z, files, tmp)
            except Exception as ex: log(key, s, 'unreadable', type(ex).__name__); continue
            r = roughness(img); d0 = pydicom.dcmread(io.BytesIO(z.read(files[0])), stop_before_pixels=True)
            if best is None or r < best[0]: best = (r, s, img, str(getattr(d0, 'ConvolutionKernel', '')), str(getattr(d0, 'PatientPosition', '')))
        shutil.rmtree(tmp, ignore_errors=True)
        if best is None: INDEX[key] = dict(skipped='unreadable'); continue
        r, s, img, kern, pp = best; out = to15(img); sitk.WriteImage(out, 'ct15/%s.nii.gz' % key, useCompression=True)
        INDEX[key] = dict(archive=arch, region=reg, series=s, age=age, sex=sex, kernel=kern, roughness=round(r, 1), patient_position=pp,
                          native_spacing=[round(x, 3) for x in img.GetSpacing()], size15=list(out.GetSize()))
        log(key, INDEX[key]); pending.append(key)
    z.close(); os.remove(p)
    if len(pending) >= 10 or zf == zips[-1]:
        json.dump(INDEX, open('ct15/index.json', 'w'), indent=1)
        api.upload_folder(folder_path='ct15', path_in_repo='ct15', repo_id=R, repo_type='dataset', commit_message='VSD 1.5 mm scans (%d)' % len(pending))
        for k in pending: os.remove('ct15/%s.nii.gz' % k)
        pending = []
json.dump(INDEX, open('ct15/index.json', 'w'), indent=1); api.upload_file(path_or_fileobj='ct15/index.json', path_in_repo='ct15/index.json', repo_id=R, repo_type='dataset')
log('done', sum(1 for v in INDEX.values() if 'skipped' not in v), 'scans')
