# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "SimpleITK", "pydicom"]
# ///
"""C4 of plan-body-compartments, CPU: the VSD whole-body post-mortem CTs (decision D2, 2026-12-07) as 1.5 mm NIfTI
scans for labelling. Per archive in <repo>/raw/8270365/: each Thorax, Abdomen and Lower_limb series pair becomes one
scan (regions are separate acquisitions in their own patient frames, so they are kept as separate partial scans, not
stitched). Of the two reconstructions per region the smoother one is used (lower mean absolute Laplacian of HU in the
middle slice: the soft-tissue kernel), as TotalSegmentator expects. Adults only (age from the series name).
Writes <repo>/ct15/<archive>_<region>.nii.gz and <repo>/ct15/index.json (age, sex, region, kernel, native spacing,
patient position, size). Skips scans already in the repo. env: REGIONS (Thorax,Abdomen,Lower_limb), ARCHIVES (comma list), REDO (scan keys to make again), LIMIT. args: <repo>"""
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

def bounds(img):
    """physical box (mm) of an image: min and max corner over its 8 corners"""
    sz = np.array(img.GetSize()) - 1; C = [img.TransformIndexToPhysicalPoint([int(a), int(b), int(c)]) for a in (0, sz[0]) for b in (0, sz[1]) for c in (0, sz[2])]
    C = np.array(C); return C.min(0), C.max(0)

def stitch(imgs):
    """stations of one region (same patient frame) onto one 1.5 mm grid in the first station's orientation; where two
    overlap, the first one that has a value there"""
    d = np.array(imgs[0].GetDirection()).reshape(3, 3); P = []
    for im in imgs:
        sz = np.array(im.GetSize()) - 1
        P += [im.TransformIndexToPhysicalPoint([int(a), int(b), int(c)]) for a in (0, sz[0]) for b in (0, sz[1]) for c in (0, sz[2])]
    Q = np.array(P) @ d; lo, hi = Q.min(0), Q.max(0); size = np.ceil((hi - lo) / 1.5).astype(int) + 1
    ref = sitk.Image([int(x) for x in size], sitk.sitkInt16); ref.SetSpacing((1.5, 1.5, 1.5)); ref.SetDirection(imgs[0].GetDirection()); ref.SetOrigin(tuple((d @ lo).tolist()))
    acc = None
    for im in imgs:
        a = sitk.GetArrayFromImage(sitk.Resample(im, ref, sitk.Transform(), sitk.sitkLinear, -2000, sitk.sitkInt16))
        acc = a if acc is None else np.where(acc == -2000, a, acc)
    acc[acc == -2000] = -1024; out = sitk.GetImageFromArray(acc); out.CopyInformation(ref); return out

pending = []
for zf in zips:
    arch = os.path.basename(zf)[:-4]
    if not any(k.startswith(arch + '_') for k in os.environ.get('REDO', '').split(',')) and any(k.startswith(arch + '_') for k in INDEX) and all('ct15/%s.nii.gz' % k in fl or 'skipped' in v for k, v in INDEX.items() if k.startswith(arch + '_')): log(arch, 'done before'); continue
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
        if 'ct15/%s.nii.gz' % key in fl and key not in os.environ.get('REDO', '').split(','): log(key, 'already there'); continue
        age, sex = ss[0][1], ss[0][2]
        if age < 18: log(key, 'skipped: age', age); INDEX[key] = dict(skipped='minor'); continue
        tmp = tempfile.mkdtemp(); cand = []
        for s, _, _, files in ss:
            try: img = read_series(z, files, tmp)
            except Exception as ex: log(key, s, 'unreadable', type(ex).__name__); continue
            d0 = pydicom.dcmread(io.BytesIO(z.read(files[0])), stop_before_pixels=True)
            b = bounds(img); cand.append(dict(s=s, img=img, r=roughness(img), kern=str(getattr(d0, 'ConvolutionKernel', '')), pp=str(getattr(d0, 'PatientPosition', '')),
                                             lo=b[0], hi=b[1], d=np.array(img.GetDirection()).reshape(3, 3)))
        shutil.rmtree(tmp, ignore_errors=True)
        if not cand: INDEX[key] = dict(skipped='unreadable'); continue
        parts = []                                                                              # stations: series covering the same box (two kernels of one acquisition)
        for c in cand:
            for q in parts:
                if np.abs(q[0]['lo'] - c['lo']).max() < 5 and np.abs(q[0]['hi'] - c['hi']).max() < 5: q.append(c); break
            else: parts.append([c])
        pick = [min(q, key=lambda c: c['r']) for q in parts]                                    # per station the smoother reconstruction
        out = stitch([c['img'] for c in pick]) if len(pick) > 1 else to15(pick[0]['img'])
        sitk.WriteImage(out, 'ct15/%s.nii.gz' % key, useCompression=True)
        INDEX[key] = dict(archive=arch, region=reg, series=[c['s'] for c in pick], age=age, sex=sex, kernel=[c['kern'] for c in pick], roughness=[round(c['r'], 1) for c in pick],
                          patient_position=pick[0]['pp'], stations=len(pick), native_spacing=[round(x, 3) for x in pick[0]['img'].GetSpacing()], size15=list(out.GetSize()))
        log(key, INDEX[key]); pending.append(key)
    z.close(); os.remove(p)
    if len(pending) >= 10 or zf == zips[-1]:
        json.dump(INDEX, open('ct15/index.json', 'w'), indent=1)
        api.upload_folder(folder_path='ct15', path_in_repo='ct15', repo_id=R, repo_type='dataset', commit_message='VSD 1.5 mm scans (%d)' % len(pending))
        for k in pending: os.remove('ct15/%s.nii.gz' % k)
        pending = []
json.dump(INDEX, open('ct15/index.json', 'w'), indent=1); api.upload_file(path_or_fileobj='ct15/index.json', path_in_repo='ct15/index.json', repo_id=R, repo_type='dataset')
log('done', sum(1 for v in INDEX.values() if 'skipped' not in v), 'scans')
