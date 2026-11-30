"""Load one TotalSegmentator scan's CT on the labels_v1 crop (the grid of every label set here), read remotely from the
dataset zip in the private repo: only that scan's bytes are fetched. ct(case, tmp_dir) -> float32 HU array."""
import os, sys, json, zipfile, io, numpy as np, nibabel as nib
sys.path.insert(0, r'E:\code\model-to-vrm\model_to_vrm\common')
from vault import get
from huggingface_hub import HfFileSystem, hf_hub_download
REPO = 'gardianofthedarkness/totalsegmentator-ct-v201'; T = get('huggingface')
fs = HfFileSystem(token=T); Z = zipfile.ZipFile(fs.open('datasets/%s/raw/Totalsegmentator_dataset_v201.zip' % REPO, 'rb', block_size=8 << 20))
PRE = {n[:-len('ct.nii.gz')].rstrip('/').rsplit('/', 1)[-1]: n[:-len('ct.nii.gz')] for n in Z.namelist() if n.endswith('/ct.nii.gz')}
def ct(c, tmp):
    m = json.load(open(hf_hub_download(REPO, 'codes_v1/%s.json' % c, repo_type='dataset', token=T, local_dir=tmp)))
    lo = np.array(m['crop_lo']); hi = lo + np.array(m['crop_shape'])
    p = os.path.join(tmp, c + '.nii.gz'); open(p, 'wb').write(Z.read(PRE[c] + 'ct.nii.gz'))
    CT = np.asanyarray(nib.load(p).dataobj).astype(np.float32); os.remove(p)
    pad = [(0, max(0, h - n)) for h, n in zip(hi, CT.shape)]
    if any(q[1] for q in pad): CT = np.pad(CT, pad, constant_values=-1024)
    return CT[tuple(slice(x, y) for x, y in zip(lo, hi))]
