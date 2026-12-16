"""Read one ENHANCE.PET scan's label maps (local zips or any zipfile objects) as arrays on the CT's grid."""
import gzip, numpy as np, nibabel as nib
def names_pb(labels_json_text):
    return {int(k): v for k, v in eval(labels_json_text.replace('null', 'None'))['clin_ct_peripheral_bones'].items()}
def label(z, group, pid):
    im = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(gzip.decompress(z.read('%s/%04d.nii.gz' % (group, pid)))))
    return np.asarray(im.dataobj).astype(np.uint8), im.affine
def ct(path):
    im = nib.as_closest_canonical(nib.load(path)); return np.asarray(im.dataobj, dtype=np.int16), im.affine
