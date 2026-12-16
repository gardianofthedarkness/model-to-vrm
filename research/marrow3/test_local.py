import sys, json, zipfile, time, numpy as np
sys.path.insert(0, 'E:/code/model-to-vrm/research/marrow3'); import leg_chain as LC, enhance_io as IO
RAW = 'E:/interior_data/enhance/raw/ENHANCE-PET_1.6k/'; GT = RAW + 'imaging-data/ground-truth/'
N = IO.names_pb(open(RAW + 'labels.json').read()); Z = {g: zipfile.ZipFile(GT + g + '.zip') for g in ('Peripheral-Bones', 'Vertebrae', 'Ribs')}
for pid in [int(x) for x in sys.argv[1:]]:
    t = time.time(); ct, A = IO.ct('D:/interior_enhance_ct/ct_%04d.nii.gz' % pid)
    pb, Ap = IO.label(Z['Peripheral-Bones'], 'Peripheral-Bones', pid); vt, _ = IO.label(Z['Vertebrae'], 'Vertebrae', pid); rb, _ = IO.label(Z['Ribs'], 'Ribs', pid)
    assert pb.shape == ct.shape and np.allclose(Ap, A, atol=1e-2), (pb.shape, ct.shape)
    arrays, meta = LC.cut_legs(ct, A, pb, vt, rb, N)
    np.savez_compressed('D:/interior_enhance_ct/legs/%04d.npz' % pid, **arrays); json.dump(meta, open('D:/interior_enhance_ct/legs/%04d.json' % pid, 'w'))
    print(pid, round(time.time() - t), 's', {k: v.shape for k, v in arrays.items()}, {s: {k: (round(v, 1) if isinstance(v, float) else {a: round(b, 1) for a, b in v.items()} if k == 'angles' else None) for k, v in m.items() if k in ('angles', 'hip_radius', 'hip_gap', 'knee_gap')} for s, m in meta.items()}, flush=True)
