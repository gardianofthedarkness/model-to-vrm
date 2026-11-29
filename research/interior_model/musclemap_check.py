"""M1 checks (plan v8 14.18) for MuscleMap labels on TotalSegmentator scans, all automatic:
  inside_group  share of a MuscleMap muscle's voxels inside its TotalSegmentator group (same side), where one exists
  inside_muscle share inside any muscle of labels_v2 (named muscle or tissue_types skeletal muscle)
  side_ok       share of a left (right) muscle's voxels on the patient's left (right) of the spine's midline
  slice_gaps    axial slices with none of the muscle between slices that have it (a 2D model's jitter), per muscle
  volume_ml     per muscle
args: <labels_v2 dir> <musclemap dir (npz)> <musclemap class json> <out json> [cases]"""
import os, sys, json, numpy as np

GROUP = {  # MuscleMap anatomy -> labels_v2 group name (side appended); only where TotalSegmentator has that group
    'vastus lateralis': 'quadriceps_femoris', 'vastus intermedius': 'quadriceps_femoris', 'vastus medialis': 'quadriceps_femoris',
    'rectus femoris': 'quadriceps_femoris', 'sartorius': 'sartorius', 'gracilis': 'thigh_medial_compartment',
    'adductor magnus': 'thigh_medial_compartment', 'adductor longus': 'thigh_medial_compartment', 'adductor brevis': 'thigh_medial_compartment',
    'semimembranosus': 'thigh_posterior_compartment', 'semitendinosus': 'thigh_posterior_compartment',
    'biceps femoris long head': 'thigh_posterior_compartment', 'biceps femoris short head': 'thigh_posterior_compartment',
    'gluteus maximus': 'gluteus_maximus', 'gluteus medius': 'gluteus_medius', 'gluteus minimus': 'gluteus_minimus',
    'iliacus': 'iliopsoas', 'psoas major': 'iliopsoas', 'erector spinae': 'autochthon', 'thoracolumbar multifidus': 'autochthon',
    'deltoid': 'deltoid', 'supraspinatus': 'supraspinatus', 'infraspinatus': 'infraspinatus', 'subscapularis': 'subscapularis',
    'trapezius': 'trapezius'}

def check(L, M, ids, classes):
    muscle_ids = [v for k, v in ids.items() if any(w in k for w in ('femoris', 'gluteus', 'iliopsoas', 'autochthon', 'deltoid', 'spinatus',
                  'subscapularis', 'trapezius', 'sartorius', 'thigh_', 'triceps', 'teres', 'serratus', 'pectoralis', 'coracobrach'))] + [6]
    anymus = np.isin(L, muscle_ids)
    sp = np.isin(L, [v for k, v in ids.items() if k.startswith('vertebrae') or k == 'sacrum'])
    mid = np.argwhere(sp)[:, 0].mean() if sp.sum() > 100 else L.shape[0] / 2
    X = np.arange(L.shape[0])[:, None, None]; left = X < mid                    # patient-left at low x (labels_v1, all 1,168 sided scans)
    out = {}
    for c in classes:
        m = M == c['value']; n = int(m.sum())
        if n < 50: continue
        side = c['side']; g = GROUP.get(c['anatomy']); r = dict(volume_ml=round(n * 3.375e-3, 1))
        r['inside_muscle'] = round(float((m & anymus).sum()) / n, 3)
        if g and side in ('left', 'right') and (g + '_' + side) in ids:
            gm = L == ids[g + '_' + side]
            if gm.sum() > 50: r['inside_group'] = round(float((m & gm).sum()) / n, 3)
        if side in ('left', 'right'): r['side_ok'] = round(float((m & (left if side == 'left' else ~left)).sum()) / n, 3)
        zs = np.where(m.any((0, 1)))[0]; r['slice_gaps'] = int((zs[-1] - zs[0] + 1) - len(zs)) if len(zs) else 0
        out['%s %s' % (c['anatomy'], side)] = r
    return out

if __name__ == '__main__':
    lv2, mmd, mmj, outf = sys.argv[1:5]
    ids = json.load(open(os.path.join(lv2, 'label_ids_v2.json')))['ids']; classes = json.load(open(mmj))['labels']
    cases = sys.argv[5].split(',') if len(sys.argv) > 5 else sorted(f[:-4] for f in os.listdir(mmd) if f.endswith('.npz'))
    R = {}
    for c in cases:
        p = os.path.join(mmd, c + '.npz')
        if not os.path.exists(p): continue
        L = np.load(os.path.join(lv2, c + '.npz'))['labels']; M = np.load(p)['labels']
        assert L.shape == M.shape, (c, L.shape, M.shape)
        R[c] = check(L, M, ids, classes); print(c, len(R[c]), 'muscles', flush=True)
    # summary per muscle (anatomy, both sides) over scans
    agg = {}
    for c, d in R.items():
        for k, r in d.items():
            a = agg.setdefault(k.rsplit(' ', 1)[0], {x: [] for x in ('inside_group', 'inside_muscle', 'side_ok', 'slice_gaps', 'volume_ml')})
            for x in a:
                if x in r: a[x].append(r[x])
    summ = {k: {x: (round(float(np.median(v)), 3) if v else None) for x, v in a.items()} | {'scans': len(a['volume_ml'])} for k, a in agg.items()}
    json.dump(dict(per_scan=R, summary=summ), open(outf, 'w'), indent=1)
    for k, s in sorted(summ.items(), key=lambda kv: (kv[1]['inside_group'] is None, kv[1]['inside_group'] or 0)):
        print('%-40s scans %2d  in group %-6s in muscle %-6s side %-6s gaps %-4s vol %s' % (k, s['scans'], s['inside_group'], s['inside_muscle'], s['side_ok'], s['slice_gaps'], s['volume_ml']))
