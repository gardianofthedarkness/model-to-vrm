"""E3 (plan v8 14.19): automatic feasibility filter for teacher muscle labels, adapted from SuperMimic's motion filter.
A muscle label in one scan is flagged when
  side     most of its overlap with the base labels' sided structures is with the other side
  outside  less than half as muscle-bright on the CT (MUSCLE_HU, the standard skeletal-muscle window) as the scan's own
           base muscle labels; when those are themselves mostly outside the window the label is "unjudged";
           first judged against labels_v2's muscle classes, but tissue_types misses deep muscles (obturator internus,
           quadratus lumborum: 40-50 % inside base muscle, ~90 % muscle-bright), so the CT itself is the judge
  pieces   its largest connected piece holds less than half of it
  volume   its log volume is further than VOL_MAD robust deviations (median absolute deviation, scaled to a standard
           deviation) from the median of the same muscle over all scans; skipped where the muscle touches the scan's
           edge or its unknown region, or a bone in its slices leaves the scan (cut muscles are small for a real reason)
Majority rules need no tuning; VOL_MAD and MUSCLE_HU are the chosen numbers (docs/hardcoded-numbers.md).
args: <labels_v2 dir> <teacher dir (npz 'labels')> <teacher class json> <out json>   (CT read remotely, ct_remote.py)"""
import os, sys, json, numpy as np
from scipy import ndimage as ndi
VOL_MAD = 3.0
MUSCLE_HU = (-29, 150)    # skeletal muscle window of CT body-composition work (Mitsiopoulos 1998; Alberta protocol)
EDGE_BAND, EDGE_SLICES, EDGE_WIDE = 3, 1, 0.295   # measured by edge_band.py on labels_v2t (1226 scans), not chosen
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edge_band import ends, width

def per_scan(L, M, classes, ids, CT=None):
    mus = np.isin(L, [v for k, v in ids.items() if any(w in k for w in ('femoris', 'gluteus', 'iliopsoas', 'autochthon', 'deltoid', 'spinatus',
                  'subscapularis', 'trapezius', 'sartorius', 'thigh_', 'triceps', 'teres', 'serratus', 'pectoralis', 'coracobrach'))] + [6])
    # sides are judged against the base labels' own left/right structures (a scan without a spine has no midline;
    # the first version guessed the image centre and flagged correct labels in two scans)
    lv = np.isin(L, [v for k, v in ids.items() if k.endswith('_left')]); rv = np.isin(L, [v for k, v in ids.items() if k.endswith('_right')])
    unk = ndi.binary_dilation(L == 255)
    # the label grid can reach past where the CT ends (crop padding), so a muscle is also cut when it reaches the first
    # or last slice that holds any body (E3 on 220 scans: "uncut" sartorius still varied 2x, vastus lateralis 2.8x)
    zb = np.where(((L > 0) & (L != 255)).any((0, 1)))[0]; zlo, zhi = (zb.min(), zb.max()) if len(zb) else (0, L.shape[2] - 1)
    # MuscleMap stops labelling a muscle short of the scan's end (s1009: femur reaches the last slice, sartorius stops 5 cm
    # before it, 4 mL), so the muscle itself rarely touches the edge. A muscle is cut when a bone lying in its slices is
    # cut: the limb or trunk segment it belongs to leaves the scan. The bone labels stop short of the edge too (s1234:
    # femur from slice 4), so a bone end counts as cut when it lies within EDGE_BAND slices of the edge AND ends on a
    # wide slice (a real end tapers); both measured on all scans by edge_band.py
    bz = []
    for k, e0, e1, p0, p1, z0, z1 in ends(L, ids):
        a0, a1 = width(p0, EDGE_SLICES), width(p1, EDGE_SLICES)
        if (e0 <= EDGE_BAND and a0 >= EDGE_WIDE) or (e1 <= EDGE_BAND and a1 >= EDGE_WIDE) or e0 <= 0 or e1 <= 0:
            bz.append((z0, z1))
    # the scan's own base muscle labels set its reference: a noisy low-dose CT or fat-infiltrated muscle leaves even
    # correct muscle partly outside MUSCLE_HU (E3 v6: 22 scans had most muscles "outside"; noise std ~100 HU vs ~20, or
    # muscle median HU -80..-15 with air/fat at their usual -1000/-100), so brightness is judged relative to it
    ref = float(((CT[mus] >= MUSCLE_HU[0]) & (CT[mus] <= MUSCLE_HU[1])).mean()) if CT is not None and mus.any() else None
    out = {}
    for c in classes:
        m = M == c['value']; n = int(m.sum())
        if n < 50 or c['anatomy'] in ('femur', 'tibia', 'fibula', 'patella', 'ilium', 'sacrum'): continue
        r = dict(ml=n * 3.375e-3)
        if c['side'] in ('left', 'right'):
            a, b = int((m & lv).sum()), int((m & rv).sum())
            if a + b >= 50: r['side'] = (a if c['side'] == 'left' else b) / (a + b)   # share of its sided overlap on its own side
        r['muscle'] = float((m & mus).sum()) / n
        if CT is not None: r['bright'] = float(((CT[m] >= MUSCLE_HU[0]) & (CT[m] <= MUSCLE_HU[1])).mean()); r['ref'] = ref
        lab, k = ndi.label(m); r['largest'] = float(np.bincount(lab.ravel())[1:].max()) / n if k else 0
        r['cut'] = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any() or m[:, :, 0].any() or m[:, :, -1].any() or (m & unk).any() or m[:, :, zlo].any() or m[:, :, zhi].any())
        if not r['cut'] and bz:
            zm = np.where(m.any((0, 1)))[0]; r['cut'] = any(a <= zm.max() and b >= zm.min() for a, b in bz)
        out['%s|%s' % (c['anatomy'], c['side'])] = r
    return out

def judge(R):
    """per-scan results {case: per_scan(...)} -> flags and counts (the volume spread is taken over all scans in R)"""
    # volume rule: robust spread of each muscle (both sides pooled) over uncut instances
    vols = {}
    for c, d in R.items():
        for k, r in d.items():
            if not r['cut']: vols.setdefault(k.split('|')[0], []).append(np.log(r['ml']))
    stat = {a: (float(np.median(v)), 1.4826 * float(np.median(np.abs(np.array(v) - np.median(v)))) or 1e-6) for a, v in vols.items() if len(v) >= 5}
    flags = {}; count = {'side': 0, 'outside': 0, 'unjudged': 0, 'pieces': 0, 'volume': 0}; total = 0
    for c, d in R.items():
        for k, r in d.items():
            total += 1; f = []
            if r.get('side', 1) < 0.5: f.append('side')
            ref = r.get('ref')
            if ref is not None and ref < 0.5: f.append('unjudged')    # the scan's own muscles fail the window: CT cannot vouch
            elif r.get('bright', r['muscle']) / (ref or 1) < 0.5: f.append('outside')
            if r['largest'] < 0.5: f.append('pieces')
            a = k.split('|')[0]
            if not r['cut'] and a in stat and abs(np.log(r['ml']) - stat[a][0]) > VOL_MAD * stat[a][1]: f.append('volume')
            for x in f: count[x] += 1
            if f: flags.setdefault(c, {})[k] = dict(f=f, **{x: round(y, 3) if isinstance(y, float) else y for x, y in r.items()})
    n_flag = sum(len(v) for v in flags.values())
    by_muscle = {}
    for c, d in flags.items():
        for k in d: by_muscle[k.split('|')[0]] = by_muscle.get(k.split('|')[0], 0) + 1
    return dict(total=total, flagged=n_flag, by_rule=count, by_muscle=by_muscle, flags=flags)

if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ct_remote import ct
    lv2, td, cj, outf = sys.argv[1:5]
    ids = json.load(open(os.path.join(lv2, 'label_ids_v2.json')))['ids']; classes = json.load(open(cj))['labels']
    R = {}
    for f in sorted(os.listdir(td)):
        if not f.endswith('.npz'): continue
        c = f[:-4]; CT = ct(c, os.path.join(os.path.dirname(outf), '_ct_tmp'))
        R[c] = per_scan(np.load(os.path.join(lv2, f))['labels'], np.load(os.path.join(td, f))['labels'], classes, ids, CT); print(c, flush=True)
    D = judge(R); json.dump(D, open(outf, 'w'), indent=1); total, n_flag, count, by_muscle = D['total'], D['flagged'], D['by_rule'], D['by_muscle']
    print('muscle labels', total, '| flagged', n_flag, '(%.1f %%)' % (100 * n_flag / max(total, 1)), '| by rule', count)
    print('most flagged:', sorted(by_muscle.items(), key=lambda kv: -kv[1])[:12])
