"""Measure how a scan's edge shows up in the base bone labels (feeds label_filter's cut test, E3 plan v8 14.19).
TotalSegmentator stops a bone label a few slices short of where the scan cuts it (s1234: body from slice 1, femur from 4),
so "the bone touches the edge" misses cuts. Two facts from all scans decide it instead:
  width  a cut bone ends on a full cross-section; a real anatomical end tapers (median end slice 0.07 of the bone's
         median slice area). WIDE is the end-area share where bone ends at gap 0 (cut) and gap > FAR slices (real ends)
         are misjudged equally often.
  band   for each gap g, the share of wide ends mixes cut ends (share as at gap 0) and real ends (share as past FAR):
         P(cut | wide, g) follows; BAND is the last gap before that drops under one half.
Gaps are taken under the bone's own footprint (tilted patients). How many end slices the width looks at is chosen by the
same equal-error test. On labels_v2t (1226 scans): 1 slice, WIDE 0.295, BAND 3, error 8 % (P = 0.93, 0.72, 0.60, then 0.04).
args: <labels dir> <out json>"""
import os, sys, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
BONES = ('femur', 'tibia', 'fibula', 'patella', 'hip_', 'sacrum', 'vertebrae', 'humerus', 'ulna', 'radius', 'scapula', 'clavicula', 'rib_', 'sternum')
FAR = 30   # gaps past this are taken as real ends; only used as the reference set
PROFILE = 8   # end slices kept per bone end; the number actually used is chosen from the data in band()
G = {}

def ends(L, ids):
    """[(name, gap_low, gap_high, end_area_low, end_area_high)] per bone; gaps in slices to the body's first/last slice,
    end areas as a share of the bone's median slice area"""
    A = np.stack([np.bincount(L[:, :, z].ravel(), minlength=256) for z in range(L.shape[2])], 1)   # label x slice areas, one pass
    if not A[1:255].sum(): return []
    # the edge is measured under each bone's own footprint: a tilted patient leaves the scan earlier on one side (s0120:
    # right thigh 15 slices before the left)
    B = (L > 0) & (L != 255); has = B.any(2); zf = np.where(has, B.argmax(2), 10 ** 6); zl = np.where(has, L.shape[2] - 1 - B[:, :, ::-1].argmax(2), -1)
    bv = np.array([v for k, v in ids.items() if k.startswith(BONES)]); lut = np.zeros(256, bool); lut[bv] = True
    X, Y, Z = np.nonzero(lut[L]); lab = L[X, Y, Z]; out = []
    for k, v in ids.items():
        if not k.startswith(BONES): continue
        area = A[v]; z = np.where(area)[0]
        if len(z) < 3: continue
        s = lab == v; x, y = X[s], Y[s]
        med = float(np.median(area[z])); lo = area[z.min():z.min() + PROFILE] / med; hi = area[max(0, z.max() - PROFILE + 1):z.max() + 1][::-1] / med
        out.append((k, int(z.min() - zf[x, y].min()), int(zl[x, y].max() - z.max()), [round(float(q), 3) for q in lo], [round(float(q), 3) for q in hi], int(z.min()), int(z.max())))
    return out

def _one(f):
    return f[:-4], ends(np.load(os.path.join(G['d'], f))['labels'], G['ids'])

def _init(d, ids): G.update(d=d, ids=ids)

def width(prof, n):
    """end width seen over the bone's last n slices (the labeller often thins the very last slice)"""
    return max(prof[:n]) if len(prof) else 0.0

def band(E):
    g = np.array([x for o in E.values() for e in o for x in e[1:3]]); P = [x for o in E.values() for e in o for x in e[3:5]]
    best = None
    for n in range(1, PROFILE + 1):    # how many end slices to look at: the one that best separates cut from real ends
        a = np.array([width(p, n) for p in P]); cut, far = a[g == 0], a[g > FAR]
        ts = np.linspace(0, 1.5, 301); e = [abs((cut < t).mean() - (far >= t).mean()) for t in ts]; t = float(ts[int(np.argmin(e))])
        err = float((cut < t).mean() + (far >= t).mean()) / 2
        if best is None or err < best[0]: best = (err, n, t, a)
    err, n, wide, a = best; cut, far = a[g == 0], a[g > FAR]
    wc, wf = (cut >= wide).mean(), (far >= wide).mean(); post = []
    for k in range(1, FAR):
        s = (a[g == k] >= wide).mean(); p = max(0.0, (s - wf) / (wc - wf)); post.append(float(p * wc / s) if s else 0.0)
    b = next((k for k, p in enumerate(post, 1) if p < 0.5), FAR) - 1
    return dict(slices=n, wide=round(wide, 3), band=b, error=round(err, 3), posterior=[round(p, 2) for p in post[:12]])

if __name__ == '__main__':
    d, out = sys.argv[1:3]; ids = json.load(open(os.path.join(d, 'label_ids_v2.json')))['ids']
    fs = sorted(f for f in os.listdir(d) if f.endswith('.npz'))
    with ProcessPoolExecutor(8, initializer=_init, initargs=(d, ids)) as ex: E = dict(ex.map(_one, fs, chunksize=8))
    r = band(E); r['scans'] = len(E); json.dump(r, open(out, 'w'), indent=1); print(r)
