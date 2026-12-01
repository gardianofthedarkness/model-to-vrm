"""Measure how a scan's edge shows up in the base bone labels (feeds label_filter's cut test, E3 plan v8 14.19).
TotalSegmentator stops a bone label a few slices short of where the scan cuts it (s1234: body from slice 1, femur from 4),
so "the bone touches the edge" misses cuts. Two facts from all scans decide it instead:
  width  a cut bone ends on a full cross-section; a real anatomical end tapers (median end slice 0.07 of the bone's
         median slice area). WIDE is the end-area share where bone ends at gap 0 (cut) and gap > FAR slices (real ends)
         are misjudged equally often.
  band   for each gap g, the share of wide ends mixes cut ends (share as at gap 0) and real ends (share as past FAR):
         P(cut | wide, g) follows; BAND is the last gap before that drops under one half.
On labels_v2t (1226 scans): WIDE 0.305, BAND 4 (P = 1.00, 0.94, 0.78, 0.82, 0.67, then 0.44).
args: <labels dir> <out json>"""
import os, sys, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
BONES = ('femur', 'tibia', 'fibula', 'patella', 'hip_', 'sacrum', 'vertebrae', 'humerus', 'ulna', 'radius', 'scapula', 'clavicula', 'rib_', 'sternum')
FAR = 30   # gaps past this are taken as real ends; only used as the reference set
G = {}

def ends(L, ids):
    """[(name, gap_low, gap_high, end_area_low, end_area_high)] per bone; gaps in slices to the body's first/last slice,
    end areas as a share of the bone's median slice area"""
    A = np.stack([np.bincount(L[:, :, z].ravel(), minlength=256) for z in range(L.shape[2])], 1)   # label x slice areas, one pass
    zb = np.where(A[1:255].sum(0))[0]
    if not len(zb): return []
    zlo, zhi = zb.min(), zb.max(); out = []
    for k, v in ids.items():
        if not k.startswith(BONES): continue
        area = A[v]; z = np.where(area)[0]
        if len(z) < 3: continue
        med = float(np.median(area[z]))
        out.append((k, int(z.min() - zlo), int(zhi - z.max()), float(area[z.min()]) / med, float(area[z.max()]) / med))
    return out

def _one(f):
    return f[:-4], ends(np.load(os.path.join(G['d'], f))['labels'], G['ids'])

def _init(d, ids): G.update(d=d, ids=ids)

def band(E):
    g = np.array([x for o in E.values() for e in o for x in e[1:3]]); a = np.array([x for o in E.values() for e in o for x in e[3:5]])
    cut, far = a[g == 0], a[g > FAR]
    ts = np.linspace(0, 1.5, 301); wide = float(ts[int(np.argmin([abs((cut < t).mean() - (far >= t).mean()) for t in ts]))])
    wc, wf = (cut >= wide).mean(), (far >= wide).mean(); post = []
    for k in range(1, FAR):
        s = (a[g == k] >= wide).mean(); p = max(0.0, (s - wf) / (wc - wf)); post.append(float(p * wc / s) if s else 0.0)
    b = next((k for k, p in enumerate(post, 1) if p < 0.5), FAR) - 1
    return dict(wide=round(wide, 3), band=b, posterior=[round(p, 2) for p in post[:12]])

if __name__ == '__main__':
    d, out = sys.argv[1:3]; ids = json.load(open(os.path.join(d, 'label_ids_v2.json')))['ids']
    fs = sorted(f for f in os.listdir(d) if f.endswith('.npz'))
    with ProcessPoolExecutor(8, initializer=_init, initargs=(d, ids)) as ex: E = dict(ex.map(_one, fs, chunksize=8))
    r = band(E); r['scans'] = len(E); json.dump(r, open(out, 'w'), indent=1); print(r)
