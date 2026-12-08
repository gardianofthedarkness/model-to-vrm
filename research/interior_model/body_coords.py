"""E0 of plan-em-body-coordinates: one canonical body coordinate for every token of every scan, whatever it covers.

Template body: the pelvis frame at the origin; every other bone segment placed by the median pose of its frame in its
parent's frame (pelvis -> lumbar -> thorax -> neck -> head; thorax -> girdles -> humeri; pelvis -> femora), over the
training scans holding both. Rotations are averaged as matrices and made orthonormal again (SVD). Optional size: a
scan's scale is the median ratio of its link lengths (distance between connected segment origins) to the template's.
A token's body coordinate: its position in its nearest segment's frame (the cache's segpos, cm), scaled, then placed
in that segment's template frame. The same anatomical place gets the same coordinate in every scan up to the body's
own variation, which is what the gate measures (organ centres across scans).
CLI: fit <units cache dir> <train list json or 'all'> <out template json>; gate <units cache dir> <template json> [scans]"""
import os, sys, json, numpy as np

PARENT = dict(lumbar='pelvis', thorax='lumbar', neck='thorax', head='neck', girdle_left='thorax', girdle_right='thorax',
              humerus_left='girdle_left', humerus_right='girdle_right', femur_left='pelvis', femur_right='pelvis')

def frames(skel, segs):
    return {segs[int(r[0])]: (r[1:4].astype(np.float64), r[4:13].reshape(3, 3).astype(np.float64)) for r in skel}

def orth(M):
    u, _, vt = np.linalg.svd(M); R = u @ vt
    if np.linalg.det(R) < 0: u[:, -1] *= -1; R = u @ vt
    return R

def fit(cdir, cases):
    I = json.load(open(os.path.join(cdir, 'index.json'))); segs = I['segments']; rel = {b: [] for b in PARENT}
    for c in cases:
        f = frames(np.load(os.path.join(cdir, c + '.npz'))['skel'], segs)
        for b, a in PARENT.items():
            if a in f and b in f:
                (oa, Aa), (ob, Ab) = f[a], f[b]; rel[b].append((Aa @ (ob - oa), Ab @ Aa.T))
    T = {'pelvis': (np.zeros(3), np.eye(3))}; links = {}
    order = ['lumbar', 'thorax', 'neck', 'head', 'girdle_left', 'girdle_right', 'humerus_left', 'humerus_right', 'femur_left', 'femur_right']
    for b in order:
        a = PARENT[b]
        if a not in T or not rel[b]: continue
        o = np.median(np.array([r[0] for r in rel[b]]), 0); R = orth(np.mean(np.array([r[1] for r in rel[b]]), 0))
        pa, Aa = T[a]; T[b] = (pa + Aa.T @ o, R @ Aa); links[b] = float(np.linalg.norm(o))
    return dict(segments=segs, template={k: dict(origin=v[0].round(3).tolist(), axes=v[1].round(5).tolist()) for k, v in T.items()},
                link_cm={k: round(v, 2) for k, v in links.items()}, pairs={b: len(rel[b]) for b in PARENT}, scans=len(cases))

class BodyCoords:
    def __init__(s, template):
        J = template if isinstance(template, dict) else json.load(open(template)); s.segs = J['segments']
        s.pos = np.zeros((len(s.segs) + 1, 3)); s.ax = np.tile(np.eye(3), (len(s.segs) + 1, 1, 1)); s.ok = np.zeros(len(s.segs) + 1, bool)
        for k, v in J['template'].items():
            i = s.segs.index(k); s.pos[i] = v['origin']; s.ax[i] = np.array(v['axes']); s.ok[i] = True
        s.link = J['link_cm']
    def scale(s, skel):
        """the scan's size against the template: median ratio of its link lengths (1 when none can be measured)"""
        f = frames(skel, s.segs); r = [np.linalg.norm(f[b][0] - f[a][0]) / s.link[b] for b, a in PARENT.items() if a in f and b in f and s.link.get(b, 0) > 1]
        return float(np.median(r)) if r else 1.0
    def __call__(s, seg, segpos, skel=None):
        """body coordinates (cm) for tokens with segment ids seg (-1 or out of range: none) and segpos (cm)"""
        seg = np.asarray(seg, np.int64); seg = np.where((seg < 0) | (seg >= len(s.segs)), len(s.segs), seg)
        k = 1.0 / s.scale(skel) if skel is not None else 1.0
        out = s.pos[seg] + np.einsum('nij,ni->nj', s.ax[seg], np.asarray(segpos, np.float64) * k)
        out[~s.ok[seg]] = np.nan; return out

def gate(cdir, tpl, cases):
    """spread of organ / bone centres across scans (median distance to the across-scan median, cm): body coordinates,
    with and without size scaling, against scanner coordinates centred on the pelvis origin (scans with a pelvis)"""
    I = json.load(open(os.path.join(cdir, 'index.json'))); names = I['leaf_names']; NONE = I['none']; B = BodyCoords(tpl)
    want = ['liver', 'kidney left', 'kidney right', 'urinary bladder', 'heart', 'spleen', 'bone lumbar', 'bone thorax', 'brain']
    pts = {w: {'body': [], 'body_scaled': [], 'scanner_pelvis': []} for w in want}
    for c in cases:
        z = np.load(os.path.join(cdir, c + '.npz')); idx = z['idx'].astype(np.int64); n = z['nodes']
        lab = n[idx[:, 0] * 8 + 4, idx[:, 1] * 8 + 4, idx[:, 2] * 8 + 4].astype(np.int64)    # unit at each token's centre voxel
        lab = np.where(lab == NONE, -1, lab - 1)
        bc = B(z['seg'], z['segpos'].astype(np.float64)); bs = B(z['seg'], z['segpos'].astype(np.float64), z['skel'])
        f = frames(z['skel'], B.segs); cen = (idx * 8 + 3.5) * 0.2
        for w in want:
            m = lab == names.index(w)
            if m.sum() < 5: continue
            if np.isfinite(bc[m]).all(): pts[w]['body'].append(bc[m].mean(0)); pts[w]['body_scaled'].append(bs[m].mean(0))
            if 'pelvis' in f: pts[w]['scanner_pelvis'].append(cen[m].mean(0) - f['pelvis'][0])
    out = {}
    for w, d in pts.items():
        out[w] = {k: (len(v), round(float(np.median(np.linalg.norm(np.array(v) - np.median(np.array(v), 0), axis=1))), 2) if len(v) >= 5 else None) for k, v in d.items()}
    return out

if __name__ == '__main__':
    cmd, cdir = sys.argv[1], sys.argv[2]
    allc = sorted(f[:-4] for f in os.listdir(cdir) if f.endswith('.npz'))
    if cmd == 'fit':
        cases = allc if sys.argv[3] == 'all' else json.load(open(sys.argv[3])); J = fit(cdir, cases)
        json.dump(J, open(sys.argv[4], 'w'), indent=1); print(json.dumps(dict(pairs=J['pairs'], link_cm=J['link_cm']), indent=1))
    else:
        cases = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else allc
        print(json.dumps(gate(cdir, sys.argv[3], cases), indent=1))
