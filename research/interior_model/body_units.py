"""C1 of plan-body-compartments: body units, the body's version of game.py (MARROW-S1's labeller), on body_cache.

MARROW stopped shattering when its targets became whole named structures instead of CT-intensity classes; the body
cache still carries the intensity classes (C0: about 95% of the truth's pieces). Units here (a cut of the label tree
combined with the bone segments every scan carries):
  bone     skeletal leaves; one unit per bone segment (head, neck, thorax, lumbar, pelvis, girdle / humerus / femur
           per side): what one segment carries moves as one rigid group.
  muscle   muscle leaves and unnamed skeletal muscle; one unit per segment and side (side = sign of the token's
           left-right coordinate in its segment frame; limb and girdle segments are sided already). Unnamed muscle
           needs no name, so partial muscle labels stop mattering.
  lung     lobes and trachea; one unit per side.
  organs   each other named leaf (liver, heart, kidneys, breasts, brain, ...): its own unit; the digestive tract one
           unit ('gut'); all blood vessels one unit ('vessels').
  fat layer  subcutaneous fat.
  intensity classes (gas, other fat, other lean, dense unlabelled): no unit of their own. Each connected piece joins
           the unit holding most of its border, when that unit holds more than half of it (specks inside a muscle,
           bowel gas, air at the skin); otherwise the piece is 'other soft' (real filler tissue).
  small units: a unit whose median volume over the fitting scans is below one 16 mm token (4.1 ml) cannot be
           generated at the token size; it joins the unit it shares most border with.
Partial-label targets (sets of leaves) take the unit their leaves agree on, else unknown.
usage: body_units.py fit <body_cache dir> <rules json> [scan ids]     learn the small-unit merges
       body_units.py check <body_cache dir> <rules json> [scan ids]   pieces and stray share per unit, truth leaves vs units
       body_units.py apply <body_cache dir> <rules json> <out dir> [scan ids]"""
import os, sys, json, numpy as np, cc3d
from scipy import ndimage as ndi
F = 8; TOKEN_ML = 16 ** 3 / 1000.0; UNK = -1; VOX_ML = 8 / 1000.0
INTENSITY = ('class:gas', 'class:other fat', 'class:other lean', 'class:dense unlabelled')

class Tree:
    def __init__(s, I):
        s.I = I; s.tn = I['target_names']; s.par = I['parent']; s.leaves = I['leaves']; s.NT = len(s.tn); s.segs = I['segments']
    def path(s, t):
        p = [s.tn[t]]
        while t < len(s.par) and s.par[t] is not None and s.par[t] >= 0: t = s.par[t]; p.append(s.tn[t])
        return p

def role(T, l):
    n = T.tn[l]; p = T.path(l)
    if n == 'outside': return ('fixed', 'outside')
    if n == 'class:subcutaneous fat': return ('fixed', 'fat layer')
    if n in INTENSITY: return ('absorb', n)
    if 'skeletal element' in p or 'subdivision of skeletal system' in p: return ('bone', None)
    if 'muscle organ' in p or n == 'class:skeletal muscle (unnamed)': return ('muscle', None)
    if 'lobe of lung' in p or n == 'trachea': return ('lung', None)
    if 'subdivision of digestive tract' in p: return ('fixed', 'gut')
    if 'blood vessel' in p: return ('fixed', 'vessels')
    return ('fixed', n.replace('_', ' '))

def base_units(T):
    R = {l: role(T, l) for l in T.leaves}
    u = set(r[1] for r in R.values() if r[0] == 'fixed') | {'other soft'}
    u |= {'bone ' + s for s in T.segs} | {'lung left', 'lung right'}
    u |= {'muscle ' + s for s in T.segs if '_' in s} | {'muscle %s %s' % (s, d) for s in T.segs if '_' not in s for d in ('left', 'right')}
    return R, sorted(u)

class Cutter:
    def __init__(s, cdir, rules=None):
        s.I = json.load(open(os.path.join(cdir, 'index.json'))); s.T = Tree(s.I); s.R, s.units = base_units(s.T); s.cdir = cdir
        s.rules = rules or dict(merge={}, left_sign=None); s.uid = {u: k for k, u in enumerate(s.units)}
        T = s.T; s.kind = np.zeros(T.NT + 1, np.int64); s.fixed = np.full(T.NT + 1, UNK, np.int64); s.absorb = np.zeros(T.NT + 1, bool)
        for t in range(T.NT):
            rs = set(s.R[T.leaves[k]] for k in s.I['target_leaves'][t]) if t < len(s.I['target_leaves']) else set()
            if len(rs) != 1: continue
            r = next(iter(rs))
            if r[0] == 'fixed': s.fixed[t] = s.uid[r[1]]
            elif r[0] == 'absorb': s.absorb[t] = True
            else: s.kind[t] = {'bone': 1, 'muscle': 2, 'lung': 3}[r[0]]
    def scan(s, c): return np.load(os.path.join(s.cdir, c + '.npz'))
    def left_sign(s, scans):
        T = s.T; v = []
        for c in scans[:20]:
            z = s.scan(c); n = z['nodes']; idx = z['idx'].astype(np.int64); cen = n[idx[:, 0] * F + 4, idx[:, 1] * F + 4, idx[:, 2] * F + 4]
            for name, sg in (('femur_left', 1), ('femur_right', -1), ('humerus_left', 1), ('humerus_right', -1), ('kidney_left', 1), ('kidney_right', -1), ('hip_left', 1), ('hip_right', -1)):
                if name in T.tn:
                    m = cen == T.tn.index(name)
                    if m.sum() > 3: v.append(sg * np.median(z['segpos'][m, 0].astype(np.float32)))
        return float(np.sign(np.sum(np.sign(v))) or 1.0)
    def units_of(s, z, merged=True):
        """per-voxel unit id (UNK = no target) for one cached scan"""
        T = s.T; nodes = z['nodes'].astype(np.int64); n = np.minimum(nodes, T.NT); G = np.array(nodes.shape) // F
        seg = np.full(G, -1, np.int64); sx = np.zeros(G, np.float32); ii = tuple(z['idx'].astype(np.int64).T)
        seg[ii] = z['seg']; sx[ii] = z['segpos'][:, 0].astype(np.float32)
        up = lambda a: a.repeat(F, 0).repeat(F, 1).repeat(F, 2)
        seg = up(seg); left = up(sx * s.rules['left_sign'] > 0)
        U = s.fixed[n].copy(); kd = s.kind[n]
        names = []                                                                         # unit name per (kind, segment, side) combination
        for k, nm in ((1, 'bone'), (2, 'muscle'), (3, 'lung')):
            m = kd == k
            if not m.any(): continue
            sg = seg[m]; lf = left[m]; code = (sg + 1) * 2 + lf; out = np.full(m.sum(), s.uid['other soft'])
            for cv in np.unique(code):
                si = cv // 2 - 1; side = 'left' if cv % 2 else 'right'; segn = T.segs[si] if si >= 0 else None
                if nm == 'lung': name = 'lung ' + side
                elif segn is None: name = 'other soft'
                elif nm == 'bone': name = 'bone ' + segn
                else: name = 'muscle ' + segn if '_' in segn else 'muscle %s %s' % (segn, side)
                out[code == cv] = s.uid[name]
            U[m] = out
        # intensity pieces: join the unit holding most of their border (> half), else other soft
        a = s.absorb[n]
        if a.any():
            lab, npc = cc3d.connected_components(a, connectivity=26, return_N=True); lab = lab.astype(np.int64)
            ring = ndi.binary_dilation(a, np.ones((3, 3, 3), bool)) & ~a
            pl = ndi.maximum_filter(lab, 3)[ring]; ul = U[ring]; ok = (pl > 0) & (ul != UNK)
            NU = len(s.units); h = np.bincount(pl[ok] * NU + ul[ok], minlength=(npc + 1) * NU).reshape(npc + 1, NU)
            best = h.argmax(1); tot = h.sum(1); win = np.where(h[np.arange(npc + 1), best] * 2 > tot, best, s.uid['other soft'])
            U[a] = win[lab[a]]
        if merged and s.rules['merge']:
            mp = np.arange(len(s.units))
            for u, v in s.rules['merge'].items(): mp[s.uid[u]] = s.uid[v]
            U = np.where(U == UNK, UNK, mp[np.maximum(U, 0)])
        if merged: U = s.small_pieces(U)
        return U
    def small_pieces(s, U):
        """pieces of any unit below one 16 mm token (cannot be generated at that size) join the unit holding most of
        their border (> half; outside never takes them); others stay"""
        out = s.uid['outside']; body = (U >= 0) & (U != out)
        lab, npc = cc3d.connected_components(np.where(body, U + 1, 0), connectivity=26, return_N=True); lab = lab.astype(np.int64)
        size = np.bincount(lab.ravel(), minlength=npc + 1); small = size < TOKEN_ML / VOX_ML; small[0] = False
        a = small[lab]
        if not a.any(): return U
        ring = ndi.binary_dilation(a, np.ones((3, 3, 3), bool)) & ~a
        pl = ndi.maximum_filter(np.where(a, lab, 0), 3)[ring]; ul = U[ring]; ok = (pl > 0) & (ul >= 0) & (ul != out)
        NU = len(s.units); h = np.bincount(pl[ok] * NU + ul[ok], minlength=(npc + 1) * NU).reshape(npc + 1, NU)
        best = h.argmax(1); tot = h.sum(1); take = h[np.arange(npc + 1), best] * 2 > tot
        U = U.copy(); m = a & take[lab]; U[m] = best[lab[m]]
        return U

def fit(cdir, scans, out):
    C = Cutter(cdir); C.rules['left_sign'] = C.left_sign(scans); NU = len(C.units)
    vols = np.zeros((len(scans), NU)); nb = np.zeros((NU, NU))
    for i, c in enumerate(scans):
        z = C.scan(c); U = C.units_of(z, merged=False); k = U >= 0
        vols[i] = np.bincount(U[k], minlength=NU) * VOX_ML
        for u in np.flatnonzero(vols[i] > 0):                                              # shared border between units (for merges)
            m = U == u; ring = ndi.binary_dilation(m) & ~m; v = U[ring]; v = v[v >= 0]; nb[u] += np.bincount(v, minlength=NU)
        print('fit %d/%d %s' % (i + 1, len(scans), c), flush=True)
    med = np.array([np.median(vols[vols[:, u] > 0, u]) if (vols[:, u] > 0).any() else 0.0 for u in range(NU)])   # over scans that hold the unit
    small = [u for u in range(NU) if (vols[:, u] > 0).any() and med[u] < TOKEN_ML and C.units[u] not in ('outside', 'other soft')]
    merge = {}
    for u in small:
        cand = nb[u].copy(); cand[small] = 0; cand[u] = 0; cand[C.uid['outside']] = 0
        merge[C.units[u]] = C.units[int(cand.argmax())] if cand.sum() else 'other soft'
    C.rules.update(merge=merge, units=C.units, median_ml={C.units[u]: round(float(med[u]), 1) for u in range(NU)}, fit_scans=scans,
                   final_units=sorted(set(merge.get(u, u) for u in C.units)))
    json.dump(C.rules, open(out, 'w'), indent=1); print('units', len(C.rules['final_units']), 'merged', merge)

def check(cdir, rules, scans):
    C = Cutter(cdir, rules); T = C.T; NONE = C.I['none']; rows = {}
    for c in scans:
        z = C.scan(c); nodes = z['nodes'].astype(np.int64); U = C.units_of(z)
        known = nodes != NONE
        pl = 0; sl = 0; vl = 0
        for t in np.unique(nodes[known]):                                                # truth leaves / targets
            m = nodes == t; v = int(m.sum())
            if t == T.tn.index('outside') or v < 50: continue
            lab, k = cc3d.connected_components(m, connectivity=26, return_N=True); big = np.bincount(lab.ravel())[1:].max(); pl += k; sl += v - big; vl += v
        pu = 0; su = 0; vu = 0; per = {}
        for u in np.unique(U[U >= 0]):
            if C.units[u] == 'outside': continue
            m = U == u; v = int(m.sum())
            if v < 50: continue
            lab, k = cc3d.connected_components(m, connectivity=26, return_N=True); big = np.bincount(lab.ravel())[1:].max(); pu += k; su += v - big; vu += v
            per[C.units[u]] = (k, round((v - big) * VOX_ML, 1), round(v * VOX_ML, 1))
        rows[c] = dict(leaf_pieces=pl, leaf_stray=sl / max(vl, 1), unit_pieces=pu, unit_stray=su / max(vu, 1), per_unit=per)
        print('%s  leaves: %5d pieces, stray %.3f | units: %4d pieces, stray %.3f' % (c, pl, sl / max(vl, 1), pu, su / max(vu, 1)), flush=True)
    return rows

def units_index(I, rules):
    """index.json of the units cache, in body_cache's format: a root 'body' with one leaf per unit"""
    fu = rules['final_units']; names = ['body'] + fu; n = len(fu)
    return dict(note='body units (body_units.py, C1 of plan-body-compartments): one leaf per unit under a root; same tokens, shell and frames as ' + I.get('note', '')[:60],
                mm=I['mm'], F=I['F'], none=I['none'], outside=names.index('outside'), leaves=list(range(1, n + 1)), target_names=names,
                target_leaves=[list(range(n))] + [[k] for k in range(n)], leaf_names=fu, parent=[-1] + [0] * n, segments=I['segments'],
                scans=I['scans'], failed=I.get('failed', []), rules=rules)

def apply_one(C, c, out):
    z = C.scan(c); U = C.units_of(z); fu = C.rules['final_units']
    to_node = np.array([fu.index(C.rules['merge'].get(u, u)) + 1 for u in C.units] + [C.I['none']], np.int64)
    nodes = to_node[np.where(U < 0, len(C.units), U)].astype(np.uint16)
    d = {k: z[k] for k in z.files}; d['nodes'] = nodes
    np.savez_compressed(os.path.join(out, c + '.npz'), **d); return c

if __name__ == '__main__':
    mode, cdir, jf = sys.argv[1:4]
    rest = sys.argv[4:]
    if mode == 'fit':
        scans = rest or sorted(f[:-4] for f in os.listdir(cdir) if f.endswith('.npz')); fit(cdir, scans, jf)
    elif mode == 'check':
        rules = json.load(open(jf)); scans = rest or rules['fit_scans']; R = check(cdir, rules, scans)
        json.dump(R, open(jf.replace('.json', '_check.json'), 'w'), indent=1)
    elif mode == 'apply':
        rules = json.load(open(jf)); out = rest[0]; os.makedirs(out, exist_ok=True); C = Cutter(cdir, rules)
        scans = rest[1:] or sorted(C.I['scans']); json.dump(units_index(C.I, rules), open(os.path.join(out, 'index.json'), 'w'))
        for c in scans:
            if os.path.exists(os.path.join(cdir, c + '.npz')): apply_one(C, c, out)
