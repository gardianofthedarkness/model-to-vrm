"""D1 of plan v8 14.20: MuscleMap muscles merged into labels_v2t -> labels_v3 (rule of 14.18 M2).

Each MuscleMap muscle gets a parent from the data, not from a list: the labels_v2t label holding most of its voxels
over all scans (E3-flagged instances left out). Then, per scan:
  - a muscle whose parent is a named label (a TotalSegmentator group such as quadriceps_femoris): the group is the
    boundary and MuscleMap splits it, so the muscle takes only voxels of its parent; what no muscle takes keeps the
    group's name ("muscle of this group, which one not given")
  - a muscle whose parent is unnamed skeletal muscle (6) or other lean tissue (3) (calf, shin: no group exists): it
    takes those two classes (lean as teacher_merge.py: tissue_types misses deep muscle, E3 measured it)
  - a muscle whose name already exists in labels_v2t (gluteus maximus, sartorius, ...): the existing label stays
    the authority; MuscleMap only fills unnamed muscle (6), and, in scans whose labels lack that name, its parent
    group measured on those scans (erector spinae inside autochthon: the trunk teacher ran on 300 scans only)
  - never fat, bone, organ or another named muscle; E3-flagged muscles of a scan take nothing there
  - outside MuscleMap's slice range (mm_z) nothing changes; notes record the range so training treats MuscleMap's
    names as unknown there (partial labels, 14.15)
Label values: labels_v2t ids are kept (255 stays unknown); new names get 256 and up, so labels_v3 is uint16.
parents(...) runs once over all scans, merge(...) per scan."""
import numpy as np

UNK, LEAN, MUSCLE = 255, 3, 6
MM_BONES = ('femur', 'tibia', 'fibula', 'patella', 'ilium', 'sacrum')

def mm_name(c):
    n = c['anatomy'].replace(' / ', '_').replace(' ', '_')
    return n + ('_' + c['side'] if c['side'] in ('left', 'right') else '')

def ids_v3(ids, classes):
    """labels_v2t ids plus MuscleMap's new names from 256 on (sorted, so the numbering does not depend on order)"""
    v = dict(ids); k = 256
    for n in sorted({mm_name(c) for c in classes if c['anatomy'] not in MM_BONES}):
        if n not in v: v[n] = k; k += 1
    return v

def overlap(L, M, values, size, own=None):
    """counts[MuscleMap class index, labels_v2t value] for one scan; with own (class index -> its existing labels_v2t
    value) a second array keeps only the rows of muscles whose own name this scan's labels do not hold"""
    lut = np.full(int(max(M.max(), max(values))) + 1, -1, np.int64)
    for i, v in enumerate(values): lut[v] = i
    k = lut[M]; m = k >= 0
    S = np.bincount(k[m] * size + L[m].astype(np.int64), minlength=len(values) * size).reshape(len(values), size)
    if own is None: return S
    present = np.bincount(L.ravel(), minlength=size) > 0; A = S.copy()
    for i, v in own.items():
        if present[v]: A[i] = 0
    return S, A

def parents(counts, absent, classes, values, ids):
    """counts (and absent: rows of scans lacking the muscle's own existing name) summed over scans -> {name: dict(parent
    value or None, share, how)}. An existing name's parent is measured, and later applied, only where its own name is
    missing from the scan (erector spinae inside autochthon where the trunk teacher did not run)"""
    v3 = ids_v3(ids, classes); out = {}; inv = {v: k for k, v in ids.items()}
    for i, val in enumerate(values):
        c = next(x for x in classes if x['value'] == val); n = mm_name(c); own = ids.get(n)
        h = (counts[i] if own is None else absent[i]).astype(float).copy()
        h[[0, UNK]] = 0
        if h.sum() == 0: out[n] = dict(parent=None, share=0.0, how='no voxels', value=v3[n], existing=own is not None, own=own); continue
        p = int(h.argmax()); s = float(h[p] / h.sum())
        if p in (MUSCLE, LEAN): out[n] = dict(parent=None, share=round(s, 3), how='no group (unnamed %s)' % ('muscle' if p == MUSCLE else 'lean'))
        elif p < 10: out[n] = dict(parent=None, share=round(s, 3), how='majority in tissue class %d: muscle only fills unnamed muscle' % p)
        else: out[n] = dict(parent=p, parent_name=inv.get(p), share=round(s, 3), how='group')
        out[n]['value'] = v3[n]; out[n]['existing'] = own is not None; out[n]['own'] = own
    return out

def merge(L, M, classes, P, flagged=(), z=None):
    """L labels_v2t (uint8), M MuscleMap classes (same grid), P from parents(); flagged: names E3 flagged in this scan.
    Returns labels_v3 (uint16) and notes {name: [mL taken, share of MuscleMap's mask taken]}"""
    out = L.astype(np.uint16); notes = {}
    zs = slice(None) if z is None else slice(int(z[0]), int(z[1]))
    for c in classes:
        if c['anatomy'] in MM_BONES: continue
        n = mm_name(c); p = P.get(n)
        if p is None or n in flagged: continue
        m = np.zeros(L.shape, bool); m[:, :, zs] = M[:, :, zs] == c['value']
        if not m.any(): continue
        if p['existing']:
            ok = L == MUSCLE
            if p['parent'] is not None and not (L == p['own']).any(): ok = ok | (L == p['parent'])
        elif p['parent'] is None: ok = (L == MUSCLE) | (L == LEAN)
        else: ok = L == p['parent']
        take = m & ok; out[take] = p['value']
        notes[n] = [round(float(take.sum()) * 3.375e-3, 1), round(float(take.sum()) / m.sum(), 3)]
    return out, notes
