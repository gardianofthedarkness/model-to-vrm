"""D1 of plan v8 14.20: MuscleMap muscles merged into labels_v2t -> labels_v3 (rule of 14.18 M2).

Each MuscleMap muscle gets a parent from the data, not from a list: the labels_v2t label holding most of its voxels
over all scans (E3-flagged instances left out). Then, per scan:
  - a muscle whose parent is a named label (a TotalSegmentator group such as quadriceps_femoris): the group is the
    boundary and MuscleMap splits it, so the muscle takes only voxels of its parent; what no muscle takes keeps the
    group's name ("muscle of this group, which one not given")
  - a muscle whose parent is unnamed skeletal muscle (6) or other lean tissue (3) (calf, shin: no group exists): it
    takes those two classes (lean as teacher_merge.py: tissue_types misses deep muscle, E3 measured it)
  - a muscle whose name already exists in labels_v2t (gluteus maximus, sartorius, ...): the existing label stays
    the authority; MuscleMap only fills unnamed muscle (6) (v2, 2026-12-02: no longer its parent group where the name
    is missing; that route took gluteus voxels for trapezius)
  - parents are measured on both sides pooled, as one kind of structure
  - never fat, bone, organ or another named muscle; E3-flagged muscles of a scan take nothing there
  - outside MuscleMap's slice range (mm_z) nothing changes; notes record the range so training treats MuscleMap's
    names as unknown there (partial labels, 14.15)
Label values: labels_v2t ids are kept (255 stays unknown); new names get 256 and up, so labels_v3 is uint16.
parents(...) runs once over all scans (overlap counts), merge(...) per scan."""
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

def side_base(name):
    for t in ('_left', '_right'):
        if name.endswith(t): return name[:-len(t)], t[1:]
    return name, None

def parents(counts, classes, values, ids):
    """counts summed over scans -> {name: dict(parent value or None, share, how)}. Left and right are one kind of
    structure (as in label_tree.py): the parent is decided on both sides' counts pooled by label name without side, then
    given each side's own label (a lone side measured a gluteus parent for the right trapezius, 2026-12-02). A name
    that already exists in labels_v2t keeps its own label as the authority and only fills unnamed muscle: its parent
    measured on scans lacking the name came mostly from MuscleMap guesses outside the scan's body region (trapezius in
    gluteus, subscapularis in hip), so that route is dropped; where its name is missing, the group label stands as a
    set over its members in the label tree"""
    v3 = ids_v3(ids, classes); out = {}; inv = {v: k for k, v in ids.items()}
    key = {v: (side_base(inv[v])[0] if v in inv and v >= 10 else v) for v in range(counts.shape[1])}
    names = {}
    for i, val in enumerate(values):
        c = next(x for x in classes if x['value'] == val); names[i] = mm_name(c)
    by_base = {}
    for i, n in names.items(): by_base.setdefault(side_base(n)[0], []).append(i)
    for b, rows in by_base.items():
        h = {}
        for i in rows:
            for v, x in enumerate(counts[i]):
                if x and v not in (0, UNK): h[key[v]] = h.get(key[v], 0) + float(x)
        for i in rows:
            n = names[i]; own = ids.get(n); side = side_base(n)[1]
            base_d = dict(value=v3[n], existing=own is not None, own=own)
            if own is not None:
                out[n] = dict(parent=None, share=0.0, how='existing name: fills unnamed muscle only', **base_d); continue
            if not h: out[n] = dict(parent=None, share=0.0, how='no voxels', **base_d); continue
            k = max(h, key=lambda q: (h[q], str(q))); s = round(h[k] / sum(h.values()), 3)
            if k in (MUSCLE, LEAN): out[n] = dict(parent=None, share=s, how='no group (unnamed %s)' % ('muscle' if k == MUSCLE else 'lean'), **base_d)
            elif isinstance(k, int): out[n] = dict(parent=None, share=s, how='majority in tissue class %d: muscle only fills unnamed muscle' % k, **base_d)
            else:
                pv = ids.get('%s_%s' % (k, side)) if side else None
                if pv is None: pv = ids.get(k)
                out[n] = dict(parent=pv, parent_name=inv.get(pv), share=s, how='group', **base_d)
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
        if p['existing']: ok = L == MUSCLE
        elif p['parent'] is None: ok = (L == MUSCLE) | (L == LEAN)
        else: ok = L == p['parent']
        take = m & ok; out[take] = p['value']
        notes[n] = [round(float(take.sum()) * 3.375e-3, 1), round(float(take.sum()) / m.sum(), 3)]
    return out, notes
