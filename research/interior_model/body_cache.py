"""D4 of plan v8 14.20/14.21: one body scan -> the training form of the body model, on one 2 mm grid.

Per scan (labels_v3, 1.5 mm, cropped as labels_v2):
  node map   every voxel's label becomes a node of the label tree (label_tree.py with group nodes): a named structure is
             its leaf, a group label (quadriceps, autochthon, ...) is the group's node (scored as the set of its
             members), outside is an extra leaf, unknown (255) carries no target. Partial labels (14.15): where a naming
             source did not run, a voxel of the tissue class it would have split may be that class or any of its names:
             its target is that exact set of leaves (an extra set after the tree's nodes; the lowest common tree node
             was near the root for lean tissue). Sources: MuscleMap (outside its slice range mm_z, or not run on the
             scan) and the trunk teacher (abdominal_muscles, run on 300 trunk scans; labels_v2t notes). The breast
             teacher ran on every scan holding a chest, so breasts are never hidden. What each source may take is the
             rule it was merged by (musclemap_merge.py, teacher_merge.py), not a new list.
  2 mm grid  node ids resampled by nearest neighbour (1.5 -> 2 mm), padded to whole 16 mm tokens (8^3 voxels, the head's
             patch shape).
  tokens     cells holding body. Shell features as field_prep.tokens_feats: signed distance to the skin pooled 4^3 in
             the cell, and the share of the cell that is known (64 + 1). shell = a body token with an outside neighbour.
             Body = not outside and not unknown outside the scanner's view (an unknown block touching the scan box);
             unknown inside the body (metal streaks) is body.
  skeleton   B0 segment frames (body_frames.py, b0_v2n): per token its nearest bone segment (by distance to that
             segment's bones) and its coordinates in that segment's frame (cm); per scan one skeleton token per segment
             (origin and axes).
Writes <out>/<case>.npz: nodes (uint16, 2 mm, NONE = no target), idx (int16 token cell), feat (float16), shell (bool),
seg (int8, -1 none), segpos (float16, cm), skel (float32: segment id, origin cm, 3 axes), shape_15 (original grid)."""
import json, numpy as np
from scipy import ndimage as ndi

NONE = 65535; F = 8; MM = 2.0; SRC_MM = 1.5
SEGS = ['head', 'neck', 'thorax', 'lumbar', 'pelvis', 'girdle_left', 'girdle_right', 'humerus_left', 'humerus_right', 'femur_left', 'femur_right']

class Tree:
    """label_tree.json (with group nodes) in training form, plus an outside leaf under the root"""
    def __init__(s, J):
        s.nodes = list(J['nodes']); s.parent = [n['parent'] for n in s.nodes]
        s.outside = len(s.nodes); s.nodes.append(dict(id=s.outside, name='outside', parent=0, label='outside', value=0, is_leaf=True)); s.parent.append(0)
        s.vpath = {int(v): p for v, p in J['value_paths'].items()}; s.vpath[0] = [0, s.outside]
        kids = {}
        for n in s.nodes:
            if n['parent'] is not None: kids.setdefault(n['parent'], []).append(n['id'])
        s.leaves = [n['id'] for n in s.nodes if n['id'] not in kids]                       # prediction classes
        s.leaf_ix = {l: i for i, l in enumerate(s.leaves)}
        s.under = np.zeros((len(s.nodes), len(s.leaves)), bool)                         # target id -> leaves it allows
        for l in s.leaves:
            k = l
            while k is not None: s.under[k, s.leaf_ix[l]] = True; k = s.parent[k]
        s.sets = []                                                                     # extra targets: explicit leaf sets
    def add_set(s, values):
        row = np.zeros(len(s.leaves), bool)
        for v in values:
            if v in s.vpath: row |= s.under[s.vpath[v][-1]]
        s.under = np.vstack([s.under, row[None]]); s.sets.append(sorted(int(v) for v in values)); return len(s.under) - 1

def partial_sets(tree, rules):
    """one extra target per (tissue class, hidden sources) in a fixed order: {(class, sources): target id}"""
    out = {}
    for cls in sorted(set(rules['mm']) | set(rules['abd'])):
        for src in (('mm',), ('abd',), ('abd', 'mm')):
            names = sum((rules[q].get(cls, []) for q in src), [])
            if names: out[(cls, src)] = tree.add_set([cls] + names)
    return out

def fill_rules(parents, ids):
    """{source: {tissue class value: [label values it may hide there]}} from the merge rules"""
    from musclemap_merge import LEAN, MUSCLE
    from teacher_merge import ABD
    mm = {MUSCLE: [], LEAN: []}
    for n, p in parents.items():
        if p['existing'] or p.get('parent') is not None: continue                       # group members: the group node already is the set
        mm[MUSCLE].append(p['value'])
        if not p['how'].startswith('majority') and 'no voxels' not in p['how']: mm[LEAN].append(p['value'])
    abd = {MUSCLE: [], LEAN: []}
    for n in ABD:
        for sd in ('_left', '_right'):
            if n + sd not in ids: continue
            abd[MUSCLE].append(ids[n + sd])
            if n not in ('trapezius', 'serratus_anterior'): abd[LEAN].append(ids[n + sd])
    return dict(mm=mm, abd=abd)

def node_map(L, tree, rules, sets, hidden_mm_z, teachers):
    """labels_v3 (uint16) -> target ids (uint16, NONE where unknown). hidden_mm_z: slice mask along z where MuscleMap's
    names are not given (all True when it did not run); sets from partial_sets"""
    lut = np.full(int(L.max()) + 1, NONE, np.uint16)
    for v in range(len(lut)):
        if v in tree.vpath: lut[v] = tree.vpath[v][-1]
    out = lut[L]
    abd = 'abdominal_muscles' not in teachers
    for cls in set(rules['mm']) | set(rules['abd']):
        base = ['abd'] if abd and rules['abd'].get(cls) else []
        for with_mm in (False, True):
            src = tuple(base + (['mm'] if with_mm and rules['mm'].get(cls) else []))
            if not src: continue
            n = sets[(cls, src)]
            m = L == cls
            if 'mm' in src: m &= hidden_mm_z[None, None, :]
            elif rules['mm'].get(cls): m &= ~hidden_mm_z[None, None, :]
            out[m] = n
    return out

def resample(N15):
    """nearest neighbour 1.5 -> 2 mm (voxel centres: 2 mm voxel k sits at 1.5 mm index 4k/3)"""
    sh = [int(np.floor((n - 1) * SRC_MM / MM)) + 1 for n in N15.shape]
    ix = [np.clip(np.rint(np.arange(n) * MM / SRC_MM).astype(int), 0, m - 1) for n, m in zip(sh, N15.shape)]
    return N15[np.ix_(*ix)]

def body_masks(N2, tree):
    """body = not outside and not unknown outside the scan's view (an unknown block touching the box); known = has a target"""
    unk = N2 == NONE; lab, n = ndi.label(unk)
    edge = set(np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))) - {0}
    fov = np.isin(lab, list(edge)); body = (N2 != tree.outside) & ~fov
    return body, ~unk

def tokens(N2, tree):
    G = [int(np.ceil(n / F)) for n in N2.shape]
    P = np.full([g * F for g in G], tree.outside, np.uint16); P[tuple(slice(0, n) for n in N2.shape)] = N2
    body, known = body_masks(P, tree)
    D = (ndi.distance_transform_edt(body, sampling=MM) - ndi.distance_transform_edt(~body, sampling=MM)) / 10.0
    blk = lambda A: A.reshape(G[0], F, G[1], F, G[2], F).transpose(0, 2, 4, 1, 3, 5)
    occ = blk(body).reshape(*G, -1).any(-1); tok = np.argwhere(occ); p = F // 4
    Dp = blk(D).reshape(*G, 4, p, 4, p, 4, p).mean((4, 6, 8))
    feat = np.concatenate([Dp[tuple(tok.T)].reshape(len(tok), -1), blk(known.astype(np.float32)).reshape(*G, -1).mean(-1)[tuple(tok.T)][:, None]], 1)
    shell = ~ndi.minimum_filter(occ, size=3, mode='constant', cval=0)[tuple(tok.T)]
    return P, G, tok, feat.astype(np.float16), shell

def skeleton(L15, ids, frames, tok, shape2):
    """nearest segment per token (by distance to the segment's bones on the 1.5 mm grid) and coordinates in its frame"""
    segs = frames.get('segments', {}); S = np.full(L15.shape, -1, np.int8)
    def put(names, seg):
        if seg in segs: S[np.isin(L15, [ids[n] for n in names if n in ids])] = SEGS.index(seg)
    v = lambda p, k: ['vertebrae_%s%d' % (p, i) for i in range(1, k + 1)]
    put(['skull'], 'head'); put(v('C', 7), 'neck'); put(v('T', 12), 'thorax'); put(v('L', 5), 'lumbar'); put(['hip_left', 'hip_right', 'sacrum'], 'pelvis')
    for sd in ('left', 'right'):
        put(['clavicula_' + sd, 'scapula_' + sd], 'girdle_' + sd); put(['humerus_' + sd], 'humerus_' + sd); put(['femur_' + sd], 'femur_' + sd)
    cen = (tok * F + (F - 1) / 2.0) * MM                                                 # token centre, mm (1.5 mm grid: index * 1.5)
    if not (S >= 0).any(): return np.full(len(tok), -1, np.int8), np.zeros((len(tok), 3), np.float16), np.zeros((0, 13), np.float32)
    _, ind = ndi.distance_transform_edt(S < 0, return_indices=True)
    ci = np.clip(np.rint(cen / SRC_MM).astype(int), 0, np.array(L15.shape) - 1)
    near = tuple(ind[a][tuple(ci.T)] for a in range(3)); seg = S[near]
    segpos = np.zeros((len(tok), 3), np.float32); skel = []
    for k, name in enumerate(SEGS):
        if name not in segs: continue
        o = np.array(segs[name]['origin']); A = np.array(segs[name]['axes'])
        m = seg == k; segpos[m] = (cen[m] - o) @ A.T / 10.0
        skel.append(np.r_[k, o / 10.0, A.ravel()])
    return seg, segpos.astype(np.float16), np.array(skel, np.float32)

def one_scan(L15, ids, tree, rules, sets, mm_z, teachers, frames):
    """mm_z: [z0, z1) where MuscleMap's names are given (None: MuscleMap did not run)"""
    hz = np.ones(L15.shape[2], bool)
    if mm_z is not None: hz[int(mm_z[0]):int(mm_z[1])] = False
    N15 = node_map(L15, tree, rules, sets, hz, teachers); N2 = resample(N15)
    P, G, tok, feat, shell = tokens(N2, tree)
    seg, segpos, skel = skeleton(L15, ids, frames, tok, P.shape)
    return dict(nodes=P, idx=tok.astype(np.int16), feat=feat, shell=shell, seg=seg, segpos=segpos, skel=skel, shape_15=np.array(L15.shape))
