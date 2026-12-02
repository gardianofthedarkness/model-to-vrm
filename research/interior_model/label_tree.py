"""H0 of the body plan (plan v8 14.17): the label tree, derived from an ontology, not written by hand.

1. Each label -> an UBERON term. Named structures: TotalSegmentator's SNOMED-CT mapping (code -> UBERON terms that carry
   that SNOMED cross-reference); if no UBERON term has the code, the SNOMED code meaning is matched against UBERON names
   and exact synonyms. Sides (_left/_right) are kept as leaves under one shared term. The basic tissue classes (our own
   brightness classes) are looked up by the UBERON name in TISSUE below: these are the only names written here, because
   they are our classes, not anatomy.
2. Ancestors through is_a and part_of. Every ancestor defines the set of our labels below it. The tree keeps the most
   specific term for each distinct set, and builds a laminar family (each pair of sets nested or disjoint) greedily:
   is_a sets first (what the tissue is), largest first; then part_of sets (where it is) that still fit. A set that
   crosses one already kept is dropped and recorded. No per-label decisions.
Writes label_tree.json: nodes (term, name, children, leaves), the label -> leaf map, unmatched labels, dropped sets.
args: <label_ids_v2.json> <ts_snomed.csv> <uberon.obo (the full release: uberon-basic drops the intersection_of lines that mark region-defined classes)> <label_stats.json> <label_hu.json> <out json>"""
import sys, json, csv, re, collections

TISSUE = {'subcutaneous fat': 'subcutaneous adipose tissue', 'other fat': 'adipose tissue', 'other lean': 'connective tissue',
          'gas': None, 'dense unlabelled': 'bone tissue', 'skeletal muscle (unnamed)': 'skeletal muscle organ, vertebrate',
          'outside': None, 'unknown (outside the scan or its field of view)': None}

def parse_obo(path):
    T = {}; cur = None
    for line in open(path, encoding='utf-8'):
        line = line.rstrip('\n')
        if line == '[Term]': cur = dict(isa=[], partof=[], xref=[], syn=[], syn2=[]); continue
        if line.startswith('[') : cur = None; continue
        if cur is None or ':' not in line: continue
        k, v = line.split(': ', 1) if ': ' in line else (line, '')
        if k == 'id': cur['id'] = v; T[v] = cur
        elif k == 'name': cur['name'] = v
        elif k == 'is_obsolete' and v == 'true': cur['obsolete'] = True
        elif k == 'is_a': cur['isa'].append(v.split(' ')[0])
        elif k == 'relationship' and v.startswith('part_of '): cur['partof'].append(v.split(' ')[1])
        elif k == 'intersection_of' and v.startswith('part_of '): cur['region_defined'] = True
        elif k == 'xref': cur['xref'].append(v.split(' ')[0])
        elif k == 'synonym': (cur['syn'] if ' EXACT' in v else cur['syn2']).append(v.split('"')[1])
    return {k: t for k, t in T.items() if k.startswith('UBERON:') and not t.get('obsolete')}

norm = lambda s: re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()

def base(name):
    for s in ('_left', '_right'):
        if name.endswith(s): return name[:-len(s)], s[1:]
    return name, None

SING = {'bones': 'bone', 'phalanges': 'phalanx', 'vertebrae': 'vertebra', 'ribs': 'rib', 'veins': 'vein', 'muscles': 'muscle'}

def variants(text):
    """text -> list of alternatives (each a list of phrases that must all match): as is, singular, without a trailing
    'structure', split at 'and', then with leading words dropped one by one (most specific first)"""
    t = norm(text); t = re.sub(r' structure$', '', t)
    sing = ' '.join(SING.get(w, w) for w in t.split())
    out = []
    for u in dict.fromkeys([t, sing]):
        parts = [x.strip() for x in u.split(' and ')]
        out.append(parts)
        if len(parts) == 1:
            w = u.split()
            out += [[' '.join(w[i:])] for i in range(1, len(w) - 1)]
    return out

def map_labels(ids, classes, snomed_rows, T):
    by_sct = collections.defaultdict(list); by_name = [collections.defaultdict(list), collections.defaultdict(list)]
    for k, t in T.items():
        for x in t['xref']:
            if x.startswith(('SCTID:', 'SNOMEDCT_US:', 'SNOMEDCT:')): by_sct[x.split(':', 1)[1]].append(k)
        for n in [t.get('name', '')] + t['syn']: by_name[0][norm(n)].append(k)
        for n in t['syn2']: by_name[1][norm(n)].append(k)
    def lookup(text):
        for alt in variants(text):
            for tier in by_name:
                hit = [tier.get(p, []) for p in alt]
                if all(hit): return sorted(set(sum(hit, [])))
        return []
    rows = {r['Structure']: r for r in snomed_rows}
    out, how, unmatched = {}, {}, []
    for name in ids:
        b, side = base(name)
        r = rows.get(name) or rows.get(b)
        terms = []
        if r:
            code = r['SegmentedPropertyTypeCodeSequence.CodeValue']; meaning = r['SegmentedPropertyTypeCodeSequence.CodeMeaning']
            terms = by_sct.get(code, []); how[name] = 'snomed %s' % code
            if not terms: terms = lookup(meaning); how[name] = 'snomed meaning "%s"' % meaning
        if not terms: terms = lookup(b.replace('_', ' ')); how[name] = 'label name'
        if terms: out[name] = sorted(set(terms))
        else: unmatched.append(name)
    for v, cname in classes.items():
        u = TISSUE.get(cname)
        if u and by_name[0].get(norm(u)): out['class:%s' % cname] = sorted(set(by_name[0][norm(u)])); how['class:%s' % cname] = 'tissue class'
    return out, how, unmatched

def ancestors(T, start, rels):
    """ancestors through rels. For tissue type (is_a only), classes UBERON defines as "X that is part of region R"
    (intersection_of ... part_of) are region groupings, not types: walked through but not kept."""
    seen = set(); out = set(); st = list(start)
    while st:
        k = st.pop()
        if k in seen or k not in T: continue
        seen.add(k); st += sum((T[k][r] for r in rels), [])
        if not (rels == ('isa',) and T[k].get('region_defined') and k not in start): out.add(k)
    return out

def wu_palmer(T, a_terms, b_terms, depth, anc):
    """1 - 2 depth(LCA) / (depth a + depth b), best over the terms each label maps to (is_a and part_of)"""
    best = 1.0
    for a in a_terms:
        for b in b_terms:
            common = anc[a] & anc[b]
            if not common: continue
            d = max(depth[c] for c in common); da, db = depth[a], depth[b]
            best = min(best, 1 - 2 * d / max(da + db, 1))
    return best

def term_depth(T, rels=('isa', 'partof')):
    """depth = longest path to a root. is_a + part_of has cycles; each strongly connected set of terms is one node (its
    terms share a depth), so the depth is defined by the ontology alone, not by the order terms are asked for (a lazy
    cache that broke cycles with a provisional 0 made the tree depend on Python's string hash seed: seeds 0-3 gave 4
    different trees, one with 19 labels at the root; found 2026-11-30)"""
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    keys = sorted(T); ix = {k: i for i, k in enumerate(keys)}
    E = [(ix[k], ix[p]) for k in keys for r in rels for p in T[k][r] if p in ix]          # child -> parent
    G = csr_matrix((np.ones(len(E)), ([a for a, _ in E], [b for _, b in E])), shape=(len(keys), len(keys)))
    nc, comp = connected_components(G, directed=True, connection='strong')
    par = collections.defaultdict(set)
    for a, b in E:
        if comp[a] != comp[b]: par[comp[a]].add(comp[b])
    memo = {}
    def dc(c):
        st = [c]
        while st:
            x = st[-1]
            if x in memo: st.pop(); continue
            todo = [q for q in par[x] if q not in memo]
            if todo: st += todo; continue
            memo[x] = 1 + max((memo[q] for q in par[x]), default=-1); st.pop()
        return memo[c]
    return lambda k: dc(comp[ix[k]])

def lca_name(T, terms_list, anc, depth):
    common = set.intersection(*[set().union(*[anc[t] for t in ts]) for ts in terms_list]) if terms_list else set()
    if not common: return None, None
    c = max(common, key=lambda k: (depth[k], k)); return c, T[c]['name']

def build(labels, terms, hist, edges, spread, contact, T, untype=()):
    """ontology tree over the labels; brightness repairs mislinked or missing terms. Returns (tree, repairs, noise)."""
    import numpy as np
    from scipy.cluster.hierarchy import linkage, to_tree
    from scipy.spatial.distance import squareform
    bw = float(edges[1] - edges[0]); n = len(labels)
    P = np.array([np.asarray(hist[l], float) / max(1, np.sum(hist[l])) for l in labels]); Cm = np.cumsum(P, 1)
    W = np.abs(Cm[:, None, :] - Cm[None, :, :]).sum(-1) * bw                     # brightness distance (earth mover's, HU)
    sp = np.array([spread.get(l) if spread.get(l) is not None else np.nan for l in labels])
    noise = float(np.nanmedian(sp)); sp = np.where(np.isnan(sp), noise, sp)       # unmeasured spread: the typical one
    same = W <= sp[:, None] + sp[None, :]                                        # same material by data
    touch = np.array([[contact[a].get(b, 0) > 0 for b in labels] for a in labels]); np.fill_diagonal(touch, False)
    rels_all = ('isa', 'partof'); d_all = term_depth(T, rels_all); d_isa = term_depth(T, ('isa',))
    allterms = set(t for ts in terms.values() for t in ts)
    anc_all = {t: ancestors(T, [t], rels_all) for t in allterms}; anc_isa = {t: ancestors(T, [t], ('isa',)) for t in allterms}
    def isa_lca_depth(ta, tb):
        best = -1
        for a in ta:
            for b in tb:
                for t in (a, b):
                    if t not in anc_isa: anc_isa[t] = ancestors(T, [t], ('isa',))
                c = anc_isa[a] & anc_isa[b]
                if c: best = max(best, max(d_isa(k) for k in c))
        return best
    # repair: a label whose tissue type (is_a) disagrees with all the structures it touches and resembles in brightness,
    # while those agree among themselves, takes their shared type; labels with no term do the same
    tm = {i: list(terms.get(labels[i], [])) for i in range(n)}; repairs = {}
    area = np.array([[contact[a].get(b, 0) for b in labels] for a in labels], float); np.fill_diagonal(area, 0)
    REGION = 'UBERON:0000475'   # "organism subdivision": a body region of many tissues, never one labelled structure
    for i in range(n):
        for t in tm[i]:
            if t not in anc_isa: anc_isa[t] = ancestors(T, [t], ('isa',))
        if tm[i] and any(REGION in anc_isa[t] for t in tm[i]):
            repairs[labels[i]] = dict(was=[T[t]['name'] for t in tm[i]], reason='term is a body region'); tm[i] = []
    # a label that shares no tissue type with any other label below the common root is untyped: placed like a label with no term
    for t in set(t for ts in tm.values() for t in ts):
        if t not in anc_isa: anc_isa[t] = ancestors(T, [t], ('isa',))
    Aisa = [set().union(*[anc_isa[t] for t in tm[i]]) if tm[i] else set() for i in range(n)]
    common_all = set.intersection(*[a for a in Aisa if a]); root_d = max(d_isa(k) for k in common_all) if common_all else 0
    for i in range(n):
        if labels[i] in untype and tm[i]:
            repairs[labels[i]] = dict(was=[T[t]['name'] for t in tm[i]], reason='left alone at the root of the ontology tree'); tm[i] = []
        if not tm[i]: continue
        best = max((max([d_isa(k) for k in Aisa[i] & Aisa[j]] or [-1]) for j in range(n) if Aisa[j] and base(labels[j])[0] != base(labels[i])[0]), default=-1)
        if best <= root_d:
            repairs[labels[i]] = dict(was=[T[t]['name'] for t in tm[i]], reason='shares no tissue type with any other label'); tm[i] = []
    # placement is decided per structure kind (left and right pooled: one kind of structure, one type)
    bases = sorted({base(l)[0] for l in labels}); bidx = {b: [i for i in range(n) if base(labels[i])[0] == b] for b in bases}
    todo = [b for b in bases if all(not tm[i] for i in bidx[b])]
    for _ in range(len(todo)):
        changed = False
        for bn in todo:
            if tm[bidx[bn][0]]: continue
            area_b = collections.Counter()
            for i in bidx[bn]:
                for j in range(n):
                    if area[i, j] > 0 and same[i, j] and tm[j] and not labels[j].startswith('class:') and base(labels[j])[0] != bn:
                        area_b[base(labels[j])[0]] += area[i, j]
            if not area_b: continue
            A = sum(area_b.values()); share = collections.Counter(); who = collections.defaultdict(set)
            for nb, ar in area_b.items():
                ts = tm[bidx[nb][0]]
                for t in ts:
                    if t not in anc_isa: anc_isa[t] = ancestors(T, [t], ('isa',))
                for k in set().union(*[anc_isa[t] for t in ts]): share[k] += ar / A; who[k].add(nb)
            # the tissue type shared by most of the same-material contact and by at least two different structures
            maj = [k for k, v in share.items() if v > 0.5 and len(who[k]) >= 2]
            if not maj: continue
            c = max(maj, key=lambda k: (d_isa(k), k))
            for i in bidx[bn]:
                r = repairs.setdefault(labels[i], dict(was=[])); r.update(now=T[c]['name'], share=round(share[c], 2), by=[k for k, _ in area_b.most_common(5)])
                tm[i] = [c]
            changed = True
            if c not in anc_all: anc_all[c] = ancestors(T, [c], rels_all)
        if not changed: break
    depth = {k: d_all(k) for k in set().union(*anc_all.values())}
    # tissue type first (is_a), region (part_of) only to order labels of the same type: lexicographic, not a weighting
    for t in set(t for ts in tm.values() for t in ts):
        if t not in anc_isa: anc_isa[t] = ancestors(T, [t], ('isa',))
    depth_isa = {k: d_isa(k) for k in set().union(*anc_isa.values())}
    wp = lambda a, b, anc, dep: 0 if a == b else (wu_palmer(T, tm[a], tm[b], dep, anc) if tm[a] and tm[b] else 1.0)
    Di = np.array([[wp(a, b, anc_isa, depth_isa) for b in range(n)] for a in range(n)])
    Dr = np.array([[wp(a, b, anc_all, depth) for b in range(n)] for a in range(n)])
    step = np.diff(np.unique(Di)).min() if len(np.unique(Di)) > 1 else 1.0
    D = np.clip(Di, 0, None) + np.clip(Dr, 0, None) * step / 2                 # region never outweighs one step of type
    np.fill_diagonal(D, 0)
    root = to_tree(linkage(squareform(D, checks=False), 'complete'))              # chosen by the fewest labels left at the root, order-free depths (2026-11-30): labels_v2t (193 labels) complete 4, average 5, weighted 5, single 12; labels_v2 (173) complete 4, average 4, weighted 6, single 10
    med = lambda idx: round(float(np.average((edges[:-1] + edges[1:]) / 2, weights=P[idx].sum(0))))
    def walk(nd):
        if nd.is_leaf(): return dict(leaf=labels[nd.id], HU=med([nd.id]))
        mem = nd.pre_order(); term, name = lca_name(T, [tm[k] for k in mem if tm[k]], anc_all, depth)
        kids = []
        for c in (walk(nd.left), walk(nd.right)):
            kids += c['children'] if (c.get('term') is not None and c.get('term') == term) else [c]
        return dict(term=term, name=name or 'unnamed group', HU=med(mem), children=kids)
    return walk(root), repairs, noise

def group_nodes(tree, parents, val):
    """a group label (quadriceps_femoris_left, thigh_medial_compartment_left ...) that MuscleMap split becomes the node
    over its member muscles, as measured in musclemap_parents.json (not listed by hand): the group's voxels then mean
    "one of these, which one not given" and are scored as a set. The node keeps the group's label value; a leaf
    "<group>:other" stands for the part of the group no member covers (the group may hold muscles MuscleMap does not
    name). The teacher merge's own record of what each teacher muscle was cut from (teacher_merge.PARENT: erector spinae
    and transversospinalis from autochthon, psoas major from iliopsoas) is used the same way: where the teacher did
    not run, those muscles are inside the group's voxels. Returns (tree, {other leaf: its new value}, {group: members})."""
    from teacher_merge import PARENT
    groups = collections.defaultdict(list)
    for n, p in parents.items():
        if p.get('parent') is not None and not p.get('existing') and n in val and p.get('parent_name') in val: groups[p['parent_name']].append(n)
    for m, g in PARENT.items():
        for s in ('_left', '_right'):
            if m + s in val and g + s in val and m + s not in groups[g + s]: groups[g + s].append(m + s)
    take = {m for ms in groups.values() for m in ms}
    found = {}
    def strip(nd):
        if 'leaf' in nd:
            if nd['leaf'] in take: found[nd['leaf']] = nd; return None
            return nd
        kids = [k for k in (strip(c) for c in nd['children']) if k is not None]
        if not kids: return None
        if len(kids) == 1: return kids[0]
        nd = dict(nd); nd['children'] = kids; return nd
    tree = strip(tree)
    nxt = max(val.values()) + 1; other = {}
    def place(nd):
        if 'leaf' in nd and nd['leaf'] in groups:
            g = nd['leaf']; o = g + ':other'; other[o] = nxt + len(other)
            return dict(name=g, group_label=g, HU=nd.get('HU'), term=None,
                        children=[found[m] for m in sorted(groups[g])] + [dict(leaf=o, HU=nd.get('HU'))])
        if 'children' in nd: nd = dict(nd); nd['children'] = [place(c) for c in nd['children']]
        return nd
    return place(tree), other, {g: sorted(m) for g, m in groups.items()}

def training_form(tree, val):
    """every node gets an id; each label value gets the path of node ids from the root to its node (a leaf, or the
    group node for a group label)"""
    nodes, paths = [], {}
    def number(nd, path):
        k = len(nodes); nodes.append(dict(id=k, name=nd.get('name', nd.get('leaf')), term=nd.get('term'), parent=path[-1] if path else None, HU=nd.get('HU')))
        lab = nd.get('leaf', nd.get('group_label'))
        if lab is not None: paths[lab] = path + [k]; nodes[-1]['label'] = lab; nodes[-1]['value'] = val[lab]; nodes[-1]['is_leaf'] = 'leaf' in nd
        for c in nd.get('children', []): number(c, path + [k])
    number(tree, [])
    return nodes, paths

if __name__ == '__main__':
    """args: <label_ids_v2.json> <ts_snomed.csv> <uberon.obo (the full release: uberon-basic drops the intersection_of lines that mark region-defined classes)> <label_stats.json> <label_hu.json> <out json> [musclemap_parents.json]"""
    import numpy as np
    idf, snf, obo, statf, huf, outf = sys.argv[1:7]
    J = json.load(open(idf)); ids, classes = J['ids'], J['classes']
    T = parse_obo(obo); rows = list(csv.DictReader(open(snf, encoding='utf-8')))
    mapping, how, unmatched = map_labels(ids, classes, rows, T)
    val = dict(ids); val.update({'class:%s' % n: int(v) for v, n in classes.items() if int(v) not in (0, 255)})
    H = json.load(open(huf)); S = json.load(open(statf))
    labels = sorted(l for l, v in val.items() if str(v) in H['hist'])
    hist = {l: H['hist'][str(val[l])] for l in labels}
    spread = {}
    for l in labels:
        m = [d[str(val[l])] for d in H['scan_median'].values() if str(val[l]) in d]
        spread[l] = float(np.std(m)) if len(m) >= 5 else None
    C = S['contact_mm2']; contact = {l: {m: C[val[l]][val[m]] for m in labels} for l in labels}
    terms = {l: mapping.get(l, []) for l in labels}
    tree, repairs, tau = build(labels, terms, hist, np.array(H['edges'], float), spread, contact, T)
    # labels the ontology leaves alone directly under the root (one structure, either side) are placed by their neighbours
    lone = [c['leaf'] for c in tree['children'] if 'leaf' in c]
    lone += [x['leaf'] for c in tree['children'] if 'children' in c and len(c['children']) == 2 and all('leaf' in x for x in c['children'])
             and len({base(x['leaf'])[0] for x in c['children']}) == 1 for x in c['children']]
    if lone: tree, repairs, tau = build(labels, terms, hist, np.array(H['edges'], float), spread, contact, T, untype=set(lone))
    out = dict(tree=tree, repairs=repairs, noise_HU=tau, leaves={l: dict(terms=[(t, T[t]['name']) for t in terms[l]], how=how.get(l), value=val[l]) for l in labels},
               no_term=[l for l in labels if not terms[l]], missing_brightness=sorted(set(val) - set(labels)))
    if len(sys.argv) > 7:
        tree, other, groups = group_nodes(tree, json.load(open(sys.argv[7])), val); val.update(other)
        out['tree'] = tree; out['groups'] = groups; out['other_leaves'] = other
    nodes, paths = training_form(tree, val)
    sib = {}; grp = {n['id'] for n in nodes if n.get('label') is not None and not n.get('is_leaf')}
    for l, pth in paths.items(): up = [k for k in pth[:-1] if k not in grp]; sib[l] = up[-1] if up else None     # a group node is part of its label, not a split of sides
    pairs = [(l, l[:-5] + '_right') for l in paths if l.endswith('_left') and l[:-5] + '_right' in paths]
    out['checks'] = dict(labels=len(paths), all_labels_placed=sorted(set(val) - set(paths)) == [],
                         left_right_pairs=len(pairs), pairs_not_siblings=[a for a, b in pairs if sib[a] != sib[b]],
                         alone_at_root=[c['leaf'] for c in tree['children'] if 'leaf' in c])
    out['nodes'] = nodes; out['paths'] = {l: p for l, p in paths.items()}; out['value_paths'] = {str(val[l]): p for l, p in paths.items()}
    json.dump(out, open(outf, 'w'), indent=1)
    print('checks:', json.dumps(out['checks']))
    print(len(labels), 'labels;', 'noise %.1f HU;' % tau, 'repairs:', json.dumps(repairs, indent=1), 'no ontology term:', out['no_term'], '; no brightness data:', out['missing_brightness'])
