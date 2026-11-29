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
args: <label_ids_v2.json> <ts_snomed.csv> <uberon-basic.obo> <out json> [label_stats.json]"""
import sys, json, csv, re, collections

TISSUE = {'subcutaneous fat': 'subcutaneous adipose tissue', 'other fat': 'adipose tissue', 'other lean': 'soft tissue',
          'gas': None, 'dense unlabelled': 'bone tissue', 'skeletal muscle (unnamed)': 'skeletal muscle organ',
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
    seen = set(); st = list(start)
    while st:
        k = st.pop()
        if k in seen or k not in T: continue
        seen.add(k); st += sum((T[k][r] for r in rels), [])
    return seen

def build(mapping, T):
    labels = sorted(mapping)
    anc = {r: {l: ancestors(T, mapping[l], r) for l in labels} for r in (('isa',), ('isa', 'partof'))}
    kept, dropped = [], []
    for rels in (('isa',), ('isa', 'partof')):
        sets = collections.defaultdict(set)
        for l in labels:
            for a in anc[rels][l]: sets[a].add(l)
        # most specific term per distinct set: the one with fewest ancestors of its own
        best = {}
        for a, s in sets.items():
            key = frozenset(s); d = len(ancestors(T, [a], rels))
            if len(key) >= 2 and (key not in best or d > best[key][1]): best[key] = (a, d)
        for key, (a, _) in sorted(best.items(), key=lambda kv: (-len(kv[0]), kv[1][0])):
            if any(key == k for k, _, _ in kept): continue
            if all(key <= k or k <= key or not (key & k) for k, _, _ in kept): kept.append((key, a, rels[-1]))
            else: dropped.append((T[a]['name'], len(key)))
    nodes = sorted(kept, key=lambda x: -len(x[0]))
    parent = {}
    for i, (s, a, r) in enumerate(nodes):
        sup = [j for j, (s2, _, _) in enumerate(nodes) if j != i and s < s2]
        parent[i] = min(sup, key=lambda j: len(nodes[j][0])) if sup else None
    return nodes, parent, dropped

if __name__ == '__main__':
    idf, snf, obo, outf = sys.argv[1:5]; stats = sys.argv[5] if len(sys.argv) > 5 else None
    J = json.load(open(idf)); ids, classes = J['ids'], J['classes']
    T = parse_obo(obo); rows = list(csv.DictReader(open(snf, encoding='utf-8')))
    mapping, how, unmatched = map_labels(ids, classes, rows, T)
    nodes, parent, dropped = build(mapping, T)
    def leaf_parent(l):
        c = [i for i, (s, _, _) in enumerate(nodes) if l in s]
        return min(c, key=lambda i: len(nodes[i][0])) if c else None
    placed = {}
    if stats:   # labels the ontology lacks hang under the tree node of the named structure they touch most (data, not a choice)
        S = json.load(open(stats)); C = S['contact_mm2']
        for l in unmatched:
            row = [(C[ids[l]][ids[m]], m) for m in mapping if not m.startswith('class:') and m in ids and base(m)[0] != base(l)[0]]
            if row and max(row)[0] > 0:
                nb = max(row)[1]; placed[l] = dict(parent=leaf_parent(nb), by_contact_with=nb, contact_mm2=max(row)[0])
    out = dict(nodes=[dict(id=i, term=a, name=T[a]['name'], via=r, parent=parent[i], labels=sorted(s)) for i, (s, a, r) in enumerate(nodes)],
               leaves={l: dict(terms=[(t, T[t]['name']) for t in mapping[l]], how=how.get(l), parent=leaf_parent(l)) for l in sorted(mapping)},
               placed_by_contact=placed, unmatched=[l for l in unmatched if l not in placed], dropped=dropped[:200], n_dropped=len(dropped))
    json.dump(out, open(outf, 'w'), indent=1)
    print(len(mapping), 'labels mapped;', len(placed), 'placed by contact:', {k: v['by_contact_with'] for k, v in placed.items()}, '; still unmatched:', [l for l in unmatched if l not in placed])
    print(len(nodes), 'tree nodes;', len(dropped), 'crossing sets dropped')
