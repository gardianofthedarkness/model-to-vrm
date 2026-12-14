"""Stage one of the plain-structure direction (user, 2026-12-13): a merged COPY of the body units cache with five
tissues: bone, muscle (tendon included: the labels already count it as muscle), air (the lungs: the cache has no
separate gut-gas or airway unit), fat, soft organ; plus outside. The original cache and its labels are not touched.
Only `nodes` and index.json change; tokens, shell, features and frames are the scan's own.
A unit's tissue is read from its name (the units are already tissue x body segment): 'bone *' -> bone, 'muscle *' and
'longus colli *' -> muscle, 'lung *' -> air, 'fat layer' and 'breast *' -> fat, 'outside' -> outside, the rest ->
soft organ. The group target 'body' (somewhere inside, unit unknown) stays a group over the five tissues.
usage: python body_tissue5.py <units cache dir> <out dir>"""
import sys, os, json, numpy as np
def tissue(n):
    if n == 'outside': return 'outside'
    if n.startswith('bone '): return 'bone'
    if n.startswith('muscle ') or n.startswith('longus colli'): return 'muscle'
    if n.startswith('lung '): return 'air'
    if n == 'fat layer' or n.startswith('breast '): return 'fat'
    return 'soft organ'
if __name__ == '__main__':
    src, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True); I = json.load(open(os.path.join(src, 'index.json'))); names = I['leaf_names']; NT = len(I['target_leaves'])
    new = sorted({tissue(n) for n in names}); tn = ['body'] + new                         # targets: 0 the group, then one per tissue
    lut = np.full(65536, I['none'], np.uint16)
    for t, ls in enumerate(I['target_leaves']):
        ts = {tissue(names[l]) for l in ls}; lut[t] = 1 + new.index(ts.pop()) if len(ts) == 1 else 0
    J = dict(I); J.update(note='five tissues (body_tissue5.py): a merged copy of ' + os.path.basename(src.rstrip('/\\')) + '; ' + I['note'][:200], leaves=list(range(1, len(tn))), leaf_names=new, target_names=tn,
                  target_leaves=[list(range(len(new)))] + [[k] for k in range(len(new))], parent=[-1] + [0] * len(new), outside=1 + new.index('outside'), merged_from={n: tissue(n) for n in names})
    json.dump(J, open(os.path.join(dst, 'index.json'), 'w')); cnt = np.zeros(len(tn), np.int64); n = 0
    for f in sorted(os.listdir(src)):
        if not f.endswith('.npz') or f.endswith('.tmp.npz'): continue
        if os.path.exists(os.path.join(dst, f)): n += 1; continue                         # resumed run: the counts then cover only the new files
        z = dict(np.load(os.path.join(src, f))); z['nodes'] = lut[z['nodes']]; u, c = np.unique(z['nodes'][z['nodes'] != I['none']], return_counts=True); cnt[u] += c
        np.savez_compressed(os.path.join(dst, f + '.tmp.npz'), **z); os.replace(os.path.join(dst, f + '.tmp.npz'), os.path.join(dst, f)); n += 1
    print('scans', n, {a: int(b) for a, b in zip(tn, cnt)}, 'outside target', J['outside'])
