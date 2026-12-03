"""D5 of plan v8 14.20: the body held-out set, fixed once, never trained on, so scores compare across every later run.
Region of a scan from its skeleton tokens (body_cache_v1 skel rows: B0 segment id first): whole = thorax and a femur,
trunk = thorax or lumbar without a femur, pelvis-legs = pelvis or a femur without the thorax. Per region N scans, drawn
from TotalSegmentator's own test split first, then val, then train (pelvis-legs scans are few), women and men alternating, spread over age (evenly
spaced in age order). The heads keep the head model's own test split (HaN-Seg + PDDCA test heads); the elf shell is not
training data. usage: d5_heldout.py <body_cache_v1 dir> <out json> [N per region = 20]"""
import os, sys, json, numpy as np

def main():
    cdir, out = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    I = json.load(open(os.path.join(cdir, 'index.json'))); seg = {s: i for i, s in enumerate(I['segments'])}
    reg = {}
    for c, v in I['scans'].items():
        s = set(np.load(os.path.join(cdir, c + '.npz'))['skel'][:, 0].astype(int).tolist())
        th, lu, pe = seg['thorax'] in s, seg['lumbar'] in s, seg['pelvis'] in s; fe = bool(s & {seg['femur_left'], seg['femur_right']})
        reg[c] = 'whole' if th and fe else 'trunk' if (th or lu) and not fe else 'pelvis_legs' if (pe or fe) and not th else None
    held = {}
    for r in ('trunk', 'pelvis_legs', 'whole'):
        pick = []
        for split in ('test', 'val', 'train'):
            pool = sorted([c for c, v in I['scans'].items() if reg[c] == r and v['split'] == split and c not in pick], key=lambda c: (I['scans'][c].get('age') or 0, c))
            by = {g: [c for c in pool if (I['scans'][c].get('sex') or '?')[:1].lower() == g] for g in 'fm'}; by['?'] = [c for c in pool if c not in by['f'] + by['m']]
            need = N - len(pick)
            for g in 'fm?':                                                                # evenly spaced in age within each sex
                k = min(len(by[g]), -(-need // 2) if g != '?' else need)
                if k: by[g] = [by[g][i] for i in np.linspace(0, len(by[g]) - 1, k).round().astype(int)]
            alt = [c for pair in zip(by['f'], by['m']) for c in pair] + by['f'][len(by['m']):] + by['m'][len(by['f']):] + by['?']
            pick += alt[:need]
            if len(pick) >= N: break
        held[r] = sorted(pick)
    cnt = {r: sum(1 for c in reg if reg[c] == r) for r in ('trunk', 'pelvis_legs', 'whole')}
    J = dict(note='D5 body held-out set (plan v8 14.20); never trained on; heads: the head model test split; elf shell: not training data',
             per_region=held, all=sorted(c for v in held.values() for c in v), region_counts=cnt,
             sources={r: {s: sum(I['scans'][c]['split'] == s for c in v) for s in ('test', 'val', 'train')} for r, v in held.items()})
    json.dump(J, open(out, 'w'), indent=1); print(json.dumps({k: J[k] for k in ('region_counts', 'sources')}), len(J['all']))

if __name__ == '__main__': main()
