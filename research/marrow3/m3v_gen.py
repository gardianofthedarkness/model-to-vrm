"""Generate a leg, lengthwise cuts first: (1) all its lengthwise cuts together from noise; (2) per segment, key
cross-sections with that segment's cuts as clean context; (3) the cross-sections between, same context."""
import numpy as np, torch
import m3v_data as VD, m3v_model as VM
@torch.no_grad()
def gen_leg(model, tone, leg, device, steps=50, batch=10, seed=0, T=8, use_guides=True):
    V = VD.Views(leg); n = len(leg.chain); g = torch.Generator(device=device).manual_seed(seed); guides = V.guides() if use_guides else []
    cross = [V.cross(i) for i in range(n)]; real_c = np.stack([v['hu'] for v in cross]); real_g = np.stack([v['hu'] for v in guides]) if guides else None
    def run(wins):                                                    # each window: list of (view dict with 'x' filled if known, known flag, where to store)
        for L in sorted({len(w) for w in wins}):
            ws = [w for w in wins if len(w) == L]
            for i in range(0, len(ws), batch):
                packs = []
                for w in ws[i:i + batch]:
                    p = VD.pack([v for v, k, _ in w], tone, leg); p['x'] = torch.stack([torch.from_numpy(v['gen']) if k else p['x'][j] for j, (v, k, _) in enumerate(w)]); packs.append(p)
                b = {k: torch.stack([p[k] for p in packs]).to(device) for k in packs[0]}; known = torch.tensor([[k for _, k, _ in w] for w in ws[i:i + batch]], device=device)
                o = VM.sample(model, b, known, steps, g).cpu().numpy()
                for w, oo in zip(ws[i:i + batch], o):
                    for (v, k, _), im in zip(w, oo):
                        if not k: v['gen'] = im
    if guides: run([[(v, False, None) for v in guides]])
    for sid in sorted({e[0] for e in leg.chain}):
        own = [i for i, e in enumerate(leg.chain) if e[0] == sid]; gs = [(v, True, None) for v in guides if v['seg'] == sid]; room = T - len(gs); known = set()
        keys = [own[j] for j in np.unique(np.round(np.linspace(0, len(own) - 1, min(room, len(own)))).astype(int))]
        run([gs + [(cross[i], False, None) for i in keys]]); known |= set(keys)
        while len(known) < len(own):
            k = sorted(known); wins = []
            for a, b_ in zip(k[:-1], k[1:]):
                if b_ - a > 1:
                    mid = [int(j) for j in np.unique(np.round(np.linspace(a, b_, min(room, b_ - a + 1))).astype(int))[1:-1]]
                    wins.append(gs + [(cross[a], True, None)] + [(cross[j], False, None) for j in mid] + [(cross[b_], True, None)]); known |= set(mid)
            run(wins)
    def hu(vs):
        o = np.stack([tone.inv(v['gen']) for v in vs]); o[np.stack([v['gen'] for v in vs]) <= -0.999] = -1024; return o
    return dict(gen=hu(cross), real=real_c, gen_guides=hu(guides) if guides else None, real_guides=real_g, seg=np.array([e[0] for e in leg.chain]), guide_names=['%s %s' % (['hip', 'thigh', 'knee', 'lower leg'][v['seg']], ['', 'front', 'side'][v['kind']]) for v in guides])
