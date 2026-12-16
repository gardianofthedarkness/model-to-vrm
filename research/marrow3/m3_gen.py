"""Generate every section of a leg from its outlines: key sections first, then the ones between (same weights)."""
import numpy as np, torch
import m3_model as M
@torch.no_grad()
def gen_leg(model, ds, leg, device, steps=50, batch=12, seed=0, T=8):
    n = len(leg.chain); full = ds.build(leg, np.arange(n)); x = torch.full((n, 256, 256), -1.0); known = np.zeros(n, bool)
    g = torch.Generator(device=device).manual_seed(seed)
    def run(wins):
        for L in sorted({len(w) for w in wins}):
            ws = [w for w in wins if len(w) == L]
            for i in range(0, len(ws), batch):
                idx = torch.tensor(np.array(ws[i:i + batch])); k = torch.from_numpy(known[idx.numpy()]).to(device)
                o = M.sample(model, x[idx].to(device), k, full['mask'][idx].to(device), full['c'][idx].to(device), full['seg'][idx].to(device), full['pos'][idx].to(device), torch.linalg.inv(full['frame'][idx][:, :1]).to(device) @ full['frame'][idx].to(device), steps, g).cpu()
                for w, oo in zip(idx.numpy(), o): x[w] = oo
        for w in wins: known[w] = True
    run([np.unique(np.round(np.linspace(0, n - 1, T)).astype(int))])
    while not known.all():
        k = np.flatnonzero(known); wins = []
        for a, b in zip(k[:-1], k[1:]):
            if b - a > 1: wins.append(np.unique(np.round(np.linspace(a, b, min(T, b - a + 1))).astype(int)))
        run(wins)
    return x.numpy(), full['x'].numpy(), full['mask'].numpy()
