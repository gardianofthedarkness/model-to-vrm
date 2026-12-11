"""T0/T2 of plan v8 14.20: the body generator, flow matching over the body autoencoder's codes (flow_f1.Flow's design,
extended for whole bodies as 14.16/14.17 set out).

Tokens of one window (one bidirectional transformer, pre-norm):
  interior  one per body token in the window: its noisy code, its own noise level t_i (diffusion forcing: during
            training each token gets its own t, so the model learns to continue from any mix of finished and unfinished
            tokens, which region-by-region generation needs), position relative to the window centre, and its place in
            the skeleton: nearest bone segment (embedding) and coordinates in that segment's frame
  shell     body tokens touching the outside: skin distance pooled 4^3 + share known (65), same positions
  skeleton  one per bone segment of the scan: segment embedding + origin (relative to the window centre) and axes
  source    one token: data source, age (may be unknown), sex (0 unknown)
Windows: the W interior tokens nearest a random body token (W <= 4,000), the shell tokens inside the window's radius,
all skeleton tokens. Loss: ||v - (z1 - z0)||^2 on interior tokens, z_t = (1 - t) z0 + t z1 per token.
Sampling: all tokens of a window from noise with one shared t (Euler); the marginal tree loss on decoded output (F3)
comes later."""
import os, sys, math, numpy as np, torch, torch.nn as nn

TOKEN_STEP = 8 * 2.0 / 100.0                                                             # distance between neighbouring tokens, in the units of Scan.cen
TMIN = 0.05                                                                              # clean-code output: floor of the distance to the clean end in the velocity (Atlas, App. B.2)
DBITS = 6                                                                                # latent forcing: one voxel label as 6 sign bits (51 decoder classes < 64; analog bits, Chen et al. 2023)
LOOP_MAX = 32                                                                            # A12 stopping rule: at most this many passes (LoopMap's test-time cap)
DVOX = 512                                                                               # voxels per 16 mm token (8 x 8 x 8 at 2 mm)

def waves(lam, n):
    """n angular frequencies with wavelengths spaced geometrically from lam[0] to lam[1]"""
    return 2 * math.pi / torch.logspace(math.log10(lam[0]), math.log10(lam[1]), n)

def rotate(x, cs, sn):
    """x (B, H, S, 2P) turned pair by pair through the angles whose cos and sin are (B, 1, S, P)"""
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1); return torch.stack([a * cs - b * sn, a * sn + b * cs], -1).flatten(-2)

def fourier(x, freq):
    a = x @ freq; return torch.cat([a.sin(), a.cos(), x], -1)

class BodyFlow(nn.Module):
    def __init__(s, C=8, fdim=65, nseg=11, nsrc=4, d=512, layers=12, align_dim=0, rot=False, fine=False, xpred=False, lam=None, geo=False, lf=False, daxis=False, lamz=None, sketch=False, loop=False):
        """plan v9 stage 1, all off by default (the model is then unchanged). lam = (shortest, longest) wavelength in the
        units of Scan.cen: two token steps and the longest scan. fine: the position input's Fourier features get that
        range (A1 arm u). rot: rotary position on x, y, z in every layer, queries and keys normalised with one learned
        scale per head (A1 arm r). xpred: the network outputs the clean code and the velocity is derived (A5 arm j).
        geo: every interior token's own skin distances (the 64 pooled signed distances of its cell, the shell features
        without the labelled share) are concatenated with its noisy code at the input (arm g). They come from the body
        outline only, as the shell tokens do.
        lf: latent forcing (plan v9 A10; Baade et al. 2026). Each interior token also carries its 2 mm detail, the 512
        voxel labels as DBITS sign bits each (b['xt'] noisy, b['tv'] its own time): a 128-wide bottleneck, added to the
        token's input, and a second time embedding. A second head gives the clean detail (s.detail after forward). The
        code output is unchanged. Without b['xt'] the detail is pure noise at time 0 (the code phase).
        daxis: plan v9 A11 (user, 2026-12-10). With rot, a fourth rotary axis: each token's depth below the skin
        (b['idep'], b['sdep'], b['kdep']; the source token unturned), wavelengths from lamz (two token steps to the
        deepest point). The head's channel pairs are shared out evenly over x, y, z and depth.
        sketch: plan v9 4c (body_sketch.py). Sketch tokens (b['isk']) and sketch shell tokens (b['sisk']) are two more
        kinds, each with its own embedding; sketch tokens have their own input layer and output head (C numbers).
        loop: plan v9 A12 (LoopMap, Pan et al. 2026). The same layers run again: pass k >= 2 starts from X + W_Z Z(k-1),
        X the input tokens (re-injected every pass), Z the last pass's output, W_Z zero at the start (so one pass is the
        model as it was). b['K'] (B,) gives each window's pass count (absent: 1); 0 = until the change of Z between
        passes stops shrinking, at most LOOP_MAX passes (s.passes keeps the counts used). In training all passes but
        the last run without gradients."""
        super().__init__(); s.C = C; s.d = d; s.mid = None; s.rot = rot; s.xpred = xpred; s.geo = geo; s.daxis = daxis and rot
        s.align_at = max(1, layers // 3) if align_dim else 0                                        # REPA: a layer about a third of the way in
        s.align = nn.Sequential(nn.Linear(d, 2048), nn.SiLU(), nn.Linear(2048, 2048), nn.SiLU(), nn.Linear(2048, align_dim)) if align_dim else None
        s.register_buffer('fpos', torch.randn(3, 32) * 1.0); s.register_buffer('fseg', torch.randn(3, 32) * 1.0)
        if fine: s.fpos.copy_(nn.functional.normalize(s.fpos, dim=0) * waves(lam, 32))              # same random directions, wavelengths from two token steps to the longest scan
        if rot:
            P = 32; n = [P // 4] * 4 if daxis else [P - 2 * (P // 3), P // 3, P // 3]                  # channel pairs of a 64-channel head, shared out over x, y, z (and depth)
            s.register_buffer('rax', torch.cat([torch.full((k,), a) for a, k in enumerate(n)])); s.register_buffer('rw', torch.cat([waves(lamz if a == 3 else lam, k) for a, k in enumerate(n)]))
            s.qk = nn.Parameter(torch.full((layers, d // 64), 8.0))                                   # sqrt(64): the spread of plain attention's scores at the start
        s.pos = nn.Linear(67, d); s.segp = nn.Linear(67, d); s.seg = nn.Embedding(nseg + 1, d)          # last = no segment
        s.kind = nn.Embedding(4, d)                                                                      # 0 interior, 1 shell, 2 skeleton, 3 source
        s.zin = nn.Linear(C + (64 if geo else 0), d); s.tin = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        s.fin = nn.Sequential(nn.Linear(fdim, d), nn.SiLU(), nn.Linear(d, d))
        s.kin = nn.Linear(12, d); s.src = nn.Embedding(nsrc, d); s.age = nn.Linear(2, d); s.sex = nn.Embedding(3, d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, d // 64, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation='gelu'), layers)
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, C)); nn.init.zeros_(s.out[1].weight); nn.init.zeros_(s.out[1].bias)
        s.lf = lf; s.detail = None; s.sketch = sketch; s.loop = loop; s.passes = []
        if loop: s.wz = nn.Linear(d, d, bias=False); nn.init.zeros_(s.wz.weight)
        if sketch:
            s.kind2 = nn.Embedding(2, d); s.zin2 = nn.Linear(C, d)                                             # 0 sketch, 1 sketch shell
            s.out2 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, C)); nn.init.zeros_(s.out2[1].weight); nn.init.zeros_(s.out2[1].bias)
        if lf:
            DV = DVOX * DBITS; s.vin = nn.Sequential(nn.Linear(DV, 128), nn.Linear(128, d)); s.tin2 = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
            s.vout = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, DV)); nn.init.zeros_(s.vout[1].weight); nn.init.zeros_(s.vout[1].bias)
    def temb(s, t, net=None):
        f = torch.exp(-math.log(1e4) * torch.arange(32, device=t.device) / 32) * t[..., None] * 1e3; return (net or s.tin)(torch.cat([f.sin(), f.cos()], -1))
    def place(s, pos, seg, segpos):
        return s.pos(fourier(pos, s.fpos)) + s.seg(seg) + s.segp(fourier(segpos, s.fseg))
    def forward(s, b):
        """b: dict of batched tensors (B = 1 window per item, padded): zt (B,N,C), t (B,N), pos, seg, segpos, mask_i (B,N);
        sfeat (B,M,65), spos, sseg, ssegpos, mask_s; skel (B,K,12), kseg, mask_k; src (B,), age (B,2), sex (B,)"""
        zi = s.zin(torch.cat([b['zt'], b['ifeat']], -1) if s.geo else b['zt']) + s.kind.weight[0]
        if s.sketch: zi = torch.where(b['isk'][..., None], s.zin2(b['zt']) + s.kind2.weight[0], zi)
        hi = zi + s.temb(b['t']) + s.place(b['pos'], b['seg'], b['segpos'])
        if s.lf:
            xt = b.get('xt'); tv = b.get('tv')
            if xt is None: xt = torch.randn(*b['zt'].shape[:2], DVOX * DBITS, device=b['zt'].device); tv = torch.zeros_like(b['t'])
            hi = hi + s.vin(xt) + s.temb(tv, s.tin2)
        hs = s.fin(b['sfeat']) + s.place(b['spos'], b['sseg'], b['ssegpos']) + s.kind.weight[1]
        if s.sketch: hs = torch.where(b['sisk'][..., None], hs - s.kind.weight[1] + s.kind2.weight[1], hs)
        hk = s.kin(b['skel']) + s.seg(b['kseg']) + s.kind.weight[2]
        hf = (s.src(b['src']) + s.age(b['age']) + s.sex(b['sex']) + s.kind.weight[3])[:, None]
        h = torch.cat([hi, hs, hk, hf], 1)
        pad = ~torch.cat([b['mask_i'], b['mask_s'], b['mask_k'], torch.ones_like(b['mask_i'][:, :1])], 1)
        ang = None
        if s.rot:                                                                                    # interior and shell at their positions, a skeleton token at its segment's origin, the source token unturned
            rp = torch.cat([b['pos'], b['spos'], b['skel'][..., :3] / 10.0, torch.zeros_like(b['pos'][:, :1])], 1)
            if s.daxis: rp = torch.cat([rp, torch.cat([b['idep'], b['sdep'], b['kdep'], torch.zeros_like(b['idep'][:, :1])], 1)[..., None]], -1)
            a = rp[..., s.rax] * s.rw; ang = (a.cos()[:, None], a.sin()[:, None])
        o = s.run(h, pad, ang, b.get('K') if s.loop else None)
        if s.mid is not None: s.mid = s.mid[:, :hi.shape[1]]                                         # interior tokens' middle-layer states, for the alignment head
        if s.lf: s.detail = s.vout(o[:, :hi.shape[1]])
        oi = o[:, :hi.shape[1]]; o = s.out(oi)
        if s.sketch: o = torch.where(b['isk'][..., None], s.out2(oi).to(o.dtype), o)
        if s.xpred: o = (o.float() - b['zt']) / (1 - b['t']).clamp(min=TMIN)[..., None]              # clean-code output -> velocity (t = 1 is clean)
        return o
    def run(s, h, pad, ang=None, K=None):
        """the encoder layers by hand with the same weights as nn.TransformerEncoderLayer (pre-norm, gelu). No attention
        mask is ever passed: each window of the batch runs alone with its padding tokens dropped, so
        scaled_dot_product_attention takes its mask-free fast kernels (the built-in layer, and newer torch's
        memory-efficient kernel given a (B,1,1,S) mask, both build a (B,heads,S,S) mask: 3.3 GB at 4 x 7k tokens).
        Padding outputs are zero. s.ckpt recomputes each layer in the backward pass to save activation memory."""
        import torch.nn.functional as F
        from torch.utils.checkpoint import checkpoint
        def layer(L, x, cs=None, sn=None, sc=None):
            B, S, d = x.shape; H = L.self_attn.num_heads
            q, k, v = F.linear(L.norm1(x), L.self_attn.in_proj_weight, L.self_attn.in_proj_bias).view(B, S, 3, H, d // H).permute(2, 0, 3, 1, 4)
            if cs is not None:                                                           # rotary: unit queries and keys, turned by position; one learned scale per head
                q = rotate(F.normalize(q.float(), dim=-1), cs.float(), sn.float()) * (sc.float()[None, :, None, None] * (d // H) ** 0.5); k = rotate(F.normalize(k.float(), dim=-1), cs.float(), sn.float())
                q, k = q.to(v.dtype), k.to(v.dtype)
            o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, S, d)
            x = x + L.self_attn.out_proj(o)
            return x + L.linear2(F.gelu(L.linear1(L.norm2(x))))
        mids = []
        def stack(x, cs=None, sn=None):
            for n, L in enumerate(s.enc.layers, 1):
                a = (L, x) if cs is None else (L, x, cs, sn, s.qk[n - 1])
                x = checkpoint(layer, *a, use_reentrant=False) if getattr(s, 'ckpt', False) and s.training else layer(*a)
                if n == s.align_at: mids.append(x)
            return x
        def looped(x0, k, *a):                                                       # A12: k passes, all but the last without gradients
            if k == 1: return stack(x0, *a)
            with torch.no_grad():
                z = stack(x0, *a); prev = None; n = 1
                while (k == 0 and n < LOOP_MAX - 1) or n < k - 1:
                    z2 = stack(x0 + s.wz(z), *a); ch = (z2.float() - z.float()).norm() / z.float().norm().clamp(min=1e-6); z = z2; n += 1
                    if k == 0 and prev is not None and ch >= prev: break                     # the change stopped shrinking
                    prev = ch
            if k == 0: s.passes.append(n + 1)
            return stack(x0 + s.wz(z), *a)
        Ks = [1] * h.shape[0] if K is None else [int(q) for q in K.tolist()]
        if not pad.any() and len(set(Ks)) == 1:
            o = looped(h, Ks[0], *(ang or ())); s.mid = mids[0] if mids else None; return o
        out = torch.zeros_like(h); mid = torch.zeros_like(h) if s.align_at else None
        for i in range(h.shape[0]):
            keep = (~pad[i]).nonzero()[:, 0]; out[i, keep] = looped(h[i, keep][None], Ks[i], *((a_[i:i + 1, :, keep] for a_ in ang) if ang else ()))[0].to(out.dtype)
            if mid is not None: mid[i, keep] = mids[-1][0].to(mid.dtype)
        s.mid = mid; return out

class Scan:
    """one cached scan with its normalised codes: everything the windows need, as arrays"""
    def __init__(s, z, code, mean, std, meta, nseg):
        s.idx = z['idx'].astype(np.int64); s.feat = z['feat'].astype(np.float32); s.shell = z['shell'].astype(bool)
        s.seg = np.where(z['seg'] < 0, nseg, z['seg']).astype(np.int64); s.segpos = z['segpos'].astype(np.float32)
        s.skel = z['skel'].astype(np.float32)
        tok = code if code.ndim == 2 else code[(slice(None),) + tuple(s.idx.T)].T             # per-token codes (N, C) or a code grid
        s.z1 = ((tok - mean) / std).astype(np.float32)
        s.cen = (s.idx * 8 + 3.5) * 2.0 / 100.0                                          # token centre, m
        a = meta.get('age'); s.age = np.array([a / 100.0 if a else 0.0, 1.0 if a else 0.0], np.float32)
        s.sex = {'m': 1, 'f': 2}.get((meta.get('sex') or '').lower()[:1], 0); s.src = 0

def window(sc, W, rng, centre=None):
    """the W interior tokens nearest a centre token, the shell tokens within that radius, all skeleton tokens"""
    c = sc.cen[rng.integers(len(sc.cen)) if centre is None else centre]
    d = np.linalg.norm(sc.cen - c, axis=1); order = np.argsort(d, kind='stable')[:W]; r = d[order[-1]]
    sh = np.flatnonzero(sc.shell & (d <= r))
    return order, sh, c

def batch(items, dev):
    """items: list of (scan, interior idx, shell idx, centre, z0, t) -> padded tensors"""
    B = len(items); N = max(len(i[1]) for i in items); M = max(max(len(i[2]) for i in items), 1); K = max(max(len(i[0].skel) for i in items), 1)
    C = items[0][0].z1.shape[1]
    out = {k: np.zeros(s, np.float32) for k, s in dict(zt=(B, N, C), v=(B, N, C), ifeat=(B, N, 64), t=(B, N), idep=(B, N), sdep=(B, M), kdep=(B, K), pos=(B, N, 3), segpos=(B, N, 3), sfeat=(B, M, items[0][0].feat.shape[1]), spos=(B, M, 3), ssegpos=(B, M, 3), skel=(B, K, 12), age=(B, 2)).items()}
    for k, s in dict(seg=(B, N), sseg=(B, M), kseg=(B, K), src=(B,), sex=(B,)).items(): out[k] = np.zeros(s, np.int64)
    for k, s in dict(mask_i=(B, N), mask_s=(B, M), mask_k=(B, K), isk=(B, N), sisk=(B, M)).items(): out[k] = np.zeros(s, bool)
    for b, (sc, ii, ss, c, z0, t) in enumerate(items):
        n, m, k = len(ii), len(ss), len(sc.skel); z1 = sc.z1[ii]
        out['zt'][b, :n] = (1 - t[:, None]) * z0 + t[:, None] * z1; out['ifeat'][b, :n] = sc.feat[ii, :64]; out['v'][b, :n] = z1 - z0; out['t'][b, :n] = t
        po = getattr(sc, 'pos_b', None)                                                  # body coordinates (E1 of plan-em-body-coordinates), else offsets from the window centre
        out['pos'][b, :n] = po[ii] if po is not None else sc.cen[ii] - c; out['seg'][b, :n] = sc.seg[ii]; out['segpos'][b, :n] = sc.segpos[ii] / 10.0; out['mask_i'][b, :n] = True
        out['sfeat'][b, :m] = sc.feat[ss]; out['spos'][b, :m] = po[ss] if po is not None else sc.cen[ss] - c; out['sseg'][b, :m] = sc.seg[ss]; out['ssegpos'][b, :m] = sc.segpos[ss] / 10.0; out['mask_s'][b, :m] = True
        if k:
            out['skel'][b, :k] = sc.skel_b if getattr(sc, 'skel_b', None) is not None else np.c_[sc.skel[:, 1:4] - c * 10.0, sc.skel[:, 4:]]; out['kseg'][b, :k] = sc.skel[:, 0].astype(np.int64); out['mask_k'][b, :k] = True
        if getattr(sc, 'dep', None) is not None:                                            # plan v9 A11: depth below the skin, units of cen
            out['idep'][b, :n] = sc.dep[ii]; out['sdep'][b, :m] = sc.dep[ss]
            if k: out['kdep'][b, :k] = sc.kdep
        if getattr(sc, 'isk', None) is not None: out['isk'][b, :n] = sc.isk[ii]; out['sisk'][b, :m] = sc.isk[ss]   # plan v9 4c: sketch tokens
        out['src'][b] = sc.src; out['age'][b] = sc.age; out['sex'][b] = sc.sex
    for b in range(B):                                                                   # padding positions of the segment ids
        out['seg'][b, ~out['mask_i'][b]] = 0; out['sseg'][b, ~out['mask_s'][b]] = 0
    return {k: torch.tensor(v, device=dev) for k, v in out.items()}

def train_items(scans, W, B, rng, forcing=0.5):
    """B windows; with probability `forcing` each token has its own t (diffusion forcing), else one shared t"""
    items = []
    for _ in range(B):
        sc = scans[rng.integers(len(scans))]; ii, ss, c = window(sc, W, rng)
        t = rng.random(len(ii)).astype(np.float32) if rng.random() < forcing else np.full(len(ii), rng.random(), np.float32)
        items.append((sc, ii, ss, c, rng.standard_normal((len(ii), sc.z1.shape[1])).astype(np.float32), t))
    return items

@torch.no_grad()
def sample(model, sc, ii, ss, c, steps, rng, dev, amp=torch.bfloat16):
    """codes for the window's interior tokens from noise, Euler steps with one shared t; returns normalised codes"""
    z = rng.standard_normal((len(ii), sc.z1.shape[1])).astype(np.float32)
    for k in range(steps):
        t = np.full(len(ii), k / steps, np.float32)
        b = batch([(sc, ii, ss, c, z, t)], dev); b['zt'] = torch.tensor(z, device=dev)[None]           # zt given directly (z1 unknown at sampling)
        with torch.autocast('cuda', dtype=amp, enabled=dev == 'cuda'): v = model(b).float()[0].cpu().numpy()
        z = z + v / steps
    return z

def to_bits(lab):
    """decoder classes (any shape, uint8; 255 = unknown) -> sign bits (..., DBITS) in {-1, 1}, 0 where unknown"""
    b = ((lab[..., None].astype(np.int64) >> np.arange(DBITS)) & 1) * 2.0 - 1.0
    return np.where((lab == 255)[..., None], 0.0, b).astype(np.float32)

def from_bits(x, ncls):
    """bits (..., DBITS) -> the class whose bit pattern is nearest, among classes that exist: the signs give the nearest
    pattern of all 64; the few that name no class go to the nearest that does"""
    x = np.asarray(x, np.float32); k = ((x > 0).astype(np.int64) << np.arange(DBITS)).sum(-1); bad = k >= ncls
    if bad.any():
        codes = to_bits(np.arange(ncls, dtype=np.uint8)); xb = x[bad]
        k[bad] = np.concatenate([np.argmin(((xb[i:i + 65536, None, :] - codes) ** 2).sum(-1), -1) for i in range(0, len(xb), 65536)])
    return k

def token_detail(nodes, idx, lot, none):
    """(N, 512) uint8 decoder class of every 2 mm voxel of each token, in x, y, z order within the token; 255 where the
    label is unknown or names a set of classes rather than one"""
    pad = [(0, max(0, 8 * int(idx[:, a].max()) + 8 - nodes.shape[a])) for a in range(3)]
    nd = np.pad(nodes, pad, constant_values=none) if any(p[1] for p in pad) else nodes
    X, Y, Z = (q // 8 for q in nd.shape[:3]); nd = nd[:X * 8, :Y * 8, :Z * 8].reshape(X, 8, Y, 8, Z, 8)
    v = nd[idx[:, 0], :, idx[:, 1], :, idx[:, 2], :].astype(np.int64).reshape(len(idx), 512)
    lut = np.full(int(max(v.max(), none)) + 1, 255, np.int64); ok = lot >= 0; lut[np.flatnonzero(ok)] = lot[ok]
    return lut[v].astype(np.uint8)
