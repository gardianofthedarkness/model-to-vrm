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
GROUP_ROUNDS = 3                                                                         # plan v9 4f: matching rounds per grouping stage (a stage merges at most 2^3 x)
GROUP_HANDSHAKES = 64                                                                    # at most this many matching passes per round (each pairs free units that pick each other; stops when none do)
GROUP_TS = 0.1                                                                          # HiT eq. 11: temperature of the soft count
GROUP_TR = 0.05                                                                          # HiT eq. 9: temperature of the soft token-to-group weights

def token_edges(idx):
    """6-neighbour pairs (both directions) among tokens at integer grid positions idx (n, 3): (E, 2) local indices"""
    idx = np.asarray(idx, np.int64); lo = idx.min(0) if len(idx) else np.zeros(3, np.int64); g = idx - lo + 1; P = int(g.max()) + 2 if len(g) else 2
    key = (g[:, 0] * P + g[:, 1]) * P + g[:, 2]; o = np.argsort(key); ks = key[o]; out = []
    for st in (P * P, P, 1):
        j = np.searchsorted(ks, key + st); j = np.minimum(j, len(ks) - 1); hit = ks[j] == key + st
        a = np.flatnonzero(hit); out.append(np.c_[a, o[j[hit]]])
    e = np.concatenate(out) if out else np.zeros((0, 2), np.int64); return np.concatenate([e, e[:, ::-1]]).astype(np.int64)

def waves(lam, n):
    """n angular frequencies with wavelengths spaced geometrically from lam[0] to lam[1]"""
    return 2 * math.pi / torch.logspace(math.log10(lam[0]), math.log10(lam[1]), n)

def rotate(x, cs, sn):
    """x (B, H, S, 2P) turned pair by pair through the angles whose cos and sin are (B, 1, S, P)"""
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1); return torch.stack([a * cs - b * sn, a * sn + b * cs], -1).flatten(-2)

def fourier(x, freq):
    a = x @ freq; return torch.cat([a.sin(), a.cos(), x], -1)

class BodyFlow(nn.Module):
    def __init__(s, C=8, fdim=65, nseg=11, nsrc=4, d=512, layers=12, align_dim=0, rot=False, fine=False, xpred=False, lam=None, geo=False, lf=False, daxis=False, lamz=None, sketch=False, loop=False, group=False, maxis=False, lamm=None, bframe=False):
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
        bframe: plan v9 4i (user, 2026-12-13). With rot, direction-aware positions: the rotary x, y, z of a token are
        its offset from the window centre turned into the frame of its own bone segment (b['rpos'], b['srpos'],
        b['krpos'] from batch: axes left-right, front, long of the segment; a token without a segment keeps the grid's),
        so two tokens of one limb have the same relative position in every pose; and each interior and shell token is
        given its segment's axes on the grid (9 numbers, b['iax'], b['sax']) through its own input layer, so the model
        knows how the limb lies on the grid when it writes the codes of grid-cut cells.
        maxis: plan v9 4h / A13 (2026-12-13). With rot and daxis, a fifth rotary axis: each token's unsigned distance
        from the body's midplane (mirror_axis below; b['imir'], b['smir'], b['kmir']; the source token unturned), so a
        token and its left-right counterpart share a value; wavelengths from lamm (two token steps to the largest
        distance in training). The 32 channel pairs are then shared out 8 / 6 / 6 / 6 / 6 over x, y, z, depth, mirror.
        daxis: plan v9 A11 (user, 2026-12-10). With rot, a fourth rotary axis: each token's depth below the skin
        (b['idep'], b['sdep'], b['kdep']; the source token unturned), wavelengths from lamz (two token steps to the
        deepest point). The head's channel pairs are shared out evenly over x, y, z and depth.
        sketch: plan v9 4c (body_sketch.py). Sketch tokens (b['isk']) and sketch shell tokens (b['sisk']) are two more
        kinds, each with its own embedding; sketch tokens have their own input layer and output head (C numbers).
        loop: plan v9 A12 (LoopMap, Pan et al. 2026). The same layers run again: pass k >= 2 starts from X + W_Z Z(k-1),
        X the input tokens (re-injected every pass), Z the last pass's output, W_Z zero at the start (so one pass is the
        model as it was). b['K'] (B,) gives each window's pass count (absent: 1); 0 = until the change of Z between
        passes stops shrinking, at most LOOP_MAX passes (s.passes keeps the counts used). In training all passes but
        the last run without gradients.
        group: plan v9 4f (HiT, Wu et al. 2026). Layers split 1/5 : 1/5 : rest : 1/5 : 1/5. After the first and second
        part, the interior tokens are grouped: a router (token state + depth features -> unit q, k) gives the
        average-linkage affinity S_ij = (q_i.k_j + q_j.k_i)/2; hard groups by up to GROUP_ROUNDS rounds of matching
        over the 6-neighbour graph (locally dominant matching, as in multilevel graph coarsening), a matched pair merged
        when its affinity >= s.tau[stage]; soft weights A over the token's own and neighbouring groups pool the states (and rotary
        positions) into one token per group. After the core, each token reads back sum_g A_ig z_g plus a skip of its
        own state (projection, identity at the start). Shell, skeleton and source tokens are never grouped. Needs rot
        and daxis (b['edges'], from batch). s.gstats: per stage and window (units, hard count, soft count)."""
        super().__init__(); s.C = C; s.d = d; s.mid = None; s.rot = rot; s.xpred = xpred; s.geo = geo; s.daxis = daxis and rot; s.maxis = maxis and s.daxis; s.bframe = bframe and rot
        s.align_at = max(1, layers // 3) if align_dim else 0                                        # REPA: a layer about a third of the way in
        s.align = nn.Sequential(nn.Linear(d, 2048), nn.SiLU(), nn.Linear(2048, 2048), nn.SiLU(), nn.Linear(2048, align_dim)) if align_dim else None
        s.register_buffer('fpos', torch.randn(3, 32) * 1.0); s.register_buffer('fseg', torch.randn(3, 32) * 1.0)
        if fine: s.fpos.copy_(nn.functional.normalize(s.fpos, dim=0) * waves(lam, 32))              # same random directions, wavelengths from two token steps to the longest scan
        if rot:
            P = 32; n = [P - 4 * (P // 5)] + [P // 5] * 4 if s.maxis else [P // 4] * 4 if daxis else [P - 2 * (P // 3), P // 3, P // 3]                  # channel pairs of a 64-channel head, shared out over x, y, z (and depth)
            s.register_buffer('rax', torch.cat([torch.full((k,), a) for a, k in enumerate(n)])); s.register_buffer('rw', torch.cat([waves(lamm if a == 4 else lamz if a == 3 else lam, k) for a, k in enumerate(n)]))
            s.qk = nn.Parameter(torch.full((layers, d // 64), 8.0))                                   # sqrt(64): the spread of plain attention's scores at the start
        s.pos = nn.Linear(67, d); s.segp = nn.Linear(67, d); s.seg = nn.Embedding(nseg + 1, d)          # last = no segment
        if s.bframe: s.dirin = nn.Linear(9, d)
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
        s.group = group; s.gstats = []
        if group:
            assert rot and daxis and not (loop or sketch or lf or align_dim), 'group is built for rhy windows'
            s.gn = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)]); s.gq = nn.ModuleList([nn.Linear(d + 16, 64) for _ in range(2)]); s.gk = nn.ModuleList([nn.Linear(d + 16, 64) for _ in range(2)])
            s.gskip = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
            for L_ in s.gskip: nn.init.eye_(L_.weight)
            s.register_buffer('tau', torch.zeros(2))                                                    # merge thresholds, set by calibration before training, then fixed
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
        if s.bframe: hi = hi + s.dirin(b['iax']); hs = hs + s.dirin(b['sax'])
        if s.sketch: hs = torch.where(b['sisk'][..., None], hs - s.kind.weight[1] + s.kind2.weight[1], hs)
        hk = s.kin(b['skel']) + s.seg(b['kseg']) + s.kind.weight[2]
        hf = (s.src(b['src']) + s.age(b['age']) + s.sex(b['sex']) + s.kind.weight[3])[:, None]
        h = torch.cat([hi, hs, hk, hf], 1)
        pad = ~torch.cat([b['mask_i'], b['mask_s'], b['mask_k'], torch.ones_like(b['mask_i'][:, :1])], 1)
        ang = None
        if s.rot:                                                                                    # interior and shell at their positions, a skeleton token at its segment's origin, the source token unturned
            rp = torch.cat([b['rpos'], b['srpos'], b['krpos'], torch.zeros_like(b['pos'][:, :1])], 1) if s.bframe else torch.cat([b['pos'], b['spos'], b['skel'][..., :3] / 10.0, torch.zeros_like(b['pos'][:, :1])], 1)
            if s.daxis: rp = torch.cat([rp, torch.cat([b['idep'], b['sdep'], b['kdep'], torch.zeros_like(b['idep'][:, :1])], 1)[..., None]], -1)
            if s.maxis: rp = torch.cat([rp, torch.cat([b['imir'], b['smir'], b['kmir'], torch.zeros_like(b['imir'][:, :1])], 1)[..., None]], -1)
            ang = s.angles(rp)
        if s.group:
            s.gstats = []; o = s.grun(h, pad, rp, b['mask_i'].sum(1).tolist(), b['edges'])
        else: o = s.run(h, pad, ang, b.get('K') if s.loop else None)
        if s.mid is not None: s.mid = s.mid[:, :hi.shape[1]]                                         # interior tokens' middle-layer states, for the alignment head
        if s.lf: s.detail = s.vout(o[:, :hi.shape[1]])
        oi = o[:, :hi.shape[1]]; o = s.out(oi)
        if s.sketch: o = torch.where(b['isk'][..., None], s.out2(oi).to(o.dtype), o)
        if s.xpred: o = (o.float() - b['zt']) / (1 - b['t']).clamp(min=TMIN)[..., None]              # clean-code output -> velocity (t = 1 is clean)
        return o
    def angles(s, rp):
        a = rp[..., s.rax] * s.rw; return (a.cos()[:, None], a.sin()[:, None])
    def gstage(s, j, h, r, E):
        """one grouping stage on n units: states h (n, d), rotary positions r (n, 4), edges E (e, 2) both directions.
        Returns hard labels (n,), soft pairs (unit, group), their weights A, group count G, soft count."""
        import torch.nn.functional as F
        n = h.shape[0]; dev = h.device; tau = s.tau[j].float()
        dz = r[:, 3:4].float() * s.rw[s.rax == 3][None]
        with torch.autocast(h.device.type, enabled=False):                          # router in float32: bf16 rounding makes many exact ties, which stall the matching
            f = torch.cat([s.gn[j](h.float()), dz.sin(), dz.cos()], -1)
            q = F.normalize(s.gq[j](f), dim=-1); k = F.normalize(s.gk[j](f), dim=-1)
        lab = torch.arange(n, device=dev); soft = q.new_zeros(())
        def means(lab, G):
            c = torch.zeros(G, device=dev).index_add_(0, lab, torch.ones(n, device=dev))[:, None]
            return torch.zeros(G, q.shape[1], device=dev).index_add_(0, lab, q) / c, torch.zeros(G, k.shape[1], device=dev).index_add_(0, lab, k) / c
        aff = lambda Q, K_, u, v: 0.5 * ((Q[u] * K_[v]).sum(-1) + (Q[v] * K_[u]).sum(-1))   # mean of S over the two groups' member pairs (S is bilinear)
        for rnd in range(GROUP_ROUNDS):
            G = int(lab.max()) + 1 if n else 0; ge = lab[E]; ge = ge[ge[:, 0] != ge[:, 1]]
            if not len(ge): break
            ge = torch.unique(ge, dim=0); Q, K_ = means(lab, G); a = aff(Q, K_, ge[:, 0], ge[:, 1]).detach()
            lo_, hi_ = torch.minimum(ge[:, 0], ge[:, 1]).double(), torch.maximum(ge[:, 0], ge[:, 1]).double()
            a = a + 1e-6 * torch.frac(torch.sin(lo_ * 12.9898 + hi_ * 78.233) * 43758.5453).float()   # same tiny jitter both ways: breaks exact ties
            u = torch.arange(G, device=dev); free = torch.ones(G, dtype=torch.bool, device=dev); pu, pv = [], []
            for _ in range(GROUP_HANDSHAKES):                                       # locally dominant matching (Preis 1999; Manne & Bisseling 2007): free pairs that pick each other
                em = free[ge[:, 0]] & free[ge[:, 1]]
                if not em.any(): break
                g2, a2 = ge[em], a[em]; best = torch.full((G,), -float('inf'), device=dev).scatter_reduce(0, g2[:, 0], a2, 'amax')
                isb = a2 >= best[g2[:, 0]]; bv = torch.full((G,), G, device=dev, dtype=torch.long).scatter_reduce(0, g2[isb, 0], g2[isb, 1], 'amin')
                mut = (bv < G) & (bv[bv.clamp(max=G - 1)] == u) & (u < bv)
                if not mut.any(): break
                pu.append(u[mut]); pv.append(bv[mut]); free[u[mut]] = False; free[bv[mut]] = False
            if not pu: break
            cu, cv = torch.cat(pu), torch.cat(pv); ps = aff(Q, K_, cu, cv); sig = torch.sigmoid((ps - tau) / GROUP_TS); ok = ps.detach() >= tau
            last = (not ok.any()) or rnd == GROUP_ROUNDS - 1
            soft = soft + sig[ok].sum() + (sig[~ok].sum() if last else 0.0)
            if not ok.any(): break
            m = u.clone(); m[cv[ok]] = cu[ok]; lab = torch.unique(m[lab], return_inverse=True)[1]
        G = int(lab.max()) + 1 if n else 0; Q, K_ = means(lab, G)
        key = torch.unique(torch.cat([torch.arange(n, device=dev), E[:, 0]]) * G + torch.cat([lab, lab[E[:, 1]]]))
        pi, pg = key // G, key % G
        e = 0.5 * ((q[pi] * K_[pg]).sum(-1) + (k[pi] * Q[pg]).sum(-1)) / GROUP_TR
        mx = torch.full((n,), -float('inf'), device=dev).scatter_reduce(0, pi, e.detach(), 'amax'); w = (e - mx[pi]).exp()
        A = w / torch.zeros(n, device=dev).index_add_(0, pi, w)[pi]
        return lab, pi, pg, A, G, n - soft
    def grun(s, h, pad, rp, ni, edges):
        """the layers with two grouping stages (plan v9 4f), each window alone (its padding dropped)"""
        import torch.nn.functional as F
        L_ = s.enc.layers; nl = len(L_); p = nl // 5; cut = [0, p, 2 * p, nl - 2 * p, nl - p, nl]
        def layer(L, x, cs, sn, sc):
            B, S, d = x.shape; H = L.self_attn.num_heads
            q, k, v = F.linear(L.norm1(x), L.self_attn.in_proj_weight, L.self_attn.in_proj_bias).view(B, S, 3, H, d // H).permute(2, 0, 3, 1, 4)
            q = rotate(F.normalize(q.float(), dim=-1), cs.float(), sn.float()) * (sc.float()[None, :, None, None] * (d // H) ** 0.5); k = rotate(F.normalize(k.float(), dim=-1), cs.float(), sn.float())
            o = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v).transpose(1, 2).reshape(B, S, d)
            x = x + L.self_attn.out_proj(o); return x + L.linear2(F.gelu(L.linear1(L.norm2(x))))
        def part(x, r, a, b_):
            from torch.utils.checkpoint import checkpoint
            cs, sn = s.angles(r)
            for i in range(cut[a], cut[b_]):
                args = (L_[i], x, cs, sn, s.qk[i]); x = checkpoint(layer, *args, use_reentrant=False) if getattr(s, 'ckpt', False) and s.training else layer(*args)
            return x
        def pool(A, pi, pg, G, v):
            w = A.to(torch.float32)[:, None]; num = torch.zeros(G, v.shape[1], device=v.device).index_add_(0, pg, w * v[pi].float())
            return num / torch.zeros(G, device=v.device).index_add_(0, pg, w[:, 0])[:, None]
        out = torch.zeros_like(h)
        for i in range(h.shape[0]):
            keep = (~pad[i]).nonzero()[:, 0]; x = h[i, keep][None]; r = rp[i, keep][None]; n = int(ni[i]); E = edges[i]; saved = []; st = []
            for j in range(2):
                x = part(x, r, j, j + 1); hi = x[0, :n]; lab, pi, pg, A, G, ks = s.gstage(j, hi, r[0, :n], E)
                st.append(dict(units=n, hard=G, soft=ks)); saved.append((hi, r, pi, pg, A, n))
                ge = lab[E]; E = torch.unique(ge[ge[:, 0] != ge[:, 1]], dim=0) if len(ge) else ge
                x = torch.cat([pool(A, pi, pg, G, hi).to(x.dtype)[None], x[:, n:]], 1); r = torch.cat([pool(A, pi, pg, G, r[0, :n])[None].to(r.dtype), r[:, n:]], 1); n = G
            x = part(x, r, 2, 3)
            for j in (1, 0):
                hi, r, pi, pg, A, n0 = saved[j]; z = x[0, :n]
                back = torch.zeros(n0, z.shape[1], device=z.device).index_add_(0, pi, A[:, None] * z[pg].float())
                x = torch.cat([(back + s.gskip[j](hi).float()).to(x.dtype)[None], x[:, n:]], 1); n = n0
                x = part(x, r, 4 - j, 5 - j)
            out[i, keep] = x[0].to(out.dtype); s.gstats.append(st)
        s.mid = None; return out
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
        s.tax = np.tile(np.eye(3, dtype=np.float32), (len(s.idx), 1, 1))                   # plan v9 4i: each token's segment axes (rows left-right, front, long); the grid's without a segment
        for r in s.skel: s.tax[s.seg == int(r[0])] = r[4:13].reshape(3, 3)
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

def mirror_axis(cen, skin, skel, segs):
    """plan v9 4h: unsigned distance from the body's midplane per token and per skeleton token (units of cen), with the
    plane (normal, offset) and its fit. The plane is the body outline's own mirror plane, found by reflection matching
    (iterative closest point on the reflected skin points; skin = the tokens' nearest skin points from body_depth.py,
    on the 4 mm outline, so the plane is not tied to the 16 mm token grid): start from the grid's left-right axis (x of
    the RAS scan grid, also of a character brought to it) through the skin's centroid; reflect every skin point, pair it
    with the nearest skin point, keep the closer half of the pairs (one-sided parts such as a raised arm or a cut edge fall
    out), and refit: normal = main direction of the pairs' differences, through the mean of their midpoints. Repeated
    until the plane stops moving. That gives the direction. The plane is then put through the median of the midline
    segments' origins (head, neck, thorax, lumbar, pelvis: their centres lie on the midline) when the scan has any,
    else it stays at the outline's own offset. The bone frames' axes are not used: a cut bone's frame falls back to
    its principal axes and can point anywhere. Checked on 57 held-out scans against the left/right structure pairs
    (a13_midplane.py): off by 3.5 mm in the median, 10 mm at 90%, 19 mm at worst. fit = median distance of the kept pairs after reflection (units of cen)."""
    from scipy.spatial import cKDTree
    P = np.unique(np.round(skin.astype(np.float64), 4), axis=0); T = cKDTree(P); n = np.array([1.0, 0.0, 0.0]); off = float(P.mean(0) @ n); fit = 0.0
    for _ in range(100):
        Q = P - 2 * (P @ n - off)[:, None] * n; d, j = T.query(Q); keep = d <= np.median(d); fit = float(np.median(d[keep]))
        D = P[j[keep]] - P[keep]; M = (P[j[keep]] + P[keep]) / 2                              # long differences (pairs across the body) weigh most in the direction
        n2 = np.linalg.svd(D, full_matrices=False)[2][0]; n2 = n2 * np.sign(n2 @ n); off2 = float(np.mean(M @ n2))
        done = np.degrees(np.arccos(min(1.0, float(n2 @ n)))) < 1e-3 and abs(off2 - off) < 1e-5; n, off = n2, off2
        if done: break
    o = skel[:, 1:4] / 10.0 if len(skel) else np.zeros((0, 3))
    ax = [i for i, r in enumerate(skel) if segs[int(r[0])] in ('head', 'neck', 'thorax', 'lumbar', 'pelvis')]
    if ax: off = float(np.median(o[ax] @ n))                                             # the plane goes through the midline bones when the scan has any
    return np.abs(cen @ n - off).astype(np.float32), np.abs(o @ n - off).astype(np.float32), (n, off, fit)

def batch(items, dev):
    """items: list of (scan, interior idx, shell idx, centre, z0, t) -> padded tensors"""
    B = len(items); N = max(len(i[1]) for i in items); M = max(max(len(i[2]) for i in items), 1); K = max(max(len(i[0].skel) for i in items), 1)
    C = items[0][0].z1.shape[1]
    out = {k: np.zeros(s, np.float32) for k, s in dict(zt=(B, N, C), v=(B, N, C), ifeat=(B, N, 64), t=(B, N), idep=(B, N), sdep=(B, M), kdep=(B, K), imir=(B, N), smir=(B, M), kmir=(B, K), pos=(B, N, 3), rpos=(B, N, 3), srpos=(B, M, 3), krpos=(B, K, 3), iax=(B, N, 9), sax=(B, M, 9), segpos=(B, N, 3), sfeat=(B, M, items[0][0].feat.shape[1]), spos=(B, M, 3), ssegpos=(B, M, 3), skel=(B, K, 12), age=(B, 2)).items()}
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
        tx = getattr(sc, 'tax', None)
        if tx is not None:                                                                  # plan v9 4i: positions in each token's segment frame, and the frame itself
            out['rpos'][b, :n] = np.einsum('nij,nj->ni', tx[ii], sc.cen[ii] - c); out['srpos'][b, :m] = np.einsum('nij,nj->ni', tx[ss], sc.cen[ss] - c)
            out['iax'][b, :n] = tx[ii].reshape(n, 9); out['sax'][b, :m] = tx[ss].reshape(m, 9)
            if k: out['krpos'][b, :k] = np.einsum('kij,kj->ki', sc.kax if getattr(sc, 'kax', None) is not None else sc.skel[:, 4:13].reshape(k, 3, 3), sc.skel[:, 1:4] / 10.0 - c)   # kax: canonical axes (flag Q)
        if getattr(sc, 'dep', None) is not None:                                            # plan v9 A11: depth below the skin, units of cen
            out['idep'][b, :n] = sc.dep[ii]; out['sdep'][b, :m] = sc.dep[ss]
            if k: out['kdep'][b, :k] = sc.kdep
        if getattr(sc, 'mir', None) is not None:                                            # plan v9 4h: distance from the midplane, units of cen
            out['imir'][b, :n] = sc.mir[ii]; out['smir'][b, :m] = sc.mir[ss]
            if k: out['kmir'][b, :k] = sc.kmir
        if getattr(sc, 'isk', None) is not None: out['isk'][b, :n] = sc.isk[ii]; out['sisk'][b, :m] = sc.isk[ss]   # plan v9 4c: sketch tokens
        out['src'][b] = sc.src; out['age'][b] = sc.age; out['sex'][b] = sc.sex
    for b in range(B):                                                                   # padding positions of the segment ids
        out['seg'][b, ~out['mask_i'][b]] = 0; out['sseg'][b, ~out['mask_s'][b]] = 0
    r = {k: torch.tensor(v, device=dev) for k, v in out.items()}
    r['edges'] = [torch.tensor(token_edges(sc.idx[ii]) if hasattr(sc, 'idx') and getattr(sc, 'isk', None) is None else np.zeros((0, 2), np.int64), device=dev) for sc, ii, *_ in items]       # plan v9 4f: 6-neighbour pairs of each window's interior tokens
    return r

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
