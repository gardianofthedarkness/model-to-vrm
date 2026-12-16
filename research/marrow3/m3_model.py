"""MARROW 3.0 generator: a transformer on raw pixel patches over a window of sections, following the published JiT
recipe (bottleneck patch embedding, RMS norm, normalised queries and keys, SwiGLU, zero-started adaptive norm, clean
picture predicted and velocity loss with the 0.05 clamp, noise levels drawn towards the noisy end).
Position enters every attention layer as a rotation (rotary), as in JiT and Atlas: row and column inside a section,
and the section's place along the leg across sections, so attention depends on offsets between tokens.
Each section has its own noise level, so clean sections act as context and any order of generation uses the same weights."""
import math, torch, torch.nn as nn, torch.nn.functional as F
T_MEAN, T_STD, T_EPS = -0.8, 0.8, 0.05                               # JiT's published values (denoiser.py, main_jit.py)

def fourier(x, n=16):
    f = 2 ** torch.arange(n, device=x.device, dtype=torch.float32) * math.pi / 8
    a = x[..., None].float() * f; return torch.cat([a.sin(), a.cos()], -1).flatten(-2)

class RMSNorm(nn.Module):
    def __init__(s, d, affine=True): super().__init__(); s.w = nn.Parameter(torch.ones(d)) if affine else None
    def forward(s, x):
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6); y = y.type_as(x)
        return y * s.w if s.w is not None else y

FRAME_UNITS = (2.0, 2.0, 1.0, 1.0, 0.5, 0.5)                          # distance units of the pose groups, in picture widths

def pose_mix(q, k, A, Ainv):
    """Relative pose between sections, in the manner of Atlas's camera encoding: groups of four channels are multiplied
    by the section's pose (keys) and its inverse transpose (queries), so their product holds only the pose of one
    section seen from the other. q, k: B,h,T,4G; A, Ainv: B,T,G,4,4."""
    B, h, T, _ = q.shape; G = A.shape[2]
    qf = torch.einsum('btgji,bhtgj->bhtgi', Ainv, q.float().view(B, h, T, G, 4)); kf = torch.einsum('btgij,bhtgj->bhtgi', A, k.float().view(B, h, T, G, 4))
    return qf.reshape(B, h, T, 4 * G).type_as(q), kf.reshape(B, h, T, 4 * G).type_as(k)

def rotate(x, ang):
    """x: ...,L,D (D even); ang: broadcastable to ...,L,D/2. Rotates channel pairs by the angles."""
    a, b = x[..., 0::2], x[..., 1::2]; c, s_ = ang.cos().type_as(x), ang.sin().type_as(x)
    return torch.stack([a * c - b * s_, a * s_ + b * c], -1).flatten(-2)

class Attn(nn.Module):
    def __init__(s, d, h): super().__init__(); s.h = h; s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d); s.qn, s.kn = RMSNorm(d // h), RMSNorm(d // h)
    def forward(s, x, ang, pose=None):                                # ang: B or 1, 1, L, rotated pairs
        B, L, D = x.shape; q, k, v = s.qkv(x).view(B, L, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4); q, k = s.qn(q), s.kn(k)
        if pose is None: q, k = rotate(q, ang), rotate(k, ang)
        else:
            n = 2 * ang.shape[-1]; qp, kp = pose_mix(q[..., n:], k[..., n:], *pose)
            q, k = torch.cat([rotate(q[..., :n], ang), qp], -1), torch.cat([rotate(k[..., :n], ang), kp], -1)
        return s.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, D))

class SwiGLU(nn.Module):
    def __init__(s, d): super().__init__(); h = int(4 * d * 2 / 3); s.a = nn.Linear(d, 2 * h); s.b = nn.Linear(h, d)
    def forward(s, x): u, g = s.a(x).chunk(2, -1); return s.b(F.silu(u) * g)

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.n = nn.ModuleList([RMSNorm(d, False) for _ in range(3)]); s.sa, s.ta, s.mlp = Attn(d, h), Attn(d, h), SwiGLU(d)
        s.mod = nn.Linear(d, 9 * d); nn.init.zeros_(s.mod.weight); nn.init.zeros_(s.mod.bias)        # zero start: each branch begins switched off
    def forward(s, x, e, ang_s, ang_t, pose=None):                    # x: B,T,P,D   e: B,T,D
        B, T, P, D = x.shape; m = s.mod(e).view(B, T, 1, 9, D)
        y = s.n[0](x) * (1 + m[..., 0, :]) + m[..., 1, :]; x = x + m[..., 2, :] * s.sa(y.reshape(B * T, P, D), ang_s).view(B, T, P, D)
        y = s.n[1](x) * (1 + m[..., 3, :]) + m[..., 4, :]; x = x + m[..., 5, :] * s.ta(y.transpose(1, 2).reshape(B * P, T, D), ang_t, pose).view(B, P, T, D).transpose(1, 2)
        y = s.n[2](x) * (1 + m[..., 6, :]) + m[..., 7, :]; return x + m[..., 8, :] * s.mlp(y)

class SectionModel(nn.Module):
    def __init__(s, n=256, patch=16, d=384, depth=12, heads=6, n_seg=4, n_c=10, bottleneck=128, frames=False):
        super().__init__(); s.n, s.p, s.d, s.h = n, patch, d, heads; g = n // patch; s.g = g; hd = d // heads; s.frames = frames; nt = (hd - 4 * len(FRAME_UNITS)) // 2 if frames else hd // 2
        s.inp = nn.Sequential(nn.Linear(2 * patch * patch, bottleneck, bias=False), nn.Linear(bottleneck, d))
        s.seg = nn.Embedding(n_seg, d); s.cond = nn.Sequential(nn.Linear((n_c + 1) * 32, d), nn.SiLU(), nn.Linear(d, d))
        s.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        s.out_n = RMSNorm(d, False); s.out_m = nn.Linear(d, 2 * d); s.out = nn.Linear(d, patch * patch)
        nn.init.zeros_(s.out_m.weight); nn.init.zeros_(s.out_m.bias); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
        fr = 1.0 / (10000 ** (torch.arange(hd // 4, dtype=torch.float32) / (hd // 4)))               # half the pairs for rows, half for columns
        r, c = torch.meshgrid(torch.arange(g, dtype=torch.float32), torch.arange(g, dtype=torch.float32), indexing='ij')
        s.register_buffer('ang_s', torch.cat([r.reshape(-1, 1) * fr, c.reshape(-1, 1) * fr], -1)[None, None], persistent=False)
        s.register_buffer('fr_t', 1.0 / (10000 ** (torch.arange(nt, dtype=torch.float32) / nt)), persistent=False)
    def patches(s, x):                                                # B,T,C,H,W -> B,T,P,C*p*p
        B, T, C, H, W = x.shape; p = s.p
        return x.view(B, T, C, H // p, p, W // p, p).permute(0, 1, 3, 5, 2, 4, 6).reshape(B, T, (H // p) * (W // p), C * p * p)
    def forward(s, z, mask, t, c, seg, pos, frame=None):
        """z, mask: B,T,H,W; t: B,T in [0,1] (1 = clean); c: B,T,n_c; seg: B,T; pos: B,T place along the leg in section steps. Returns the clean sections."""
        B, T, H, W = z.shape; P = s.g * s.g; e = s.cond(fourier(torch.cat([t[..., None], c], -1))) + s.seg(seg)
        x = s.inp(s.patches(torch.stack([z, mask], 2))) + e[:, :, None]
        ang_t = (pos.float()[..., None] * s.fr_t)[:, None].expand(B, P, T, -1).reshape(B * P, 1, T, -1)
        pose = None
        if s.frames:                                                  # B,T,4,4 (mm) -> per distance unit, repeated for every patch
            u = torch.tensor(FRAME_UNITS, device=z.device) * s.n; A = frame.float()[:, :, None].repeat(1, 1, len(FRAME_UNITS), 1, 1); A[..., :3, 3] = A[..., :3, 3] / u[:, None]
            Ai = torch.linalg.inv(A); pose = tuple(m[:, None].expand(B, P, T, -1, 4, 4).reshape(B * P, T, -1, 4, 4) for m in (A, Ai))
        for b in s.blocks: x = b(x, e, s.ang_s, ang_t, pose)
        a, b_ = s.out_m(e).chunk(2, -1); x = s.out(s.out_n(x) * (1 + a[:, :, None]) + b_[:, :, None]); p = s.p
        return x.view(B, T, H // p, W // p, p, p).permute(0, 1, 2, 4, 3, 5).reshape(B, T, H, W)

def noise_levels(B, T, device):
    """Per-section time in [0,1] (1 = clean). A third of windows all noisy, a third with clean ends, a third with random clean sections."""
    t = torch.sigmoid(torch.randn(B, T, device=device) * T_STD + T_MEAN); kind = torch.randint(0, 3, (B,), device=device)
    clean = torch.zeros(B, T, dtype=torch.bool, device=device)
    clean[kind == 1, 0] = True; clean[kind == 1, -1] = True
    r = (torch.rand(B, T, device=device) < torch.rand(B, 1, device=device)) & (kind == 2)[:, None]; r[:, 0] &= ~r.all(1); clean |= r
    return torch.where(clean, torch.ones_like(t), t), clean

def loss_fn(model, x, mask, c, seg, pos, frame=None, per_section=False, gen=None):
    B, T = x.shape[:2]; t, clean = noise_levels(B, T, x.device); e = torch.randn(x.shape, device=x.device, generator=gen) if gen is not None else torch.randn_like(x); tt = t[..., None, None]
    z = tt * x + (1 - tt) * e; xp = model(z, mask, t, c, seg, pos, frame).float()
    den = (1 - tt).clamp(min=T_EPS); v, vp = (x - z) / den, (xp - z) / den
    if per_section: return ((vp - v) ** 2).mean((-1, -2)), clean, t
    w = (~clean).float()[..., None, None]; return ((vp - v) ** 2 * w).sum() / (w.sum() * x.shape[-1] * x.shape[-2]).clamp(min=1)

@torch.no_grad()
def sample(model, x, known, mask, c, seg, pos, frame=None, steps=50, gen=None):
    """Fill the sections where known is False: Euler steps from noise to picture; the last step lands on the predicted picture."""
    z = torch.where(known[..., None, None], x, torch.randn(x.shape, device=x.device, generator=gen)); ts = torch.linspace(0, 1, steps + 1, device=x.device)
    for i in range(steps):
        t = torch.where(known, torch.ones_like(known, dtype=torch.float32), ts[i].expand_as(known).float())
        with torch.autocast(x.device.type, dtype=torch.bfloat16 if x.device.type == 'cuda' else torch.float32, enabled=x.device.type == 'cuda'):
            xp = model(z, mask, t, c, seg, pos, frame).float()
        v = (xp - z) / (1 - ts[i]).clamp(min=T_EPS) if i < steps - 1 else (xp - z) / (ts[i + 1] - ts[i])
        z = torch.where(known[..., None, None], x, z + (ts[i + 1] - ts[i]) * v)
    return torch.where(mask > 0, z, -torch.ones_like(z))
