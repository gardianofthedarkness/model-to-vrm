"""MARROW 3.0 generator: a plain transformer on raw pixel patches (in the manner of JiT: predict the clean picture,
train on velocity), over a window of sections. Each section has its own noise level (forcing), so clean sections
act as context and any order of generation (key sections first, then between) uses the same weights.
Attention is split: within a section, then across sections at the same patch."""
import math, torch, torch.nn as nn, torch.nn.functional as F

def fourier(x, n=16):
    f = 2 ** torch.arange(n, device=x.device, dtype=torch.float32) * math.pi / 8
    a = x[..., None].float() * f; return torch.cat([a.sin(), a.cos()], -1).flatten(-2)

class Attn(nn.Module):
    def __init__(s, d, h): super().__init__(); s.h = h; s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)
    def forward(s, x):
        B, L, D = x.shape; q, k, v = s.qkv(x).view(B, L, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        return s.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, D))

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.n = nn.ModuleList([nn.LayerNorm(d, elementwise_affine=False) for _ in range(3)])
        s.sa, s.ta = Attn(d, h), Attn(d, h); s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate='tanh'), nn.Linear(4 * d, d))
        s.tab = nn.Parameter(torch.zeros(6, d))
    def forward(s, x, mod):                                           # x: B,T,P,D   mod: B,T,6,D
        B, T, P, D = x.shape; m = (mod + s.tab)[:, :, :, None]        # B,T,6,1,D
        y = s.n[0](x) * (1 + m[:, :, 0]) + m[:, :, 1]; x = x + s.sa(y.reshape(B * T, P, D)).view(B, T, P, D)
        y = s.n[1](x) * (1 + m[:, :, 2]) + m[:, :, 3]; x = x + s.ta(y.transpose(1, 2).reshape(B * P, T, D)).view(B, P, T, D).transpose(1, 2)
        y = s.n[2](x) * (1 + m[:, :, 4]) + m[:, :, 5]; return x + s.mlp(y)

class SectionModel(nn.Module):
    def __init__(s, n=256, patch=8, d=384, depth=12, heads=6, n_seg=4, n_c=10):
        super().__init__(); s.n, s.p, s.d = n, patch, d; g = n // patch
        s.inp = nn.Linear(2 * patch * patch, d); s.pos = nn.Parameter(torch.randn(1, 1, g * g, d) * 0.02)
        s.seg = nn.Embedding(n_seg, d); s.cond = nn.Sequential(nn.Linear((n_c + 1) * 32, d), nn.SiLU(), nn.Linear(d, d))
        s.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d)); s.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        s.out_n = nn.LayerNorm(d, elementwise_affine=False); s.out_m = nn.Linear(d, 2 * d); s.out = nn.Linear(d, patch * patch)
    def patches(s, x):                                                # B,T,C,H,W -> B,T,P,C*p*p
        B, T, C, H, W = x.shape; p = s.p
        return x.view(B, T, C, H // p, p, W // p, p).permute(0, 1, 3, 5, 2, 4, 6).reshape(B, T, (H // p) * (W // p), C * p * p)
    def forward(s, z, mask, t, c, seg):
        """z: B,T,H,W noisy sections; mask: B,T,H,W body outline; t: B,T in [0,1] (1 = clean); c: B,T,n_c; seg: B,T. Returns the clean sections."""
        B, T, H, W = z.shape; e = s.cond(fourier(torch.cat([t[..., None], c], -1))) + s.seg(seg)       # B,T,D
        x = s.inp(s.patches(torch.stack([z, mask], 2))) + s.pos + e[:, :, None]
        mod = s.mod(e).view(B, T, 6, s.d)
        for b in s.blocks: x = b(x, mod)
        a, b_ = s.out_m(e).chunk(2, -1); x = s.out(s.out_n(x) * (1 + a[:, :, None]) + b_[:, :, None]); p = s.p
        return x.view(B, T, H // p, W // p, p, p).permute(0, 1, 2, 4, 3, 5).reshape(B, T, H, W)

def noise_levels(B, T, device):
    """Per-section time in [0,1] (1 = clean). A third of windows all noisy, a third with clean ends, a third with random clean sections."""
    t = torch.sigmoid(torch.randn(B, T, device=device)); kind = torch.randint(0, 3, (B,), device=device)
    clean = torch.zeros(B, T, dtype=torch.bool, device=device)
    clean[kind == 1, 0] = True; clean[kind == 1, -1] = True
    r = (torch.rand(B, T, device=device) < torch.rand(B, 1, device=device)) & (kind == 2)[:, None]; r[:, 0] &= ~r.all(1); clean |= r
    return torch.where(clean, torch.ones_like(t), t), clean

def loss_fn(model, x, mask, c, seg):
    B, T = x.shape[:2]; t, clean = noise_levels(B, T, x.device); e = torch.randn_like(x); tt = t[..., None, None]
    z = tt * x + (1 - tt) * e; xp = model(z, mask, t, c, seg).float()
    v, vp = x - e, (xp - z) / (1 - tt).clamp(min=0.05)
    w = (~clean).float()[..., None, None]; return ((vp - v) ** 2 * w).sum() / (w.sum() * x.shape[-1] * x.shape[-2]).clamp(min=1)

@torch.no_grad()
def sample(model, x, known, mask, c, seg, steps=50, gen=None):
    """Fill the sections where known is False. x: B,T,H,W (known ones filled). Euler steps from noise to picture."""
    z = torch.where(known[..., None, None], x, torch.randn(x.shape, device=x.device, generator=gen)); ts = torch.linspace(0, 1, steps + 1, device=x.device)
    for i in range(steps):
        t = torch.where(known, torch.ones_like(known, dtype=torch.float32), ts[i].expand_as(known).float())
        with torch.autocast(x.device.type, dtype=torch.bfloat16 if x.device.type == 'cuda' else torch.float32, enabled=x.device.type == 'cuda'):
            xp = model(z, mask, t, c, seg).float()
        v = (xp - z) / (1 - ts[i]).clamp(min=0.05); z = torch.where(known[..., None, None], x, z + (ts[i + 1] - ts[i]) * v)
    return torch.where(mask > 0, z, -torch.ones_like(z))
