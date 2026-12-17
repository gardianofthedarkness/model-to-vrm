"""MARROW 3.0 generator over views (cross-sections and lengthwise cuts): JiT recipe on raw pixel patches.
Each block: attention inside a view (rotary over rows and columns), then attention over all patches of all views of
the window, where every patch is placed by its true position and orientation in the body:
  - rotary over the patch centre's three coordinates (mm, in the window's first view's frame), wavelengths from two
    patches to the body's length scale;
  - relative pose groups (as m3_model.pose_mix) with the patch's own frame.
So a cross-section and a lengthwise cut meet where they really cross. Per-view noise levels as before."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from m3_model import RMSNorm, SwiGLU, rotate, pose_mix, fourier, FRAME_UNITS, T_MEAN, T_STD, T_EPS
WAVES = (32., 64., 128., 256., 512., 1024.)                           # mm: two 16 mm patches up to about a leg

class Attn(nn.Module):
    def __init__(s, d, h): super().__init__(); s.h = h; s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d); s.qn, s.kn = RMSNorm(d // h), RMSNorm(d // h)
    def forward(s, x, ang, pose=None):
        B, L, D = x.shape; q, k, v = s.qkv(x).view(B, L, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4); q, k = s.qn(q), s.kn(k); n = 2 * ang.shape[-1]
        qr, kr = rotate(q[..., :n], ang), rotate(k[..., :n], ang)
        if pose is not None:
            m = 4 * pose[0].shape[2]; qp, kp = pose_mix(q[..., n:n + m], k[..., n:n + m], *pose); qr, kr = torch.cat([qr, qp, q[..., n + m:]], -1), torch.cat([kr, kp, k[..., n + m:]], -1)
        return s.o(F.scaled_dot_product_attention(qr, kr, v).transpose(1, 2).reshape(B, L, D))

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.n = nn.ModuleList([RMSNorm(d, False) for _ in range(3)]); s.sa, s.ga, s.mlp = Attn(d, h), Attn(d, h), SwiGLU(d)
        s.mod = nn.Linear(d, 9 * d); nn.init.zeros_(s.mod.weight); nn.init.zeros_(s.mod.bias)
    def forward(s, x, e, ang_s, ang_g, pose):                         # x: B,V,P,D
        B, V, P, D = x.shape; m = s.mod(e).view(B, V, 1, 9, D)
        y = s.n[0](x) * (1 + m[..., 0, :]) + m[..., 1, :]; x = x + m[..., 2, :] * s.sa(y.reshape(B * V, P, D), ang_s).view(B, V, P, D)
        y = s.n[1](x) * (1 + m[..., 3, :]) + m[..., 4, :]; x = x + m[..., 5, :] * s.ga(y.reshape(B, V * P, D), ang_g, pose).view(B, V, P, D)
        y = s.n[2](x) * (1 + m[..., 6, :]) + m[..., 7, :]; return x + m[..., 8, :] * s.mlp(y)

class Detail(nn.Module):
    """Per-pixel detail head (after DeCo / PixelDiT): the trunk works on 16 mm patches, so this small attention-free
    stack works on single pixels of the noisy picture, steered pixel by pixel by the trunk's patch features, and adds
    its output to the patch prediction. 3x3 convolutions, so it also sees across patch seams. Starts as zero."""
    def __init__(s, d, patch, w, depth=3):
        super().__init__(); s.p, s.w = patch, w; s.inp = nn.Conv2d(2, w, 3, padding=1); s.place = nn.Parameter(torch.zeros(1, w, patch, patch))
        s.mod = nn.ModuleList([nn.Linear(d, 2 * w) for _ in range(depth)]); s.conv = nn.ModuleList([nn.Sequential(nn.Conv2d(w, w, 3, padding=1, groups=w), nn.Conv2d(w, 2 * w, 1), nn.SiLU(), nn.Conv2d(2 * w, w, 1)) for _ in range(depth)])
        s.out = nn.Conv2d(w, 1, 3, padding=1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, z, mask, f):                                       # z, mask: N,H,W; f: N,P,d trunk features
        N, H, W = z.shape; g = H // s.p; h = s.inp(torch.stack([z, mask], 1)) + s.place.repeat(1, 1, g, g)
        for m, c in zip(s.mod, s.conv):
            ab = m(f).view(N, g, g, 2 * s.w).permute(0, 3, 1, 2)
            def step(h, ab, c=c):
                a, b = ab.repeat_interleave(s.p, 2).repeat_interleave(s.p, 3).chunk(2, 1); return h + c(F.group_norm(h, 1) * (1 + a) + b)
            h = checkpoint(step, h, ab, use_reentrant=False) if s.training else step(h, ab)       # full-resolution activations are recomputed on the way back to save memory
        return s.out(h)[:, 0]

class ViewModel(nn.Module):
    def __init__(s, n=256, patch=16, d=384, depth=12, heads=6, n_seg=4, n_c=8, bottleneck=128, detail=0, edge=False):
        super().__init__(); s.n, s.p, s.d, s.h = n, patch, d, heads; g = n // patch; s.g = g; hd = d // heads
        s.inp = nn.Sequential(nn.Linear(2 * patch * patch, bottleneck, bias=False), nn.Linear(bottleneck, d))
        s.seg, s.kind = nn.Embedding(n_seg, d), nn.Embedding(3, d); s.cond = nn.Sequential(nn.Linear((n_c + 1) * 32, d), nn.SiLU(), nn.Linear(d, d))
        s.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)]); s.detail = Detail(d, patch, detail) if detail else None; s.edge = edge
        s.out_n = RMSNorm(d, False); s.out_m = nn.Linear(d, 2 * d); s.out = nn.Linear(d, patch * patch)
        for l in (s.out_m, s.out): nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
        fr = 1.0 / (10000 ** (torch.arange(hd // 4, dtype=torch.float32) / (hd // 4)))
        r, c = torch.meshgrid(torch.arange(g, dtype=torch.float32), torch.arange(g, dtype=torch.float32), indexing='ij')
        s.register_buffer('ang_s', torch.cat([r.reshape(-1, 1) * fr, c.reshape(-1, 1) * fr], -1)[None, None], persistent=False)
        off = (torch.arange(g, dtype=torch.float32) + 0.5) * patch - n / 2                           # patch centres in pixels from the picture's centre
        s.register_buffer('pu', off[None, :].expand(g, g).reshape(-1), persistent=False); s.register_buffer('pv', off[:, None].expand(g, g).reshape(-1), persistent=False)
        s.register_buffer('waves', torch.tensor(WAVES), persistent=False); s.register_buffer('units', torch.tensor(FRAME_UNITS) * n, persistent=False)
    def patches(s, x):
        B, T, C, H, W = x.shape; p = s.p
        return x.view(B, T, C, H // p, p, W // p, p).permute(0, 1, 3, 5, 2, 4, 6).reshape(B, T, (H // p) * (W // p), C * p * p)
    def geometry(s, pose, px):
        """pose: B,V,4,4 (mm); px: B,V,2. Returns the rotary angles and the pose matrices of every patch: B,1,V*P,18 and (B,V*P,G,4,4) x2."""
        B, V = px.shape[:2]; P = s.pu.numel(); pose = pose.float()
        cen = pose[:, :, None, :3, 3] + (s.pu[None, None, :, None] * px[:, :, None, None, 0]) * pose[:, :, None, :3, 0] + (s.pv[None, None, :, None] * px[:, :, None, None, 1]) * pose[:, :, None, :3, 1]
        ang = (2 * math.pi * cen[..., None] / s.waves).reshape(B, 1, V * P, -1)                       # B,V,P,3,6 -> 18 pairs
        A = pose[:, :, None, None].repeat(1, 1, P, len(s.units), 1, 1); A[..., :3, 3] = cen[:, :, :, None, :] / s.units[:, None]
        A = A.reshape(B, V * P, len(s.units), 4, 4); return ang, (A, torch.linalg.inv(A))
    def forward(s, z, mask, t, c, seg, kind, pose, px):
        """z, mask: B,V,H,W; t: B,V (1 = clean); c: B,V,n_c; seg, kind: B,V; pose: B,V,4,4; px: B,V,2. Returns the clean views."""
        B, V, H, W = z.shape; e = s.cond(fourier(torch.cat([t[..., None], c], -1))) + s.seg(seg) + s.kind(kind)
        x = s.inp(s.patches(torch.stack([z, mask], 2))) + e[:, :, None]; ang_g, pm = s.geometry(pose, px)
        for b in s.blocks: x = b(x, e, s.ang_s, ang_g, pm)
        a, b_ = s.out_m(e).chunk(2, -1); f = s.out_n(x) * (1 + a[:, :, None]) + b_[:, :, None]; x = s.out(f); p = s.p
        x = x.view(B, V, H // p, W // p, p, p).permute(0, 1, 2, 4, 3, 5).reshape(B, V, H, W)
        return x if s.detail is None else x + s.detail(z.reshape(B * V, H, W), mask.reshape(B * V, H, W), f.reshape(B * V, -1, s.d)).view(B, V, H, W)

def noise_levels(given, device):
    """Per-view time (1 = clean). Views marked given are clean; of the rest a third of windows all noisy, a third first and last clean, a third random clean."""
    B, T = given.shape; t = torch.sigmoid(torch.randn(B, T, device=device) * T_STD + T_MEAN); kind = torch.randint(0, 3, (B,), device=device); clean = given.clone()
    free = ~given; first = free.float().argmax(1); last = T - 1 - free.flip(1).float().argmax(1); rows = torch.arange(B, device=device)
    e = kind == 1; clean[rows[e], first[e]] = True; clean[rows[e], last[e]] = True
    r = (torch.rand(B, T, device=device) < torch.rand(B, 1, device=device)) & (kind == 2)[:, None]; clean |= r
    allc = clean.all(1); mid = (first + last) // 2; clean[rows[allc], mid[allc]] = given[rows[allc], mid[allc]]          # keep something to generate
    return torch.where(clean, torch.ones_like(t), t), clean

def loss_fn(model, b, per_view=False, gen=None):
    x = b['x']; t, clean = noise_levels(b['given'], x.device); e = torch.randn(x.shape, device=x.device, generator=gen) if gen is not None else torch.randn_like(x); tt = t[..., None, None]
    z = tt * x + (1 - tt) * e; xp = model(z, b['mask'], t, b['c'], b['seg'], b['kind'], b['pose'], b['px']).float()
    den = (1 - tt).clamp(min=T_EPS); err = (xp - x) / den; l = (err ** 2).mean((-1, -2))
    if getattr(model, 'edge', False):                                 # the same loss on the error's differences between neighbouring pixels: blended borders cost extra
        l = l + ((err[..., 1:, :] - err[..., :-1, :]) ** 2).mean((-1, -2)) + ((err[..., :, 1:] - err[..., :, :-1]) ** 2).mean((-1, -2))
    use = ~clean & ~b['dup']
    if per_view: return l, use
    return (l * use).sum() / use.sum().clamp(min=1)

@torch.no_grad()
def sample(model, b, known, steps=50, gen=None):
    """Fill the views where known is False. b holds x (known ones filled), mask, c, seg, kind, pose, px."""
    x = b['x']; z = torch.where(known[..., None, None], x, torch.randn(x.shape, device=x.device, generator=gen)); ts = torch.linspace(0, 1, steps + 1, device=x.device)
    for i in range(steps):
        t = torch.where(known, torch.ones_like(known, dtype=torch.float32), ts[i].expand_as(known).float())
        with torch.autocast(x.device.type, dtype=torch.bfloat16 if x.device.type == 'cuda' else torch.float32, enabled=x.device.type == 'cuda'):
            xp = model(z, b['mask'], t, b['c'], b['seg'], b['kind'], b['pose'], b['px']).float()
        v = (xp - z) / (1 - ts[i]).clamp(min=T_EPS) if i < steps - 1 else (xp - z) / (ts[i + 1] - ts[i])
        z = torch.where(known[..., None, None], x, z + (ts[i + 1] - ts[i]) * v)
    return torch.where(b['mask'] > 0, z, -torch.ones_like(z))
