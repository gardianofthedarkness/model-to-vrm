"""T0/T1 of plan v8 14.20: the body autoencoder, tvae.py's patch transformer with the label tree's targets.

Input: per voxel a target id from the body cache (body_cache.py: a leaf, a group node, outside, or a partial-label set;
NONE = unknown), embedded (unknown has its own embedding, so the encoder sees "not known here"). Tokens are 16 mm cells
(8^3 voxels at 2 mm), C latent numbers each (KL term as tvae). Output: logits over the leaves only. Loss: each voxel's
target allows a set of leaves (one leaf for a named structure); the loss is -log of the probability the model puts on
that set (plain cross-entropy for a leaf target), so a group voxel ("one of these muscles") is never charged for
choosing among its members. Unknown voxels carry no loss. Node labels as their own classes is the alternative T1 asks
about; this file is the leaf-set form.
Helpers: crops of a cached scan, the set loss, and per-leaf Dice / accuracy for the gate of each stage."""
import os, sys, json, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F_
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tvae import Block

class BodyAE(nn.Module):
    def __init__(s, n_targets, n_leaves, C=8, P=8, d=256, depth=8, heads=8, K=32, curve=False, nref=1):
        super().__init__(); s.NT, s.NL, s.C, s.P, s.K = n_targets, n_leaves, C, P, K; s.kl = torch.zeros(()); s.medial = None
        s.emb = nn.Embedding(n_targets + 1, 16)                                            # last = unknown
        s.patch = nn.Conv3d(16, d, P, stride=P)
        s.enc = nn.ModuleList([Block(d, heads) for _ in range(depth)]); s.en = nn.LayerNorm(d); s.to_lat = nn.Linear(d, 2 * C)
        s.from_lat = nn.Linear(C, d); s.dec = nn.ModuleList([Block(d, heads) for _ in range(depth)]); s.dn = nn.LayerNorm(d)
        s.shuffle = nn.Linear(d, K * P ** 3); s.refine = nn.Conv3d(K, K, 3, padding=1); s.head = nn.Conv3d(K, n_leaves, 1)
        s.refine_more = nn.ModuleList([nn.Sequential(nn.Conv3d(K, K, 3, padding=1), nn.GELU(), nn.Conv3d(K, K, 3, padding=1)) for _ in range(nref - 1)])   # deeper 2 mm refiner (arm flag f)
        s.curve_head = nn.Conv3d(K, 1, 1) if curve else None                              # medial field: 1 on a structure's centre line, 0 at its wall   # refine in K channels, then leaves (a 3^3 conv over all leaves cost 0.5 TFLOP per 64^3 crop)
    def _lat(s, x):
        h = s.patch(s.emb(x).permute(0, 4, 1, 2, 3)); g = tuple(h.shape[2:]); h = h.flatten(2).transpose(1, 2)
        for b in s.enc: h = b(h, g)
        mu, lv = s.to_lat(s.en(h)).chunk(2, -1); return mu, lv.clamp(-30, 20), g
    def encode(s, x):
        mu, lv, g = s._lat(x); return mu.transpose(1, 2).reshape(mu.shape[0], s.C, *g)
    def decode(s, z):
        B = z.shape[0]; g = tuple(z.shape[2:]); h = s.from_lat(z.flatten(2).transpose(1, 2))
        for b in s.dec: h = b(h, g)
        P = s.P; y = s.shuffle(s.dn(h)).view(B, *g, s.K, P, P, P).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(B, s.K, g[0] * P, g[1] * P, g[2] * P)
        f = F_.gelu(y + s.refine(y))
        for r in s.refine_more: f = F_.gelu(f + r(f))
        if s.curve_head is not None: s.medial = s.curve_head(f)[:, 0]
        return s.head(f)
    def forward(s, x):
        mu, lv, g = s._lat(x)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp() if s.training else mu
        s.kl = 0.5 * (mu.float() ** 2 + lv.float().exp() - 1 - lv.float()).sum(-1).mean()
        return s.decode(z.transpose(1, 2).reshape(z.shape[0], s.C, *g))

def set_loss(logits, tgt, U, none):
    """mean over known voxels of -log P(target's leaf set). logits (B, NL, X, Y, Z); tgt (B, X, Y, Z) int64 target ids;
    U (n_targets, NL) bool, the leaves each target allows"""
    m = tgt != none
    if not m.any(): return logits.sum() * 0
    lp = F_.log_softmax(logits.float(), 1).permute(0, 2, 3, 4, 1)[m]                   # (n, NL)
    allow = U[tgt[m]]
    return -torch.logsumexp(lp.masked_fill(~allow, -1e4), -1).mean()

def node_loss(logits, tgt, none):
    """the T1 alternative: every target id (leaf, group node, outside, partial-label set) is its own class, plain
    cross-entropy. logits (B, NT, X, Y, Z)"""
    return F_.cross_entropy(logits.float(), torch.where(tgt == none, torch.full_like(tgt, -100), tgt), ignore_index=-100)

def scores_any(pred, tgt, Uout, U, leaf_of_out, leaf_of_target, nl, none):
    """scores for either form. pred: output class per voxel; Uout (n_out, NL): leaves each output class stands for
    (identity for leaf outputs; a group or set output stands for all its leaves). A voxel counts as right for the set
    accuracy when everything the output names lies inside what the target allows; Dice compares leaves only (a group
    output names no single leaf, so it is a miss there)"""
    m = tgt != none; t = tgt[m]; p = pred[m]
    setok = ~(Uout[p] & ~U[t]).any(-1)
    lt = leaf_of_target[t]; lp = leaf_of_out[p]; isl = lt >= 0
    cm = np.bincount(lt[isl] * (nl + 1) + np.where(lp[isl] >= 0, lp[isl], nl), minlength=nl * (nl + 1)).reshape(nl, nl + 1)
    tp = np.diag(cm[:, :nl]); dice = {int(k): float(2 * tp[k] / (cm[k].sum() + cm[:, k].sum())) for k in np.flatnonzero(cm.sum(1) >= 10)}
    return dict(set_acc=float(setok.mean()) if len(t) else None, leaf_acc=float((lp[isl] == lt[isl]).mean()) if isl.any() else None, dice=dice,
                group_output_share=float((lp < 0).mean()) if len(p) else None)

def to_input(tgt, none, n_targets):
    return torch.where(tgt == none, torch.full_like(tgt, n_targets), tgt)

def crop(nodes, idx, size, rng, outside, centre=None, extra=None, extra_fill=None):
    """a crop of size^3 tokens around a random body token, or around token `centre` (grid coordinates), padded with
    outside where it leaves the scan; `extra` (same shape as nodes, e.g. the skeleton map) is cropped alike"""
    F = 8; G = np.array(nodes.shape) // F; c = (idx[rng.integers(len(idx))] if centre is None else np.asarray(centre)).astype(int)
    lo = np.clip(c - size // 2, 0, np.maximum(G - size, 0)); out = np.full((size * F,) * 3, outside, np.uint16)
    sl = tuple(slice(a * F, min((a + size) * F, n)) for a, n in zip(lo, nodes.shape)); part = nodes[sl]
    out[tuple(slice(0, n) for n in part.shape)] = part
    if extra is None: return out
    ex = np.full((size * F,) * 3, extra_fill, extra.dtype); ex[tuple(slice(0, n) for n in part.shape)] = extra[sl]; return out, ex

def leaf_tokens(nodes, lot, none, n_leaves):
    """for leaf-balanced crops: (token grid coordinates, leaf) for every token holding at least one voxel of the leaf"""
    F = 8; G = np.array(nodes.shape) // F; n = nodes[:G[0] * F, :G[1] * F, :G[2] * F]
    tl = np.where(n != none, lot[np.minimum(n, len(lot) - 1).astype(np.int64)], -1)
    tok = (np.arange(G[0])[:, None, None] * G[1] + np.arange(G[1])[None, :, None]) * G[2] + np.arange(G[2])[None, None, :]
    tok = np.broadcast_to(tok[:, None, :, None, :, None], (G[0], F, G[1], F, G[2], F)).reshape(tl.shape)
    m = tl >= 0; u = np.unique(tok[m].astype(np.int64) * n_leaves + tl[m])
    t, l = u // n_leaves, u % n_leaves
    return np.stack([t // (G[1] * G[2]), (t // G[2]) % G[1], t % G[2]], 1).astype(np.int16), l.astype(np.int16)

def skel_recall_loss(logits, skel, none):
    """Skeleton Recall loss (Kirchhoff et al. 2024): for every leaf with skeleton voxels in the batch, 1 - (soft recall of
    its tubed skeleton), averaged over those leaves. logits (B, NL, X, Y, Z) over leaves; skel (B, X, Y, Z) leaf index on
    skeleton voxels, `none` elsewhere"""
    m = skel != none
    if not m.any(): return logits.sum() * 0
    p = torch.softmax(logits.movedim(1, -1)[m].float(), -1)                              # (n, NL), skeleton voxels only
    k = skel[m].long(); pk = p.gather(1, k[:, None])[:, 0]
    nl = logits.shape[1]; hit = torch.zeros(nl, device=p.device).index_add_(0, k, pk); cnt = torch.zeros(nl, device=p.device).index_add_(0, k, torch.ones_like(pk))
    used = cnt > 0; return 1 - (hit[used] / cnt[used]).mean()

class SoftSkeletonize(nn.Module):
    """soft skeleton by iterated min/max pooling, from clDice (Shit et al., CVPR 2021; github.com/jocpae/clDice, MIT),
    3D branch only; num_iter as clDice's loss uses it (10)"""
    def __init__(s, num_iter=10): super().__init__(); s.num_iter = num_iter
    def erode(s, x):
        return torch.min(torch.min(-F_.max_pool3d(-x, (3, 1, 1), 1, (1, 0, 0)), -F_.max_pool3d(-x, (1, 3, 1), 1, (0, 1, 0))), -F_.max_pool3d(-x, (1, 1, 3), 1, (0, 0, 1)))
    def dilate(s, x): return F_.max_pool3d(x, 3, 1, 1)
    def open(s, x): return s.dilate(s.erode(x))
    def forward(s, x):
        sk = F_.relu(x - s.open(x))
        for _ in range(s.num_iter):
            x = s.erode(x); d = F_.relu(x - s.open(x)); sk = sk + F_.relu(d - sk * d)
        return sk

_SKEL = SoftSkeletonize()
def cldice_loss(logits, leaf_tgt, skel, none, smooth=1.0, drawn=None):
    """clDice (Shit et al. 2021) per leaf, for the leaves with a truth skeleton in the batch (body_skel_v1: leaves that
    are one piece in the scan): topology precision = share of the predicted soft skeleton inside the true leaf, topology
    sensitivity = share of the true skeleton covered by the predicted probability; loss 1 - their harmonic mean,
    averaged over leaves. Penalises splits (sensitivity) and stray/hollow shapes (precision) together. smooth as in
    clDice. logits (B, NL, X, Y, Z); leaf_tgt (B, X, Y, Z) leaf index or -1 (group / unknown / other); skel as in
    skel_recall_loss"""
    if drawn is not None:                                                                 # leaf-balanced crops: only the leaf each crop was drawn
        k = torch.as_tensor(drawn, device=logits.device)                                  # for (all leaves at once ran an A100 out of memory)
        st = (skel.long() == k[:, None, None, None]).float()[:, None]; ok = st.sum((1, 2, 3, 4)) > 0
        if not ok.any(): return logits.sum() * 0
        p = torch.stack([torch.softmax(logits[i].float(), 0)[j] for i, j in enumerate(drawn)])[:, None]
        t = (leaf_tgt == k[:, None, None, None]).float()[:, None]; sp = _SKEL(p); known = (leaf_tgt >= 0)[:, None].float()
        tprec = ((sp * t).sum((1, 2, 3, 4)) + smooth) / ((sp * known).sum((1, 2, 3, 4)) + smooth)
        tsens = ((st * p).sum((1, 2, 3, 4)) + smooth) / (st.sum((1, 2, 3, 4)) + smooth)
        return (1 - 2 * tprec * tsens / (tprec + tsens))[ok].mean()
    m = skel != none
    if not m.any(): return logits.sum() * 0
    L = torch.unique(skel[m].long())
    p = torch.softmax(logits.float(), 1)[:, L]                                           # (B, nL, X, Y, Z)
    t = (leaf_tgt[:, None] == L[None, :, None, None, None]).float(); st = (skel.long()[:, None] == L[None, :, None, None, None]).float()
    sp = _SKEL(p)
    known = (leaf_tgt >= 0)[:, None].float()                                              # predicted skeleton charged only where the truth is a named leaf
    tprec = ((sp * t).sum((0, 2, 3, 4)) + smooth) / ((sp * known).sum((0, 2, 3, 4)) + smooth)
    tsens = ((st * p).sum((0, 2, 3, 4)) + smooth) / (st.sum((0, 2, 3, 4)) + smooth)
    return (1 - 2 * tprec * tsens / (tprec + tsens)).mean()

def medial_target(leaf_crop):
    """curve head target for one crop (numpy): per leaf voxel its distance to the leaf's wall over the largest such
    distance of that leaf in the crop (1 on the centre line, ~0 at the wall); NaN where no leaf (no loss)"""
    import edt
    from scipy import ndimage as ndi
    lab = (leaf_crop + 1).astype(np.uint32); d = edt.edt(lab, black_border=False).astype(np.float32)
    ids = np.unique(lab[lab > 0]); out = np.full(lab.shape, np.nan, np.float32)
    if len(ids):
        mx = np.zeros(int(lab.max()) + 1, np.float32); mx[ids] = ndi.maximum(d, lab, ids); m = lab > 0; out[m] = d[m] / np.maximum(mx[lab[m]], 1e-6)
    return out

def scores(pred_leaf, tgt, U, leaf_of_target, nl, none):
    """voxel accuracy on leaf targets, set accuracy on all known voxels, per-leaf Dice (leaf targets only)"""
    m = tgt != none; t = tgt[m]; p = pred_leaf[m]
    setok = U[t, p]; lt = leaf_of_target[t]; isl = lt >= 0
    cm = np.bincount(lt[isl] * nl + p[isl], minlength=nl * nl).reshape(nl, nl)
    tp = np.diag(cm); dice = {int(k): float(2 * tp[k] / (cm[k].sum() + cm[:, k].sum())) for k in np.flatnonzero(cm.sum(1) >= 10)}
    return dict(set_acc=float(setok.mean()) if len(t) else None, leaf_acc=float((p[isl] == lt[isl]).mean()) if isl.any() else None, dice=dice, cm_rows=cm.sum(1))

@torch.no_grad()
def reconstruct(ae, nodes, n_targets, none, tile=8, dev='cuda', amp=torch.bfloat16, codes_only=False):
    """whole scan through the autoencoder in tiles of tile^3 tokens (no overlap: 3D rotary positions are relative);
    returns codes (C, gx, gy, gz) and, unless codes_only, the predicted leaf per voxel"""
    F = 8; G = [n // F for n in nodes.shape]; q = F // ae.P; code = torch.zeros((ae.C, *[g * q for g in G])); pred = None if codes_only else np.zeros(nodes.shape, np.int16)
    for i in range(0, G[0], tile):
        for j in range(0, G[1], tile):
            for k in range(0, G[2], tile):
                sl = (slice(i * F, min(i + tile, G[0]) * F), slice(j * F, min(j + tile, G[1]) * F), slice(k * F, min(k + tile, G[2]) * F))
                x = to_input(torch.tensor(nodes[sl].astype(np.int64), device=dev)[None], none, n_targets)
                with torch.autocast('cuda', dtype=amp, enabled=dev == 'cuda'):
                    z = ae.encode(x); code[:, i * q:i * q + z.shape[2], j * q:j * q + z.shape[3], k * q:k * q + z.shape[4]] = z[0].float().cpu()
                    if pred is not None: pred[sl] = ae.decode(z).argmax(1)[0].cpu().numpy()
    return code, pred

@torch.no_grad()
def token_features(ae, nodes, idx, n_targets, none, tile=8, dev='cuda', amp=torch.bfloat16):
    """the encoder's last hidden features (after its final norm, before the latent) for a whole scan, tiled as
    reconstruct, averaged over each 16 mm token's 8 mm cells: (N, d) float16 in the order of idx. The alignment
    target of the generator (REPA: a middle layer of the generator is trained to predict these from noisy input)."""
    F = 8; G = [n // F for n in nodes.shape]; q = F // ae.P; feat = torch.zeros((ae.en.normalized_shape[0], *[g * q for g in G]), dtype=torch.float16)
    for i in range(0, G[0], tile):
        for j in range(0, G[1], tile):
            for k in range(0, G[2], tile):
                sl = (slice(i * F, min(i + tile, G[0]) * F), slice(j * F, min(j + tile, G[1]) * F), slice(k * F, min(k + tile, G[2]) * F))
                x = to_input(torch.tensor(nodes[sl].astype(np.int64), device=dev)[None], none, n_targets)
                with torch.autocast('cuda', dtype=amp, enabled=dev == 'cuda'):
                    h = ae.patch(ae.emb(x).permute(0, 4, 1, 2, 3)); g = tuple(h.shape[2:]); h = h.flatten(2).transpose(1, 2)
                    for b in ae.enc: h = b(h, g)
                    h = ae.en(h)
                feat[:, i * q:i * q + g[0], j * q:j * q + g[1], k * q:k * q + g[2]] = h[0].transpose(0, 1).reshape(-1, *g).half().cpu()
    ii = torch.tensor(np.asarray(idx, np.int64) * q); o = torch.arange(q)
    a = ii[:, 0, None, None, None] + o[:, None, None]; b_ = ii[:, 1, None, None, None] + o[None, :, None]; c = ii[:, 2, None, None, None] + o[None, None, :]
    return feat[:, a, b_, c].float().mean((2, 3, 4)).T.half().numpy()

@torch.no_grad()
def decode_grid(ae, code, tile=8, dev='cuda', amp=torch.bfloat16):
    """codes (C, gx, gy, gz) -> predicted leaf per voxel, in tiles"""
    F = ae.P; G = code.shape[1:]; tile = tile * (8 // F); pred = np.zeros([g * F for g in G], np.int16)        # tile: in 16 mm cache tokens
    for i in range(0, G[0], tile):
        for j in range(0, G[1], tile):
            for k in range(0, G[2], tile):
                z = code[:, i:i + tile, j:j + tile, k:k + tile][None].to(dev)
                with torch.autocast('cuda', dtype=amp, enabled=dev == 'cuda'):
                    pred[i * F:(i + z.shape[2]) * F, j * F:(j + z.shape[3]) * F, k * F:(k + z.shape[4]) * F] = ae.decode(z).argmax(1)[0].cpu().numpy()
    return pred
