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
    def __init__(s, n_targets, n_leaves, C=8, P=8, d=256, depth=8, heads=8, K=32):
        super().__init__(); s.NT, s.NL, s.C, s.P, s.K = n_targets, n_leaves, C, P, K; s.kl = torch.zeros(())
        s.emb = nn.Embedding(n_targets + 1, 16)                                            # last = unknown
        s.patch = nn.Conv3d(16, d, P, stride=P)
        s.enc = nn.ModuleList([Block(d, heads) for _ in range(depth)]); s.en = nn.LayerNorm(d); s.to_lat = nn.Linear(d, 2 * C)
        s.from_lat = nn.Linear(C, d); s.dec = nn.ModuleList([Block(d, heads) for _ in range(depth)]); s.dn = nn.LayerNorm(d)
        s.shuffle = nn.Linear(d, K * P ** 3); s.refine = nn.Conv3d(K, K, 3, padding=1); s.head = nn.Conv3d(K, n_leaves, 1)   # refine in K channels, then leaves (a 3^3 conv over all leaves cost 0.5 TFLOP per 64^3 crop)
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
        return s.head(F_.gelu(y + s.refine(y)))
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
    F = 8; G = [n // F for n in nodes.shape]; code = torch.zeros((ae.C, *G)); pred = None if codes_only else np.zeros(nodes.shape, np.int16)
    for i in range(0, G[0], tile):
        for j in range(0, G[1], tile):
            for k in range(0, G[2], tile):
                sl = (slice(i * F, min(i + tile, G[0]) * F), slice(j * F, min(j + tile, G[1]) * F), slice(k * F, min(k + tile, G[2]) * F))
                x = to_input(torch.tensor(nodes[sl].astype(np.int64), device=dev)[None], none, n_targets)
                with torch.autocast('cuda', dtype=amp, enabled=dev == 'cuda'):
                    z = ae.encode(x); code[:, i:i + z.shape[2], j:j + z.shape[3], k:k + z.shape[4]] = z[0].float().cpu()
                    if pred is not None: pred[sl] = ae.decode(z).argmax(1)[0].cpu().numpy()
    return code, pred

@torch.no_grad()
def decode_grid(ae, code, tile=8, dev='cuda', amp=torch.bfloat16):
    """codes (C, gx, gy, gz) -> predicted leaf per voxel, in tiles"""
    F = 8; G = code.shape[1:]; pred = np.zeros([g * F for g in G], np.int16)
    for i in range(0, G[0], tile):
        for j in range(0, G[1], tile):
            for k in range(0, G[2], tile):
                z = code[:, i:i + tile, j:j + tile, k:k + tile][None].to(dev)
                with torch.autocast('cuda', dtype=amp, enabled=dev == 'cuda'):
                    pred[i * F:(i + z.shape[2]) * F, j * F:(j + z.shape[3]) * F, k * F:(k + z.shape[4]) * F] = ae.decode(z).argmax(1)[0].cpu().numpy()
    return pred
