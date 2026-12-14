# /// script
# dependencies = ["huggingface_hub>=1.0", "hf_xet", "numpy", "torch"]
# ///
"""G2/G3 of docs/plan-generator-scaling.md: generator scaling and design arms on the full body autoencoder's codes
(codes_t2/ from t3_encode_job.py: 64 values per 16 mm token = the 2x2x2 8 mm codes).

Arm "<size>[:flags]": size 30m (d 512 x 10), 100m (d 768 x 14), 300m (d 1024 x 24); flags
  f = label filter (E6): tokens holding an E3-flagged muscle label carry no loss
  w = loss-weighted scan sampling (E5): a scan is drawn with probability proportional to its last training loss
  p = without the lower-body-only scans (partial-data gate: other regions must not drop when they are added)
  h<N> = staging (C2b of plan-body-compartments): N% of the windows centred on a random head token of a scan holding a
        head, the rest drawn as usual (replay); with INIT_FROM it fine-tunes an earlier stage
  c<N> = covers (C3): N% of the windows drawn from a covered copy of the scan (COV: c3_prep_job.py), hair and cloth
        over the skin whose target is outside; final scoring also on the validation scans' covered copies (Dice, and
        the share of cover voxels decoded as tissue)
  a = alignment (REPA): a head on a middle layer of the generator is trained to match the frozen autoencoder encoder's
        features of the true body for each token (cosine, weight 0.5 as REPA); implies n
  d = decoded-label loss: the predicted clean codes of two 4x4x4-token crops per window go through the frozen decoder
        and are scored on the true units (the autoencoder's set loss); weight set at the first step so the term starts
        as large as the flow loss; implies n
  b = body coordinates (plan-em-body-coordinates E1): every token's position input is its place in the template body
        (body_coords.py, data/body_template_v1.json) instead of its offset from the window centre; skeleton tokens carry
        their template frame
  m = completion (E2): half the windows are cut across the body's long axis and one side hidden (body_mask.py): no
        shell there, and the outside cells next to the hidden body join the cells to generate, so the model learns
        to continue a body past a cut, extent included; in those windows the visible tokens are clean (t = 1) half the
        time, as when completing. With MASKEVAL=1 every arm also gets the completion test on the validation scans
  r, u, o, j = stage 1 of interior-model-plan-v9, one change each against the plain control:
        u = fine position features at the input (wavelengths from two token steps to the longest training scan)
        r = rotary position on x, y, z in every attention layer, normalised queries and keys (same wavelength range)
        o = one noise level per window on every step (the control gives every token its own level on half the steps)
        L<k> = latent forcing (plan v9 A10): each token also carries its 2 mm voxel labels (sign bits), generated after the
            codes; no decoder in sampling. Half the steps are code steps (detail pure noise, code loss as before), half
            detail steps (detail time uniform, per token on half of them as the codes; codes at time 1 - k/100 * U, so
            L0 = clean codes, L25 = codes up to 25% noised). Detail loss: clean-detail prediction weighted as a
            velocity (Baade et al. 2026, floor 1/3), unknown voxels free; its weight = running code loss / running
            detail loss over the first 500 steps, then fixed. Scoring: the detail is generated from the sampled codes
            (DETAIL_STEPS, 16), and also from the true codes (the decoder's own test); DETAIL_LADDER (e.g. 4,8,16,32)
            scores the true-code detail at several step counts on the first NLAD windows (8)
        j = the network outputs the clean code; the velocity, and so the loss and the sampler, are derived from it.
            Its loss is weighted 1 / max(1 - t, 0.05)^2 by construction, so its loss values are not comparable with
            the other arms'; the sampled scores are
  h = noise-heavy levels (v9 A4): the noise level is drawn in proportion to the control model's measured error of its
        clean guess at that level (v9_checks/ladder.json, named by the env HEAVY), not evenly
  g = skin distances at every token (user, 2026-12-10): each interior token's own 64 pooled signed distances to the
        skin (from the body outline, as the shell features) are concatenated with its noisy code at the input; the
        shell tokens stay. Not with m (a hidden side's distances would show its shell)
  y = depth axis (plan v9 A11, user 2026-12-10; with r): a fourth rotary axis, each token's depth below the skin
        (body_depth.py, from the body outline only; env DEPTH), so attention can compare depths between tokens
  M = mirror axis (plan v9 4h, 2026-12-13; with r and y): a fifth rotary axis, each token's unsigned distance from the
        body's midplane (body_flow.mirror_axis: the outline's own mirror plane, by reflection matching of the skin points), so attention can compare a token
        with its left-right counterpart. Built for rhy windows (not with e, v, q)
  D = direction-aware positions (plan v9 4i, user 2026-12-13; with r): the rotary x, y, z of a token are its offset
        turned into its own bone segment's frame, and every token is given its segment's axes on the grid
        (body_flow.BodyFlow bframe). Built for plain windows (r, h, y)
  Q = D with one body orientation per segment (plan v9 4i, second test): each segment's axes are taken against its
        axes in the template body (body_turn.canon_axes), so a body in the usual pose has one orientation for all its
        tokens and positions do not jump between segments; segments whose frame depends on what the scan shows
        (data/frame_flags_v1.json) take their neighbour's. Same model as D
  T<N> = turned limbs (plan v9 4i; env TURN: the folder from turn_prep_job.py): N% of the windows are drawn from arm
        crops of the training scans turned to random directions outside the held-out cone (body_turn.py); training
        scans whose own arm lies in the cone, and the arm scans held out for the test (index.json: held), are left out. The final evaluation then also samples the validation
        scans' turned arm crops, apart for directions inside the cone (never trained) and outside it
  q = positions in body terms (plan v9 A11): every token's position (input and rotary) is its nearest skin point
        instead of its grid place; skeleton tokens take the nearest token's. Neither y nor q with m, b, c or s; the
        completion test is skipped for them (the hidden side's depth would show its outline)
  s = spread-out generation (v9 A7, body_spread.py): a third of the windows each are plain, anchor passes (the anchor
        blocks of the whole scan) and fill windows (anchors clean, anchors from beyond the window as context); one noise
        level for the generated tokens of every window, no loss on clean tokens. The final evaluation then assembles
        whole validation scans (NWHOLE of them): anchors then fill, the same with true anchors, the same without far
        anchors, windows in chain order (each given what is already generated), and independent windows; Dice, pieces,
        and agreement at window seams against away from them. WHOLE=1 runs the chain and independent assemblies for
        an arm without s. Both also assemble outside in, ring by ring from the shell, each window given the rings
        already made (onion: after an anchor pass, s arms only; onion_plain: without anchors). WHOLE_MODES picks them
  e = whole-body first sketch (plan v9 4c, body_sketch.py): sketch tokens, one per block of SKETCH_B (3: 48 mm) fine
        tokens per side, holding SKETCH_CONTENT (mean: the block's mean code; pca: 64 principal components of its codes),
        with their own input layer, output head and kinds. A third of the windows each: plain; sketch windows (all
        sketch tokens of the scan from noise at one level, with the sketch shell, skeleton and source); fill windows
        (W fine tokens at one level plus every sketch token of the scan noised at its own level s, drawn evenly; loss on
        the fine tokens only). The final evaluation assembles whole validation scans: the sketch alone expanded to fine
        codes (true and generated), sketch then fill at the levels SKETCH_S (default 1,0.9,0.75,0.5; true sketch at 1),
        and independent windows
  l = looped sketch pass (plan v9 A12, LoopMap; with e): the sketch windows run the same layers k times, each pass
        from the input tokens plus a learned zero-started map of the last pass's output; k drawn evenly from 1 to
        LOOP_TRAIN (4) per sketch window, all passes but the last without gradients. Plain and fill windows keep one
        pass. The whole-scan test then generates the sketch at each pass count in LOOP_K (1,2,4,8,16,auto; auto = until
        the change between passes stops shrinking, at most body_flow.LOOP_MAX), alone and then filled at level LOOP_S (1)
  F = full shell in the sketch pass (plan v9 4g; with e): sketch windows get every 16 mm shell token of the scan instead of
        the 48 mm block averages (thinned at random past W, as before)
  G = shell dropout and guidance for the sketch pass (plan v9 4g; with e): GDROP (0.1) of the sketch windows have no shell;
        the whole-scan test generates the sketch at each weight in GUIDE_W (0,0.5,1,2) as v(shell) + w (v(shell) - v(no shell)),
        alone and then filled at level 1, and once with no shell at all (sketch_only~Wnone)
  n = a fresh optimiser and one-cycle schedule when extending another run's checkpoint (so arms with new heads and
        their control start alike)
  k = the hint input (C3): one more shell number, the share of the cell's outer surface that is cover; zero in plain
        windows and, at random, in half the covered ones. A checkpoint without it gets a zero column (same output)
  v = learned token grouping (plan v9 4f; HiT, Wu et al. 2026; body_flow.BodyFlow group): two grouping stages inside
        the layers, the middle fifth runs on the groups. Merge thresholds set before training on GCAL (32) fixed
        noisy training windows so each stage keeps GRATIO (0.5) of its units, then fixed; HiT's ratio loss (weight
        GLAM, 0.01) holds the counts. Needs r and y
Every arm: same training scans (all training scans minus D5 held-out), windows of W tokens, B windows per step, steps,
seed. Every EVAL steps: held-out velocity loss on fixed validation windows (fixed noise and t), and sampled windows
from noise on validation scans, decoded by the autoencoder and scored per structure against the truth, with the
autoencoder's own decoding of the same window as the ceiling. Windows are centred per body region (thorax, lumbar,
pelvis, femur, when the scan has them), so the partial-data arm can be judged per region. At the end the sampling
runs on all validation scans; the sampled codes are saved.
Uploads <OUT>/<arm>/ (flow.pt with optimiser at every EVAL step, resume as T2; result.json; samples.npz) and
<OUT>/summary.json. Arms run as parallel processes on one GPU (PAR at a time).
GEN_CHAR (generate only): a character's input folder (elf_body.py output plus elf_depth.npz), run through the arm's
finished checkpoint (INIT_FROM, STEPS = its step) instead of training; see gen_char. WHOLE_MODE, SEED, TAG for it.
env: COMMIT, CACHE (body_cache_v1), CODES (codes_t2), AE (t2_ae/8_set_rk8/ae.pt), OUT (t3_flow), ARMS
(30m,30m:f,30m:w,30m:p,100m,300m), REGIONS (thorax,lumbar,pelvis,femur; add head to score head windows), PAR (6), STEPS (10000), B (4), W (4000), LR (2e-4), EVAL (2000), NVW (32 held-out
windows), NSV (8 scans sampled during training), SAMPLE_STEPS (32), CKPT (0: 1 recomputes layers in backward), NFINAL (all val scans in the final evaluation), NTURN (all turned test crops), TURN_KEEP (1: decoded turned crops saved as turn_<name>.npz), COV (covered copies folder, e.g. cov_v1), GPUS (allowed card names, comma; other cards exit at once), INIT_FROM (e.g. t3_flow/%s/flow.pt, or one path for every arm: an arm with no checkpoint in OUT starts from that run's, and a finished one is extended to STEPS), LOCAL, CODE_DIR. args: <repo>"""
import os, sys, json, time, subprocess, threading, urllib.request, numpy as np
t0 = time.time()
E = lambda k, d: type(d)(os.environ.get(k, d))
def log(*a): print('T3 %6.0fs' % (time.time() - t0), *a, flush=True)
SIZES = {'30m': (512, 10), '100m': (768, 14), '300m': (1024, 24), 'tiny': (64, 2)}
REGIONS = os.environ.get('REGIONS', 'thorax,lumbar,pelvis,femur').split(',')

def region_centres(sc, segs):
    """per body region present in the scan: the body token nearest the mean position of that region's tokens"""
    out = {}
    for r in REGIONS:
        ids = [k for k, n in enumerate(segs) if n.startswith(r)]; m = np.isin(sc.seg, ids)
        if m.sum() >= 50: out[r] = int(np.argmin(np.linalg.norm(sc.cen - sc.cen[m].mean(0), axis=1)))
    return out

def gen_char(ed, whole, add_depth, fit_feat, ae, out, mean, std, segs, dev, AMP, log, arm):
    """A character (e.g. the elf) through the trained generator, as the held-out whole scans are: her tokens from
    <ed>/elf.npz (elf_body.py), age and sex from elf_meta.json, depth below her skin from elf_depth.npz (body_depth.
    outline_depth on her mesh solid, the scans' own rule). Assembly WHOLE_MODE (indep: the default whole-scan assembly).
    Outside her tokens the grid holds the median outside code of a held-out scan. Decoded by the autoencoder.
    Writes <out>/gen_<tag>.npz: pred (decoded label per 2 mm voxel, the autoencoder's classes), codes (N, 64), own."""
    import torch
    from body_flow import Scan
    z = dict(np.load(os.path.join(ed, 'elf.npz'))); meta = json.load(open(os.path.join(ed, 'elf_meta.json'))); dz = np.load(os.path.join(ed, 'elf_depth.npz'))
    sc = Scan({q: z[q] for q in ('idx', 'feat', 'shell', 'seg', 'segpos', 'skel')}, np.zeros((len(z['idx']), 64), np.float32), mean, std, dict(age=meta['age'], sex=meta['sex']), len(segs))
    sc = fit_feat(sc); sc.case = 'char'; sc.flag = np.zeros(len(sc.idx), bool); sc.dep = dz['dep'].astype(np.float32)
    from scipy.spatial import cKDTree
    sc.kdep = sc.dep[cKDTree(sc.cen).query(sc.skel[:, 1:4] / 10.0)[1]] if len(sc.skel) else np.zeros(0, np.float32)
    mode = os.environ.get('WHOLE_MODE', 'indep'); seed = int(os.environ.get('SEED', '0'))
    log(arm, 'character', ed, 'tokens', len(sc.idx), 'shell', int(sc.shell.sum()), 'depth max %.3f' % sc.dep.max(), 'mode', mode, 'seed', seed)
    Z, own, nwin = whole(sc, mode, np.random.default_rng(seed)); log(arm, 'generated in', nwin, 'windows')
    sp = json.load(open(os.path.join(os.path.dirname(out), 'split.json'))); c0 = sp['val'][0]
    g0 = np.load(os.path.join(sp['kdir'], c0 + '.npz'))['grid'].astype(np.float32); i0 = np.load(os.path.join(sp['cdir'], c0 + '.npz'))['idx'].astype(np.int64)
    inb = np.zeros(g0.shape[1:], bool)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1): inb[2 * i0[:, 0] + a, 2 * i0[:, 1] + b, 2 * i0[:, 2] + c] = True
    outc = np.median(g0[:, ~inb], 1).astype(np.float32); del g0
    shp = 2 * np.maximum(sc.idx.astype(np.int64).max(0) + 1, meta.get('grid_tokens', 0))       # her full grid (tokens plus margin), as body is
    g = np.broadcast_to(outc[:, None, None, None], (len(outc),) + tuple(int(x) for x in shp)).copy()      # the code grid's own channels (8 per 8 mm cell)
    from t3_encode_job import ungroup_into
    from body_ae import decode_grid
    np.savez_compressed(os.path.join(out, 'codes_tmp.npz'), codes=(Z * std + mean).astype(np.float16))
    ungroup_into(g, sc.idx, Z * std + mean); pred = decode_grid(ae, torch.tensor(g), dev=dev, amp=AMP)
    tag = os.environ.get('TAG', '%s_%s_s%d' % (arm.replace(':', '_'), mode, seed))
    np.savez_compressed(os.path.join(out, 'gen_%s.npz' % tag), pred=pred.astype(np.uint16), codes=(Z * std + mean).astype(np.float16), own=own.astype(np.int32))
    log(arm, 'saved gen_%s.npz' % tag, 'grid', pred.shape, 'classes present', len(np.unique(pred)))
    if os.path.exists(os.path.join(out, 'flow.pt')): os.remove(os.path.join(out, 'flow.pt'))     # only a copy of the trained run's checkpoint: not uploaded again

def arm_main(arm, sp, out):
    import torch
    from body_flow import BodyFlow, Scan, window, batch, to_bits, from_bits, token_detail, DBITS
    from body_ae import BodyAE, decode_grid, scores, token_features, set_loss
    from t3_encode_job import ungroup_into
    size, flags = (arm.split(':') + [''])[:2]; d, layers = SIZES[size]; dev = 'cuda' if torch.cuda.is_available() else 'cpu'; AMP = torch.bfloat16 if dev == 'cpu' or torch.cuda.is_bf16_supported() else torch.float16
    def ram():
        try: import resource; return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6   # peak resident, Linux kB -> GB
        except Exception: return 0.0
    peak = (lambda: torch.cuda.max_memory_allocated() / 1e9) if dev == 'cuda' else (lambda: 0.0)
    cdir, kdir = sp['cdir'], sp['kdir']; st = json.load(open(os.path.join(kdir, 'stats.json')))
    I = json.load(open(os.path.join(cdir, 'index.json'))); NT = len(I['target_leaves']); NL = len(I['leaves']); NONE = I['none']; names = I['leaf_names']; segs = I['segments']
    U = np.zeros((NT, NL), bool)
    for t, ls in enumerate(I['target_leaves']): U[t, ls] = True
    lot = np.full(NT, -1, np.int64)
    for k, l in enumerate(I['leaves']): lot[l] = k
    par = I['parent']; dep = lambda t: 0 if t >= len(par) else (0 if par[t] is None or par[t] < 0 else 1 + dep(par[t]))
    def top(t):                                                                           # ancestor at the tree's first level
        while dep(t) > 1: t = par[t]
        return t
    A1 = np.array([top(n) for n in I['leaves']]); TC1 = np.full(NT + 1, -1, np.int64)       # leaf -> first-level class; target -> class, or -1 if it spans several
    for t in range(NT):
        q = np.unique(A1[U[t]]); TC1[t] = q[0] if len(q) == 1 else -1
    def coarse(pred, tgt):
        m = tgt != NONE; t = TC1[tgt[m]]; p = A1[pred[m]]; k = t >= 0; t, p = t[k], p[k]
        nt = np.bincount(t, minlength=NT); npd = np.bincount(p, minlength=NT); tp = np.bincount(t[t == p], minlength=NT)
        return [round(float(2 * tp[c] / (nt[c] + npd[c])), 4) for c in np.flatnonzero(nt >= 10)]
    mean, std = np.array(st['mean'], np.float32), np.array(st['std'], np.float32)
    import re
    HS = int(re.search(r'h(\d+)', flags).group(1)) / 100 if re.search(r'h(\d+)', flags) else 0.0
    CS = int(re.search(r'c(\d+)', flags).group(1)) / 100 if re.search(r'c(\d+)', flags) else 0.0; HINT = 'k' in flags; FD = 66 if HINT else 65
    tr = [c for c in sp['train'] if not ('p' in flags and c in set(st['lower_body_only']))]; va = sp['val']
    AL, DL, BC, MK = 'a' in flags, 'd' in flags, 'b' in flags, 'm' in flags; assert not ('g' in flags and MK), 'g with m would show the hidden side'; NEWOPT = 'n' in flags or AL or DL or BC or MK
    LF = re.search(r'L(\d+)', flags); BETA = int(LF.group(1)) / 100 if LF else 0.0; LF = LF is not None
    assert not (LF and (MK or 's' in flags or AL or DL or 'j' in flags)), 'latent forcing is built for plain windows with velocity codes'
    DY, DQ = 'y' in flags, 'q' in flags; GRP = 'v' in flags; assert not GRP or (DY and 'r' in flags), 'v groups rhy windows: needs r and y'; SKE = 'e' in flags; LOOP = 'l' in flags; assert SKE or not LOOP, 'l loops the sketch pass: needs e'
    SFULL, GUID = 'F' in flags, 'G' in flags; assert SKE or not (SFULL or GUID), 'F and G change the sketch pass: need e'; assert not (LOOP and GUID), 'G is not built for looped sketches'; GDROP = E('GDROP', 0.1)
    assert not (SKE and (MK or BC or CS or DQ or LF or AL or DL or 's' in flags)), 'e is built for plain windows (with r, h, y)'
    assert not ((DY or DQ) and (MK or BC or (CS and DQ) or 's' in flags)), 'y and q are built for plain windows (and e)'; assert not (DY and 'r' not in flags), 'y is a rotary axis: needs r'
    DEP = np.load(sp['depth']) if (DY or DQ) else None
    BQ = 'Q' in flags; BF = 'D' in flags or BQ; TS = int(re.search(r'T(\d+)', flags).group(1)) / 100 if re.search(r'T(\d+)', flags) else 0.0; TURN = sp.get('turn')
    assert not BF or ('r' in flags and not (SKE or GRP or DQ or BC or MK or 's' in flags)), 'D turns the rotary positions of plain windows: needs r, not with e, v, q, b, m or s'
    assert not TS or (TURN and not (SKE or GRP or DQ or BC or MK or LF or AL or DL or HS or 's' in flags or 'w' in flags)), 'T draws plain windows from turned crops: needs TURN, plain windows only'
    MX = 'M' in flags; assert not MX or (DY and not (SKE or GRP or DQ)), 'M is a rotary axis for rhy windows: needs r and y, not with e, v or q'; MFIT = []
    def add_depth(sc, c):
        """A11: depth below the skin and nearest skin point per token (units of cen); skeleton tokens take the nearest token's"""
        if DEP is None: return sc
        from scipy.spatial import cKDTree
        sc.dep = DEP[c + '|dep'].astype(np.float32); ft = DEP[c + '|foot'].astype(np.float32)
        kn = cKDTree(sc.cen).query(sc.skel[:, 1:4] / 10.0)[1] if len(sc.skel) else np.zeros(0, np.int64)
        sc.kdep = sc.dep[kn]
        if DQ: sc.pos_b = ft; sc.skel_b = np.c_[ft[kn] * 10.0, sc.skel[:, 4:]].astype(np.float32)
        if MX:
            from body_flow import mirror_axis
            sc.mir, sc.kmir, pl = mirror_axis(sc.cen, ft, sc.skel, segs); MFIT.append((pl[2], float(np.degrees(np.arccos(min(1.0, abs(pl[0][0])))))))
        return sc
    BCO = None
    if BQ:
        dd = lambda f: next(p for p in (os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', f), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', f), os.path.join(os.environ.get('CODE_DIR', '.'), 'data', f)) if os.path.exists(p))
        FTPL = json.load(open(dd('body_template_v1.json'))); FFLG = json.load(open(dd('frame_flags_v1.json')))
    if BC:
        from body_coords import BodyCoords
        BCO = BodyCoords(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'body_template_v1.json') if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'body_template_v1.json')) else os.path.join(os.environ.get('CODE_DIR', '.'), 'data', 'body_template_v1.json'))
    def with_body(sc):
        """body coordinates (m) for every token; tokens without a placed segment get the scan's median body coordinate"""
        if not BC: return sc
        seg = np.where(sc.seg >= len(segs), -1, sc.seg); bc = BCO(seg, sc.segpos) / 100.0; bad = ~np.isfinite(bc).all(1)
        if bad.any(): bc[bad] = np.nanmedian(bc[~bad], 0) if (~bad).any() else 0.0
        sc.pos_b = bc.astype(np.float32); k = sc.skel[:, 0].astype(np.int64)
        sc.skel_b = np.c_[BCO.pos[k] / 10.0, BCO.ax[k].reshape(len(k), 9)].astype(np.float32); return sc
    ck = torch.load(sp['aef'], map_location=dev, weights_only=False)
    ae = BodyAE(ck['NT'], ck['nout'], C=ck['C'], P=ck['P'], d=ck['d'], depth=ck['depth'], curve=ck['curve'], nref=ck.get('nref', 1)).to(dev); ae.load_state_dict(ck['state_dict']); ae.eval()
    for p_ in ae.parameters(): p_.requires_grad_(False)
    DET = os.path.join(os.environ.get('DET_DIR', '/tmp/det_v1'))
    def det_of(c, z):
        """the scan's per-token 2 mm labels (N, 512) uint8, made once from its nodes and kept on disk, mapped"""
        f = os.path.join(DET, c + '.npy')
        if not os.path.exists(f):
            os.makedirs(DET, exist_ok=True); np.save(f + '.tmp.npy', token_detail(z['nodes'], z['idx'].astype(np.int64), lot, NONE)); os.replace(f + '.tmp.npy', f)
        return np.load(f, mmap_mode='r')
    def load_scan(c):
        z = np.load(os.path.join(cdir, c + '.npz')); k = np.load(os.path.join(kdir, c + '.npz'))
        z = {q: z[q] for q in z.files if q != 'nodes' or LF or AL or TURN}
        if TURN and sp.get('armc'):                                                       # a merged cache (five tissues) cannot locate the arms: their labels from the cache it was merged from
            import body_turn
            with np.load(os.path.join(sp['armc'], c + '.npz')) as za: z['skel'], z['segpos'] = body_turn.arm_frames(dict(z, nodes=za['nodes']), segs, json.load(open(os.path.join(sp['armc'], 'index.json'))))
        elif TURN: import body_turn; z['skel'], z['segpos'] = body_turn.arm_frames(z, segs, I)          # plan v9 4i: the arms' frames from the arm itself, as in the turned crops
        sc = Scan({q: z[q] for q in ('idx', 'feat', 'shell', 'seg', 'segpos', 'skel')}, k['tok'].astype(np.float32), mean, std, I['scans'][c], len(segs)); sc.flag = k['flag']; sc.case = c
        if LF: sc.det = det_of(c, z)
        if AL: sc.al = token_features(ae, z['nodes'], z['idx'], NT, NONE, dev=dev, amp=AMP)    # alignment targets, one feature vector per token
        return add_depth(with_body(fit_feat(canon(sc, c))), c)
    def canon(sc, c, R=None):
        """flag Q: canonical axes per token and per skeleton row (body_turn.token_axes) in place of the segment frames"""
        if BQ: import body_turn; sc.tax, sc.kax = body_turn.token_axes(sc.seg, sc.skel, segs, FTPL, FFLG['weak'].get(c, ()), np.array(FFLG['fallback']) if R is None else np.array(FFLG['fallback']) @ R.T)   # R: a turned crop's turn
        return sc
    def fit_feat(sc):
        if HINT and sc.feat.shape[1] == 65: sc.feat = np.c_[sc.feat, np.zeros(len(sc.feat), np.float32)]
        if not HINT and sc.feat.shape[1] == 66: sc.feat = np.ascontiguousarray(sc.feat[:, :65])
        return sc
    COV = sp.get('cov')
    def load_copies(c):
        """covered copies of scan c (c3_prep_job.py): Scan objects with their own codes (tok)"""
        out = []; k = 0
        while COV and os.path.exists(os.path.join(COV, '%s~c%d.npz' % (c, k))):
            f = os.path.join(COV, '%s~c%d.npz' % (c, k)); k += 1
            try: z = np.load(f); assert 'tok' in z.files, 'no codes'
            except Exception as ex: log(arm, 'skipping unreadable copy', os.path.basename(f), type(ex).__name__, ex); continue
            sc = Scan({q: z[q] for q in ('idx', 'feat', 'shell', 'seg', 'segpos', 'skel')}, z['tok'].astype(np.float32), mean, std, I['scans'][c], len(segs)); sc.flag = np.zeros(len(sc.idx), bool)
            sc.name = os.path.basename(f)[:-4]
            if DEP is not None:                                                           # c with y (2026-12-14): the copy's own depth, below its covered outline (c3_prep_job)
                from scipy.spatial import cKDTree
                sc.dep = z['dep'].astype(np.float32); sc.kdep = sc.dep[cKDTree(sc.cen).query(sc.skel[:, 1:4] / 10.0)[1]] if len(sc.skel) else np.zeros(0, np.float32)
            out.append(fit_feat(sc))
        return out
    TIX = json.load(open(os.path.join(TURN, 'index.json'))) if TURN else None
    if TS: n0 = len(tr); tr = [c for c in tr if c not in set(TIX['natural_cone']) | set(TIX['held'])]; log(arm, 'training scans left out: own arm in the held-out cone %d, arm scans held out for the test %d (of %d training scans)' % (len(TIX['natural_cone']), len(TIX['held']), n0))
    def load_turn(name):
        z = np.load(os.path.join(TURN, name + '.npz')); c = TIX['copies'][name]['scan']
        sc = Scan({q: z[q] for q in ('idx', 'feat', 'shell', 'seg', 'segpos', 'skel')}, z['tok'].astype(np.float32), mean, std, I['scans'][c], len(segs)); sc.flag = np.zeros(len(sc.idx), bool); sc.case = name
        if DEP is not None:
            from scipy.spatial import cKDTree
            sc.dep = z['dep'].astype(np.float32); sc.kdep = sc.dep[cKDTree(sc.cen).query(sc.skel[:, 1:4] / 10.0)[1]] if len(sc.skel) else np.zeros(0, np.float32)
        return fit_feat(canon(sc, c, z['R'].astype(np.float64)))
    TC = [load_turn(n) for n, v in sorted(TIX['copies'].items()) if v['split'] == 'train' and not v['cone']] if TS else []
    TV = {n: v for n, v in sorted(TIX['copies'].items()) if v['split'] == 'val'} if TURN else {}
    if TURN: log(arm, 'turned arm crops: train %d (share of windows %.2f), validation %d in the cone, %d outside' % (len(TC), TS, sum(v['cone'] for v in TV.values()), sum(not v['cone'] for v in TV.values())))
    SC = [load_scan(c) for c in tr]; VS = {c: load_scan(c) for c in va}
    CP = [load_copies(c) for c in tr] if CS else [[] for _ in tr]
    VC = {c: v[0] for c in va for v in [load_copies(c)] if v} if COV else {}
    if CS: log(arm, 'cover share', CS, 'hint', HINT, 'train scans with copies', sum(1 for v in CP if v), 'copies', sum(map(len, CP)))
    if COV: log(arm, 'covered validation copies', len(VC))
    HEAD = [(j, np.flatnonzero(sc.seg == segs.index('head'))) for j, sc in enumerate(SC)] if HS else []; HEAD = [(j, h) for j, h in HEAD if len(h) >= 50]
    if HS: log(arm, 'head share', HS, 'scans with a head', len(HEAD))
    log(arm, 'train scans', len(SC), 'val', len(VS), 'tokens', sum(len(s.idx) for s in SC))
    if BC: q = np.concatenate([s_.pos_b for s_ in SC[:50]]); log(arm, 'body coordinates (m) range', q.min(0).round(2).tolist(), q.max(0).round(2).tolist())
    S, B, W, LR, EV = E('STEPS', 10000), E('B', 4), E('W', 4000), E('LR', 2e-4), E('EVAL', 2000)
    torch.manual_seed(0); rng = np.random.default_rng(0)
    from body_flow import TOKEN_STEP
    TQ = None
    if 'h' in flags:                                                                      # density over t = the measured clean-guess error at t (0 at the clean end), sampled by its inverse CDF
        L_ = json.load(open('heavy.json'))['one_forward']; g_ = np.linspace(0, 1, 1001)
        c_ = np.cumsum(np.interp(g_, [float(k_.split('=')[1]) for k_ in L_] + [1.0], [v_['clean_guess_mse'] for v_ in L_.values()] + [0.0])); c_ /= c_[-1]
        TQ = lambda u_: np.interp(u_, c_, g_); log(arm, 'noise levels drawn by measured error: median t %.3f, 90%% below %.3f' % (TQ(0.5), TQ(0.9)))
    draw = lambda r_, n_: (r_.random(n_) if TQ is None else TQ(r_.random(n_))).astype(np.float32)
    RL = (2 * TOKEN_STEP, float(max(np.linalg.norm(s_.cen.max(0) - s_.cen.min(0)) for s_ in SC)))      # shortest and longest wavelength: two token steps, the longest training scan
    if set('ru') & set(flags): log(arm, 'wavelengths from %.2f to %.2f (units of cen)' % RL)
    LZ = (2 * TOKEN_STEP, float(max(s_.dep.max() for s_ in SC))) if DEP is not None else None
    if DY: log(arm, 'depth axis: wavelengths from %.2f to %.2f (units of cen)' % LZ)
    LM = (2 * TOKEN_STEP, float(max(s_.mir.max() for s_ in SC))) if MX else None
    if MX: log(arm, 'mirror axis: wavelengths from %.2f to %.2f (units of cen); midplane fit median %.3f, 90%% %.3f (units of cen); tilt from the grid axis median %.1f, max %.1f deg' % (LM + (float(np.median([f for f, _ in MFIT])), float(np.percentile([f for f, _ in MFIT], 90)), float(np.median([a for _, a in MFIT])), float(max(a for _, a in MFIT)))))
    if DQ: q_ = np.concatenate([s_.pos_b - s_.cen for s_ in SC[:50]]); log(arm, 'foot positions: median shift from the grid place %.3f (units of cen)' % float(np.median(np.linalg.norm(q_, axis=1))))
    SKB, SKC, SKR = E('SKETCH_B', 3), E('SKETCH_CONTENT', 'pca'), None
    if SKE:
        import body_sketch as bk
        SKR = bk.Sketcher(SKB, SKC, SC, np.random.default_rng(7)); SKD = [SKR.tokens(sc_) for sc_ in SC]; SKV = {c: SKR.tokens(VS[c]) for c in VS}
        log(arm, 'sketch: %d mm blocks, content %s%s; sketch tokens per scan median %d, max %d' % (16 * SKB, SKC, ' (64 components keep %.3f of the variance)' % SKR.kept if SKC == 'pca' else '', int(np.median([len(k['cen']) for k in SKD])), max(len(k['cen']) for k in SKD)))
    fl = BodyFlow(C=64, fdim=FD, nseg=len(segs), d=d, layers=layers, align_dim=ck['d'] if AL else 0, rot='r' in flags, fine='u' in flags, xpred='j' in flags, lam=RL, geo='g' in flags, lf=LF, daxis=DY, lamz=LZ, sketch=SKE, loop=LOOP, group=GRP, maxis=MX, lamm=LM, bframe=BF).to(dev); npar = sum(p_.numel() for p_ in fl.parameters()); fl.ckpt = bool(E('CKPT', 0))
    opt = torch.optim.AdamW(fl.parameters(), lr=LR, weight_decay=0.01)
    c0 = torch.load(os.path.join(out, 'flow.pt'), map_location=dev, weights_only=False) if os.path.exists(os.path.join(out, 'flow.pt')) else None
    if c0 is not None and c0['state_dict']['fin.0.weight'].shape[1] < FD:                  # hint added: a zero input column, so the output is unchanged
        w = c0['state_dict']['fin.0.weight']; c0['state_dict']['fin.0.weight'] = torch.cat([w, torch.zeros(w.shape[0], FD - w.shape[1], dtype=w.dtype, device=w.device)], 1)
        pi = [n for n, _ in fl.named_parameters()].index('fin.0.weight'); stt = c0.get('opt', {}).get('state', {}).get(pi)
        if stt:
            for q in ('exp_avg', 'exp_avg_sq'): stt[q] = torch.cat([stt[q], torch.zeros(stt[q].shape[0], FD - stt[q].shape[1], dtype=stt[q].dtype, device=stt[q].device)], 1)
        log(arm, 'hint input added to the checkpoint (zero column)')
    base = 0                                                                              # extension: a finished run's checkpoint (its schedule spent) continues with the same one-cycle schedule over the added steps
    sb = c0.get('sched_base', 0) if c0 is not None else 0
    FRESH = c0 is not None and NEWOPT and c0.get('arm') != arm and c0['step'] < S                # another run's checkpoint, extended with a new optimiser
    if FRESH: base = c0['step']
    elif c0 is not None and 'opt' in c0 and c0['step'] < S: base = sb if c0['sched']['total_steps'] + sb > c0['step'] else c0['step']
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=S - base, pct_start=0.05)
    LAM = [c0.get('lam_d') if c0 is not None and c0.get('arm') == arm else None]; NODES = {}
    LV = dict(lam=c0.get('lam_v') if c0 is not None and c0.get('arm') == arm else None, c=[], d=[])
    Ut = torch.tensor(U, device=dev); MEAN_t, STD_t = torch.tensor(mean, device=dev), torch.tensor(std, device=dev)
    def nodes_of(sc):
        if sc.case not in NODES:
            if len(NODES) >= 48: NODES.pop(next(iter(NODES)))
            NODES[sc.case] = np.load(os.path.join(cdir, sc.case + '.npz'))['nodes']
        return NODES[sc.case]
    GRIDS = {}
    def grid_of(sc):
        if sc.case not in GRIDS:
            if len(GRIDS) >= 24: GRIDS.pop(next(iter(GRIDS)))
            GRIDS[sc.case] = np.load(os.path.join(kdir, sc.case + '.npz'))['grid'].astype(np.float32)
        return GRIDS[sc.case]
    import body_mask, body_spread as bs
    SP = 's' in flags
    def masked(sc, ii, ss, cc, rng):
        return body_mask.make(sc, ii, ss, cc, rng, grid_of(sc), nodes_of(sc), I['outside'], mean, std, BCO, segs)
    def crops(sc, ii, rng, n=2, tries=24):
        """corners of 4x4x4-token blocks lying wholly inside the window: (corner, local indices in x, y, z order)"""
        P_ = sc.idx[ii]; key = {tuple(p): q for q, p in enumerate(P_.tolist())}; got = []; o = [(a, b, c) for a in range(4) for b in range(4) for c in range(4)]
        for _ in range(tries):
            c = P_[rng.integers(len(P_))]; L = [key.get((c[0] + a, c[1] + b, c[2] + e)) for a, b, e in o]
            if all(x is not None for x in L): got.append((c, L))
            if len(got) == n: break
        return got
    os.makedirs(out, exist_ok=True); hist = []; vhist = []; shist = []; s0 = 1; last = np.ones(len(SC))
    if FRESH:
        miss = fl.load_state_dict(c0['state_dict'], strict=False); hist, vhist, shist = c0['hist'], c0['vhist'], c0['shist']; s0 = c0['step'] + 1; rng = np.random.default_rng(s0)
        log(arm, 'from', c0.get('arm'), 'at step', c0['step'], 'with a fresh optimiser; new parameters:', len(miss.missing_keys))
    elif c0 is not None:
        if 'opt' in c0 and c0['step'] < S:
            fl.load_state_dict(c0['state_dict']); opt.load_state_dict(c0['opt']); hist, vhist, shist = c0['hist'], c0['vhist'], c0['shist']
            if base == sb: sched.load_state_dict(c0['sched'])
            else: log(arm, 'extending a finished run from step', base, 'to', S, '(new one-cycle schedule over the added steps)')
            last = np.array(c0.get('last', last)); s0 = c0['step'] + 1; rng = np.random.default_rng(s0); log(arm, 'resumed at step', c0['step'])
        elif c0['step'] >= S:                                                             # finished at STEPS already: evaluation only (e.g. the stage before a fine-tune)
            fl.load_state_dict(c0['state_dict']); hist, vhist, shist = c0['hist'], c0['vhist'], c0['shist']; s0 = S + 1; log(arm, 'checkpoint at step', c0['step'], '- evaluation only')
    save = lambda step: (torch.save(dict(state_dict=fl.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), sched_base=base, step=step, hist=hist[-1000:], vhist=vhist, shist=shist, last=last.tolist(),
                                         arm=arm, d=d, layers=layers, C=64, fdim=FD, rot='r' in flags, fine='u' in flags, xpred='j' in flags, geo='g' in flags, lf=LF, daxis=DY, lamz=LZ, maxis=MX, lamm=LM, bframe=BF, foot=DQ, sketch=SKE, loop=LOOP, group=GRP, sketch_b=SKB, sketch_content=SKC, sketch_norm=(SKR.mu, SKR.sd) if SKE else None, sketch_pca=(SKR.pm, SKR.V) if SKE and SKC == 'pca' else None, beta=BETA, lam_v=LV['lam'], lam=RL, lam_d=LAM[0], align=AL, nseg=len(segs), mean=mean, std=std, codes=sp['codes']), os.path.join(out, 'flow.pt.tmp')), os.replace(os.path.join(out, 'flow.pt.tmp'), os.path.join(out, 'flow.pt')))
    # fixed held-out windows: same scans, centres, noise and t for every arm and every evaluation
    vr = np.random.default_rng(1); VW = []
    for c in vr.choice(va, E('NVW', 32)):
        sc = VS[c]; ii, ss, cc = window(sc, W, vr); VW.append((sc, ii, ss, cc, vr.standard_normal((len(ii), 64)).astype(np.float32), vr.random(len(ii)).astype(np.float32)))
    def val_loss():
        fl.eval(); v = []
        with torch.no_grad():
            for i in range(0, len(VW), B):
                b = batch(VW[i:i + B], dev)
                with torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'): pv = fl(b)
                v.append(((pv.float() - b['v']) ** 2).mean(-1)[b['mask_i']].mean().item())
        fl.train(); return float(np.mean(v))
    def sample(sc, ii, ss, cc, srng, steps):
        z = srng.standard_normal((len(ii), 64)).astype(np.float32)
        with torch.no_grad():
            for k in range(steps):
                b = batch([(sc, ii, ss, cc, z, np.full(len(ii), k / steps, np.float32))], dev); b['zt'] = torch.tensor(z, device=dev)[None]
                with torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'): v = fl(b).float()[0].cpu().numpy()
                z = z + v / steps
        return z * std + mean
    OUTL = int(lot[I['outside']])
    def npieces(pred, win):
        """connected pieces (26-neighbours) of every tissue class inside the window, outside excluded"""
        import cc3d
        a = np.where(win & (pred >= 0) & (pred != OUTL), pred + 1, 0).astype(np.uint16)
        return int(cc3d.connected_components(a, connectivity=26, return_N=True)[1])
    def detail_sample(sc, ii, ss, cc, z, srng, steps):
        """latent forcing, second phase: the window's codes held at z (normalised), the detail from noise in `steps`
        Euler steps on the clean-detail output; returns (n, 512) decoder classes"""
        n = len(ii); x = srng.standard_normal((n, 512 * DBITS)).astype(np.float32); one = np.ones(n, np.float32)
        with torch.no_grad():
            for k in range(steps):
                b = batch([(sc, ii, ss, cc, z, one)], dev); b['zt'] = torch.tensor(z, device=dev)[None]
                b['xt'] = torch.tensor(x, device=dev)[None]; b['tv'] = torch.full((1, n), k / steps, device=dev)
                with torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'): fl(b)
                xh = fl.detail.float()[0].cpu().numpy(); x = x + (xh - x) / (1 - k / steps) / steps
        return from_bits(x.reshape(n, 512, DBITS), NL)
    def place_detail(cls, idx, lo, shape):
        """per-token 8x8x8 classes into the window's box; voxels of no token are outside"""
        X, Y, Z = (q // 8 for q in shape); vol = np.full((X, 8, Y, 8, Z, 8), OUTL, np.int64); li = idx - lo
        vol[li[:, 0], :, li[:, 1], :, li[:, 2], :] = cls.reshape(-1, 8, 8, 8); return vol.reshape(X * 8, Y * 8, Z * 8)
    LADW = [0]
    def sample_eval(scans, keep=False, cov=False, hint=True):
        """sampled windows per region, decoded in the window's box; Dice per leaf vs truth, autoencoder decoding as ceiling.
        cov: on the scans' covered copies (extended grid), plus the share of cover voxels decoded as tissue; hint=False
        zeroes the hint (a character without a loose-part mask)"""
        fl.eval(); res = {}; kept = {}; srng = np.random.default_rng(2)
        for c in scans:
            cover = None
            if cov:
                from body_covers import extend
                z = np.load(os.path.join(COV, VC[c].name + '.npz')); sc = VC[c] if hint or not HINT else no_hint(VC[c])
                nodes = extend(np.load(os.path.join(cdir, c + '.npz'))['nodes'], I['outside'], NONE, z['pad']); grid = z['grid'].astype(np.float32)
                cover = np.unpackbits(z['cover'])[:np.prod(z['shape'])].reshape(z['shape']).astype(bool)
            else:
                sc = VS[c]; nodes = np.load(os.path.join(cdir, c + '.npz'))['nodes'];   # stored type; only the window crop is cast below
                grid = np.load(os.path.join(kdir, c + '.npz'))['grid'].astype(np.float32)
            for r, ce in region_centres(sc, segs).items():
                ii, ss, cc = window(sc, W, srng, centre=ce); zs = sample(sc, ii, ss, cc, srng, E('SAMPLE_STEPS', 32))
                idx = sc.idx[ii].astype(np.int64); lo = idx.min(0); hi = idx.max(0) + 1
                g = grid.copy(); ungroup_into(g, sc.idx[ii], zs)
                box = tuple(slice(2 * a, 2 * b) for a, b in zip(lo, hi)); vbox = tuple(slice(8 * a, 8 * b) for a, b in zip(lo, hi))
                pr = decode_grid(ae, torch.tensor(grid[(slice(None),) + box]), dev=dev, amp=AMP).astype(np.int64)
                if LF:                                                                    # the detail generated, no decoder; and from the true codes (the decoder's own test)
                    pg = place_detail(detail_sample(sc, ii, ss, cc, zs, srng, E('DETAIL_STEPS', 16)), idx, lo, pr.shape)
                    pt = place_detail(detail_sample(sc, ii, ss, cc, sc.z1[ii], srng, E('DETAIL_STEPS', 16)), idx, lo, pr.shape)
                else: pg = decode_grid(ae, torch.tensor(g[(slice(None),) + box]), dev=dev, amp=AMP).astype(np.int64)
                win = np.zeros(nodes[vbox].shape, bool); li = idx - lo
                for a in li: win[a[0] * 8:(a[0] + 1) * 8, a[1] * 8:(a[1] + 1) * 8, a[2] * 8:(a[2] + 1) * 8] = True
                tg = np.where(win, nodes[vbox].astype(np.int64), NONE)
                sg, sr = scores(pg, tg, U, lot, NL, NONE), scores(pr, tg, U, lot, NL, NONE); both = sorted(set(sg['dice']) & set(sr['dice']))
                res['%s|%s' % (c, r)] = dict(tokens=len(ii), pieces=[npieces(pg, win), npieces(pr, win), npieces(np.where(tg == NONE, -1, lot[np.minimum(tg, NT - 1)]), win)], coarse=coarse(pg, tg), set_acc=sg['set_acc'], set_acc_ae=sr['set_acc'], dice={names[k]: [round(sg['dice'][k], 4), round(sr['dice'][k], 4)] for k in both})
                if LF:
                    st_ = scores(pt[tuple(slice(0, q) for q in tg.shape)], tg, U, lot, NL, NONE); kk = res['%s|%s' % (c, r)]
                    kk.update(true_detail=dict(dice=float(np.mean([st_['dice'][q] for q in both if q in st_['dice']])), set_acc=st_['set_acc'], pieces=npieces(pt[tuple(slice(0, q) for q in tg.shape)], win)))
                    if keep and os.environ.get('DETAIL_LADDER') and LADW[0] < E('NLAD', 8):
                        LADW[0] += 1; kk['ladder'] = {}
                        for ns in [int(q) for q in os.environ['DETAIL_LADDER'].split(',')]:
                            pq = place_detail(detail_sample(sc, ii, ss, cc, sc.z1[ii], np.random.default_rng(5), ns), idx, lo, pr.shape)[tuple(slice(0, q) for q in tg.shape)]
                            sq = scores(pq, tg, U, lot, NL, NONE); kk['ladder'][ns] = [float(np.mean([sq['dice'][q] for q in both if q in sq['dice']])), npieces(pq, win)]
                if cover is not None:
                    cw = cover[vbox] & win; res['%s|%s' % (c, r)].update(cover_vox=int(cw.sum()), cover_tissue=int((pg[cw] != OUTL).sum()), cover_tissue_ae=int((pr[cw] != OUTL).sum()))
                if keep: kept['%s|%s' % (c, r)] = np.c_[sc.idx[ii], zs].astype(np.float16)
        fl.train()
        def agg(keys):
            p = [v for k in keys for v in res[k]['dice'].values()]
            return dict(n=len(keys), dice=float(np.mean([a for a, b in p])) if p else None, dice_ae=float(np.mean([b for a, b in p])) if p else None,
                        set_acc=float(np.mean([res[k]['set_acc'] for k in keys])) if keys else None)
        summ = dict(all=agg(list(res)), **{r: agg([k for k in res if k.endswith('|' + r)]) for r in REGIONS})
        if res: summ['all'].update(pieces=float(np.mean([v['pieces'][0] for v in res.values()])), pieces_ae=float(np.mean([v['pieces'][1] for v in res.values()])), pieces_truth=float(np.mean([v['pieces'][2] for v in res.values()])))
        if res and LF:
            summ['all'].update({'true_detail_' + q: float(np.mean([v['true_detail'][q] for v in res.values()])) for q in ('dice', 'set_acc', 'pieces')})
            lw = [v['ladder'] for v in res.values() if 'ladder' in v]
            if lw: summ['all']['detail_ladder'] = {str(ns): [float(np.mean([w[ns][0] for w in lw])), float(np.mean([w[ns][1] for w in lw]))] for ns in lw[0]}
        if res and any(res[k].get('coarse') for k in res): summ['all']['dice_coarse'] = float(np.mean([v for k in res for v in res[k]['coarse']]))
        if cov:
            n = sum(v.get('cover_vox', 0) for v in res.values())
            summ['all'].update(cover_ml=n * 8e-3, cover_tissue_share=sum(v.get('cover_tissue', 0) for v in res.values()) / max(n, 1), cover_tissue_share_ae=sum(v.get('cover_tissue_ae', 0) for v in res.values()) / max(n, 1))
        return res, summ, kept
    def turn_eval(names_):
        """plan v9 4i: one sampled window per turned validation arm crop (centred on the arm), decoded and scored against
        the turned labels; Dice over all units of the window and over the arm's own units, pieces, autoencoder ceiling"""
        fl.eval(); res = {}; srng = np.random.default_rng(2)
        for nm in names_:
            z = np.load(os.path.join(TURN, nm + '.npz')); sc = load_turn(nm); nodes = z['nodes']; grid = z['grid'].astype(np.float32)
            hs_ = np.flatnonzero(np.isin(sc.seg, [k for k, q in enumerate(segs) if q.startswith('humerus')]))
            ce = int(hs_[np.argmin(np.linalg.norm(sc.cen[hs_] - sc.cen[hs_].mean(0), axis=1))]) if len(hs_) else int(np.argmin(np.linalg.norm(sc.cen - sc.cen.mean(0), axis=1)))
            ii, ss, cc = window(sc, W, srng, centre=ce); zs = sample(sc, ii, ss, cc, srng, E('SAMPLE_STEPS', 32))
            idx = sc.idx[ii].astype(np.int64); lo = idx.min(0); hi = idx.max(0) + 1; g = grid.copy(); ungroup_into(g, sc.idx[ii], zs)
            box = tuple(slice(2 * a, 2 * b) for a, b in zip(lo, hi)); vbox = tuple(slice(8 * a, 8 * b) for a, b in zip(lo, hi))
            pr = decode_grid(ae, torch.tensor(grid[(slice(None),) + box]), dev=dev, amp=AMP).astype(np.int64); pg = decode_grid(ae, torch.tensor(g[(slice(None),) + box]), dev=dev, amp=AMP).astype(np.int64)
            win = np.zeros(nodes[vbox].shape, bool); li = idx - lo
            for a in li: win[a[0] * 8:(a[0] + 1) * 8, a[1] * 8:(a[1] + 1) * 8, a[2] * 8:(a[2] + 1) * 8] = True
            tg = np.where(win, nodes[vbox].astype(np.int64), NONE)
            sg, sr = scores(pg, tg, U, lot, NL, NONE), scores(pr, tg, U, lot, NL, NONE); both = sorted(set(sg['dice']) & set(sr['dice']))
            res[nm] = dict(tokens=len(ii), cone=bool(TV[nm]['cone']), scan=TV[nm]['scan'], pieces=[npieces(pg, win), npieces(pr, win), npieces(np.where(tg == NONE, -1, lot[np.minimum(tg, NT - 1)]), win)], set_acc=sg['set_acc'], set_acc_ae=sr['set_acc'],
                           dice={names[k]: [round(sg['dice'][k], 4), round(sr['dice'][k], 4)] for k in both})
            if os.environ.get('TURN_KEEP'): np.savez_compressed(os.path.join(out, 'turn_' + nm + '.npz'), pred=pg.astype(np.uint16), ae=pr.astype(np.uint16), truth=tg.astype(np.uint16))   # decoded crops for pictures (local only)
        fl.train()
        def agg(keys):
            p = [v for k in keys for v in res[k]['dice'].values()]; q = [v for k in keys for n_, v in res[k]['dice'].items() if 'humerus' in n_]
            return dict(n=len(keys), dice=float(np.mean([a for a, b in p])) if p else None, dice_ae=float(np.mean([b for a, b in p])) if p else None, dice_arm=float(np.mean([a for a, b in q])) if q else None, dice_arm_ae=float(np.mean([b for a, b in q])) if q else None,
                        set_acc=float(np.mean([res[k]['set_acc'] for k in keys])) if keys else None, pieces=float(np.mean([res[k]['pieces'][0] for k in keys])) if keys else None, pieces_truth=float(np.mean([res[k]['pieces'][2] for k in keys])) if keys else None)
        return res, dict(cone=agg([k for k in res if res[k]['cone']]), out=agg([k for k in res if not res[k]['cone']]))
    def mask_eval(scans):
        """completion test: each validation window cut and one side hidden (fixed draws); the visible tokens held at their
        true codes, the hidden ones generated; scored on the hidden cells: unit Dice of the body, and body-or-outside
        agreement (extent IoU), against the autoencoder decoding the true codes of the same cells"""
        fl.eval(); mr = np.random.default_rng(3); out = {}
        for c in scans:
            sc = VS[c]
            for r, ce in region_centres(sc, segs).items():
                ii, ss, cc = window(sc, W, mr, centre=ce); m_ = masked(sc, ii, ss, cc, mr)
                if m_ is None: continue
                v, ii2, ss2, hid = m_; z = mr.standard_normal((len(ii2), 64)).astype(np.float32); z[~hid] = v.z1[ii2][~hid]
                with torch.no_grad():
                    for k in range(E('SAMPLE_STEPS', 32)):
                        t = np.where(hid, k / E('SAMPLE_STEPS', 32), 1.0).astype(np.float32)
                        b = batch([(v, ii2, ss2, cc, z, t)], dev); b['zt'] = torch.tensor(z, device=dev)[None]
                        if fl.geo: b['ifeat'][0, torch.tensor(hid, device=dev)] = 0.0          # arm g: the hidden side's skin distances are not known
                        with torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'): vv = fl(b).float()[0].cpu().numpy()
                        z = np.where(hid[:, None], z + vv / E('SAMPLE_STEPS', 32), z)
                grid = grid_of(sc); idx = v.idx[ii2]; lo = idx.min(0); hi = idx.max(0) + 1
                box = tuple(slice(2 * a, 2 * b_) for a, b_ in zip(lo, hi)); vbox = tuple(slice(8 * a, 8 * b_) for a, b_ in zip(lo, hi))
                g = grid.copy(); ungroup_into(g, idx[hid], z[hid] * std + mean)
                pg = decode_grid(ae, torch.tensor(g[(slice(None),) + box]), dev=dev, amp=AMP).astype(np.int64); pr = decode_grid(ae, torch.tensor(grid[(slice(None),) + box]), dev=dev, amp=AMP).astype(np.int64)
                hm = np.zeros(pg.shape, bool)
                for a in idx[hid] - lo: hm[a[0] * 8:(a[0] + 1) * 8, a[1] * 8:(a[1] + 1) * 8, a[2] * 8:(a[2] + 1) * 8] = True
                tn = nodes_of(sc)[vbox].astype(np.int64)[:pg.shape[0], :pg.shape[1], :pg.shape[2]]; known = hm & (tn != NONE)
                tl = np.where(known, lot[np.minimum(tn, NT - 1)], -1); tb = known & (tl != OUTL) & (tl >= 0)
                def sc_(p):
                    pb = known & (p != OUTL); iou = float((pb & tb).sum() / max((pb | tb).sum(), 1)); ds = []
                    for u in np.unique(tl[tb]):
                        tt = tb & (tl == u)
                        if tt.sum() >= 10: ds.append(2 * (tt & (p == u)).sum() / (tt.sum() + ((p == u) & known).sum()))
                    return [round(float(np.mean(ds)), 4) if ds else None, round(iou, 4)]
                out['%s|%s' % (c, r)] = dict(hidden_tokens=int(hid.sum()), added_outside=int(len(ii2) - len(ii)), gen=sc_(pg), ae=sc_(pr))
        fl.train(); vals = [v for v in out.values() if v['gen'][0] is not None]
        return out, dict(n=len(vals), dice=float(np.mean([v['gen'][0] for v in vals])) if vals else None, extent_iou=float(np.mean([v['gen'][1] for v in vals])) if vals else None,
                         dice_ae=float(np.mean([v['ae'][0] for v in vals])) if vals else None, extent_iou_ae=float(np.mean([v['ae'][1] for v in vals])) if vals else None)
    def whole(sc, mode, srng):
        """normalised codes for every token of a scan, assembled as mode says, and the window that produced each"""
        N = len(sc.idx); Z = np.zeros((N, 64), np.float32); done = np.zeros(N, bool); A = np.zeros(0, np.int64); ST = E('SAMPLE_STEPS', 32)
        def gen(ii, ss, cc, hid):
            z = Z[ii].copy(); z[hid] = srng.standard_normal((int(hid.sum()), 64))
            with torch.no_grad():
                for k in range(ST):
                    b = batch([(sc, ii, ss, cc, z, np.where(hid, k / ST, 1.0).astype(np.float32))], dev); b['zt'] = torch.tensor(z, device=dev)[None]
                    with torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'): v = fl(b).float()[0].cpu().numpy()
                    z[hid] += v[hid] / ST
            return z
        if mode.startswith('sk'):                                                      # plan v9 4c: sketch alone, or sketch then fill at level s
            sk = SKV[sc.case]; u = bk.Union(sc, sk); KL = mode.split('~K')[1].split('@')[0] if '~K' in mode else '1'   # A12: passes of the sketch pass
            GW = mode.split('~W')[1].split('@')[0] if '~W' in mode else '0'                # plan v9 4g: guidance weight, or 'none' = the sketch without any shell
            if (sc.case, KL, GW) not in GSK:                                             # one generated sketch per scan, pass count and weight, shared by every level
                gr = np.random.default_rng(11); ii, ss, cc = bk.sketch_window(u, 10 ** 9, gr, full=SFULL, drop=GW == 'none'); z = gr.standard_normal((len(ii), 64)).astype(np.float32); fl.passes = []
                gw = 0.0 if GW == 'none' else float(GW); s0_ = np.zeros(0, np.int64)
                with torch.no_grad():
                    for k in range(ST):
                        tt_ = np.full(len(ii), k / ST, np.float32); b = batch([(u, ii, ss, cc, z, tt_)], dev); b['zt'] = torch.tensor(z, device=dev)[None]
                        if LOOP: b['K'] = torch.tensor([0 if KL == 'auto' else int(KL)], device=dev)
                        with torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'): v = fl(b).float()[0].cpu().numpy()
                        if gw:                                                           # v(shell) + w (v(shell) - v(no shell))
                            b = batch([(u, ii, s0_, cc, z, tt_)], dev); b['zt'] = torch.tensor(z, device=dev)[None]
                            with torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'): vu = fl(b).float()[0].cpu().numpy()
                            v = v + gw * (v - vu)
                        z = z + v / ST
                GSK[(sc.case, KL, GW)] = z
                if KL == 'auto': PASSES[sc.case] = float(np.mean(fl.passes))
            zs = sk['z1'] if 'true' in mode else GSK[(sc.case, KL, GW)]
            if mode.startswith('sketch_only'): return SKR.expand(zs, sk), np.zeros(N, np.int64), 1
            lev = float(mode.split('@')[1]); zn = (1 - lev) * np.random.default_rng(12).standard_normal(zs.shape).astype(np.float32) + lev * zs
            wins, own = bs.cover(sc, W, srng, A, 0)
            for q, (ii, ss, cc, _, nw) in enumerate(wins):
                iu = np.concatenate([ii, u.sk_ids]); z = np.concatenate([srng.standard_normal((len(ii), 64)).astype(np.float32), zn]); hid = np.r_[np.ones(len(ii), bool), np.zeros(u.Ns, bool)]
                with torch.no_grad():
                    for k in range(ST):
                        b = batch([(u, iu, ss, cc, z, np.where(hid, k / ST, lev).astype(np.float32))], dev); b['zt'] = torch.tensor(z, device=dev)[None]
                        with torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'): v = fl(b).float()[0].cpu().numpy()
                        z[hid] += v[hid] / ST
                kk = own[ii] == q; kk[nw:] = False; Z[ii[kk]] = z[:len(ii)][kk]
            return Z, own, len(wins)
        if mode.startswith('onion'):                                                   # outside in: ring by ring from the shell, each window given the rings already made (and the anchors)
            if mode == 'onion':
                A = bs.anchors(sc, bs.FRAC[1], bs.middle(sc), W // 2); ii, ss, cc = bs.anchor_pass(sc, W, srng, A); Z[A] = gen(ii, ss, cc, np.ones(len(ii), bool)); done[A] = True
            dep = bs.rings(sc); own = np.full(N, -1); nwin = 0
            for k in range(int(dep.max()) + 1):
                for (ii, ss, cc, _, nw) in bs.ring_windows(sc, W, srng, A, W // 2 if mode == 'onion' else 0, dep == k, ~done):
                    hid = ~done[ii]
                    if not hid.any(): continue
                    z = gen(ii, ss, cc, hid); keep = hid & (dep[ii] == k); keep[nw:] = False; Z[ii[keep]] = z[keep]; own[ii[keep]] = nwin; done[ii[keep]] = True; nwin += 1
            own[own < 0] = nwin; return Z, own, nwin
        if mode.startswith('spread'):
            A = bs.anchors(sc, bs.FRAC[1], bs.middle(sc), W // 2)
            if mode == 'spread_true': Z[A] = sc.z1[A]
            else: ii, ss, cc = bs.anchor_pass(sc, W, srng, A); Z[A] = gen(ii, ss, cc, np.ones(len(ii), bool))
            done[A] = True
        wins, own = bs.cover(sc, W, srng, A, W // 2 if mode in ('spread', 'spread_true') else 0)
        if mode == 'chain':                                                              # along the scan's longest direction, each window given what the earlier ones made
            ax = np.linalg.svd(sc.cen - sc.cen.mean(0), full_matrices=False)[2][0]; order = np.argsort([w[2] @ ax for w in wins]); own = np.full(N, -1)
            for q in order:
                ii, ss, cc, _, nw = wins[q]; hid = ~done[ii]
                if hid.any(): Z[ii[hid]] = gen(ii, ss, cc, hid)[hid]; own[ii[hid]] = q; done[ii] = True
            return Z, own, len(wins)
        for q, (ii, ss, cc, _, nw) in enumerate(wins):
            hid = ~done[ii]; z = gen(ii, ss, cc, hid); k = hid & (own[ii] == q); k[nw:] = False; Z[ii[k]] = z[k]
        return Z, own, len(wins)
    GSK = {}; PASSES = {}
    def whole_eval(scans, modes):
        fl.eval(); out = {}; kept = {}; wr = np.random.default_rng(4)
        for c in scans:
            sc = VS[c]; nodes = np.load(os.path.join(cdir, c + '.npz'))['nodes']; grid = np.load(os.path.join(kdir, c + '.npz'))['grid'].astype(np.float32)
            pr = decode_grid(ae, torch.tensor(grid), dev=dev, amp=AMP).astype(np.int64); sh = tuple(min(a, b) for a, b in zip(pr.shape, nodes.shape)); crop_ = tuple(slice(0, a) for a in sh)
            def up(tok):                                                                 # a per-token value on the voxel grid
                g = np.zeros(tuple(x // 2 for x in grid.shape[1:]), tok.dtype); g[tuple(sc.idx.T)] = tok
                return g.repeat(8, 0).repeat(8, 1).repeat(8, 2)[crop_]
            win = up(np.ones(len(sc.idx), bool)); tg = np.where(win, nodes[crop_].astype(np.int64), NONE); pr = pr[crop_]; sr = scores(pr, tg, U, lot, NL, NONE)
            tl = np.where(tg == NONE, -1, lot[np.minimum(tg, NT - 1)]); R_ = dict(tokens=len(sc.idx), dice_ae=float(np.mean(list(sr['dice'].values()))), pieces_ae=npieces(pr, win), pieces_truth=npieces(tl, win))
            for mode in modes:
                Z, own, nwin = whole(sc, mode, wr); g = grid.copy(); ungroup_into(g, sc.idx, Z * std + mean)
                pg = decode_grid(ae, torch.tensor(g), dev=dev, amp=AMP).astype(np.int64)[crop_]; sg = scores(pg, tg, U, lot, NL, NONE); both = sorted(set(sg['dice']) & set(sr['dice']))
                sm = up(bs.seams(sc, own)); kn = tg != NONE; okv = np.zeros(tg.shape, bool); okv[kn] = U[tg[kn], pg[kn]]
                R_[mode] = dict(windows=nwin, dice=float(np.mean([sg['dice'][k] for k in both])), set_acc=sg['set_acc'], pieces=npieces(pg, win), seam_share=float(sm[kn].mean()),
                                acc_seam=float(okv[kn & sm].mean()) if (kn & sm).any() else None, acc_inner=float(okv[kn & ~sm].mean()) if (kn & ~sm).any() else None)
                if '~Kauto' in mode and c in PASSES: R_[mode]['passes'] = PASSES[c]
                kept['%s|%s' % (c, mode)] = Z.astype(np.float16)
            out[c] = R_; log(arm, 'whole', c, {k: (round(v['dice'], 3), v['pieces']) if isinstance(v, dict) else v for k, v in R_.items()})
        fl.train(); mean_ = lambda f: float(np.mean([f(v) for v in out.values()]))
        summ_ = dict(n=len(out), dice_ae=mean_(lambda v: v['dice_ae']), pieces_ae=mean_(lambda v: v['pieces_ae']), pieces_truth=mean_(lambda v: v['pieces_truth']))
        for mode in modes: summ_[mode] = {k: float(np.mean([v[mode][k] for v in out.values() if v[mode].get(k) is not None])) for k in ('windows', 'dice', 'set_acc', 'pieces', 'seam_share', 'acc_seam', 'acc_inner', 'passes') if any(v[mode].get(k) is not None for v in out.values())}
        return out, summ_, kept
    class no_hint:
        """a covered copy seen without the hint (a character with no loose-part mask)"""
        def __init__(s, sc): s.__dict__.update(sc.__dict__); s.feat = sc.feat.copy(); s.feat[:, -1] = 0
    NSV = va[:: max(1, len(va) // E('NSV', 8))][:E('NSV', 8)]
    GRAT, GLAM = float(os.environ.get('GRATIO', 0.5)), float(os.environ.get('GLAM', 0.01))
    if GRP and (c0 is None or c0.get('arm') != arm):                                      # plan v9 4f: merge thresholds, stage by stage, by bisection on fixed noisy windows
        cr = np.random.default_rng(123); cal = []
        for _ in range(max(1, E('GCAL', 32) // B)):
            its = []
            for _ in range(B):
                sc = SC[cr.integers(len(SC))]; ii, ss, cc = window(sc, W, cr)
                t = draw(cr, len(ii)) if cr.random() < 0.5 else np.full(len(ii), draw(cr, 1)[0], np.float32)
                its.append((sc, ii, ss, cc, cr.standard_normal((len(ii), 64)).astype(np.float32), t))
            cal.append(batch(its, dev))
        def frac(j):
            u = h_ = 0
            with torch.no_grad(), torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'):
                for b_ in cal:
                    fl(b_); u += sum(g[j]['units'] for g in fl.gstats); h_ += sum(g[j]['hard'] for g in fl.gstats)
            return h_ / u
        fl.eval(); fl.tau[1] = 9.0
        for j in range(2):
            lo, hi = -1.0, 1.0
            for _ in range(E('GBIS', 12)):
                fl.tau[j] = (lo + hi) / 2; f_ = frac(j)
                if f_ > GRAT: hi = float(fl.tau[j])                                         # too many groups left: lower the bar
                else: lo = float(fl.tau[j])
            fl.tau[j] = (lo + hi) / 2; log(arm, 'group stage %d: threshold %.4f keeps %.3f of its units (target %.2f)' % (j + 1, float(fl.tau[j]), frac(j), GRAT))
        fl.train(); del cal
    GH = []; tt = time.time()
    if dev == 'cuda': torch.cuda.reset_peak_memory_stats()
    for step in range(s0, S + 1):
        if 'w' in flags: pick = rng.choice(len(SC), B, p=last / last.sum())
        else: pick = rng.integers(len(SC), size=B)
        items = []; FILLN = []; KS = []
        for j in pick:
            if HS and rng.random() < HS:
                j, h = HEAD[rng.integers(len(HEAD))]; sc = SC[j]; ii, ss, cc = window(sc, W, rng, centre=int(h[rng.integers(len(h))]))
            elif CS and CP[j] and rng.random() < CS:
                sc = CP[j][rng.integers(len(CP[j]))]
                if HINT and rng.random() < 0.5: sc = no_hint(sc)
                ii, ss, cc = window(sc, W, rng)
            elif TS and rng.random() < TS: sc = TC[rng.integers(len(TC))]; ii, ss, cc = window(sc, W, rng)
            else: sc = SC[j]; ii, ss, cc = window(sc, W, rng)
            hid = None
            if SKE:
                kind = int(rng.integers(3))                                               # plain, sketch window, fill window
                if kind:
                    u = bk.Union(sc, SKD[j])
                    if kind == 1: ii, ss, cc = bk.sketch_window(u, W, rng, full=SFULL, drop=GUID and rng.random() < GDROP); t = np.full(len(ii), draw(rng, 1)[0], np.float32); nf = 0
                    else: ii, ss, cc, nf = bk.fill_window(u, W, rng); t = np.r_[np.full(nf, draw(rng, 1)[0]), np.full(len(ii) - nf, rng.random())].astype(np.float32)
                    items.append((u, ii, ss, cc, rng.standard_normal((len(ii), 64)).astype(np.float32), t)); FILLN.append(nf); KS.append(int(rng.integers(1, E('LOOP_TRAIN', 4) + 1)) if LOOP and kind == 1 else 1); continue
                FILLN.append(0); KS.append(1)
            if SP:
                kind = int(rng.integers(3)); clean = None                              # plain, anchor pass, fill
                if kind: A_ = bs.anchors(sc, bs.draw_frac(rng), rng.integers(len(sc.idx)), W // 2)
                if kind == 1: ii, ss, cc = bs.anchor_pass(sc, W, rng, A_)
                if kind == 2: ii, ss, cc, clean, _ = bs.fill(sc, W, rng, A_)
                t = np.full(len(ii), draw(rng, 1)[0], np.float32)
                if clean is not None and not clean.all(): t[clean] = 1.0
                items.append((sc, ii, ss, cc, rng.standard_normal((len(ii), 64)).astype(np.float32), t)); continue
            if MK and rng.random() < 0.5:
                r_ = masked(sc, ii, ss, cc, rng)
                if r_ is not None: sc, ii, ss, hid = r_
            t = draw(rng, len(ii)) if rng.random() < (0.0 if 'o' in flags else 0.5) else np.full(len(ii), draw(rng, 1)[0], np.float32)
            if hid is not None and rng.random() < 0.5: t[~hid] = 1.0                    # completing: the visible side is known
            items.append((sc, ii, ss, cc, rng.standard_normal((len(ii), 64)).astype(np.float32), t))
        DP = LF and rng.random() < 0.5                                                    # latent forcing: a detail step
        if DP:
            for q, it in enumerate(items): it[5][:] = (1.0 - BETA * rng.random(len(it[1]))).astype(np.float32)
        b = batch(items, dev); m = b['mask_i'].clone()
        if LOOP: b['K'] = torch.tensor(KS, device=dev)
        if LF:
            N_ = b['zt'].shape[1]; X1 = np.zeros((len(items), N_, 512 * DBITS), np.float32); TV = np.zeros((len(items), N_), np.float32)
            for q, (sc, ii, *_r) in enumerate(items):
                X1[q, :len(ii)] = to_bits(np.asarray(sc.det[np.sort(ii)])[np.argsort(np.argsort(ii))]).reshape(len(ii), -1)
                if DP: TV[q, :len(ii)] = rng.random(len(ii)) if rng.random() < 0.5 else rng.random()
            x1 = torch.tensor(X1, device=dev); tv = torch.tensor(TV, device=dev)[..., None]
            b['xt'] = (1 - tv) * torch.randn_like(x1) + tv * x1; b['tv'] = tv[..., 0]; kb = (x1 != 0) & b['mask_i'][..., None]
            if DP: m &= torch.zeros_like(m)                                                # codes at or near clean: their velocity target is noise
        if SP: m &= b['t'] < 1
        if SKE:                                                                           # fill windows: no loss on the sketch context
            for q, nf in enumerate(FILLN):
                if nf: m[q, nf:] = False
        if 'f' in flags:
            for q, (sc, ii, *_r) in enumerate(items): m[q, :len(ii)] &= torch.tensor(~sc.flag[ii], device=dev)
        with torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'): v = fl(b)
        per = ((v.float() - b['v']) ** 2).mean(-1); loss = per[m].mean() if m.any() else v.sum() * 0.0; lf = loss.item(); extra = ''
        if GRP:                                                                           # HiT eq. 4 (H-Net's ratio loss), per stage, counts over the whole batch
            fr = []
            for j in range(2):
                u = sum(g[j]['units'] for g in fl.gstats); fh = sum(g[j]['hard'] for g in fl.gstats) / u; fs = sum(g[j]['soft'] for g in fl.gstats) / u
                loss = loss + GLAM * (1 + (fh - GRAT) * (fs - GRAT) / (GRAT * (1 - GRAT))); fr.append(fh)
            GH.append(fr); extra += ' groups %.3f / %.3f' % tuple(np.mean(GH[-250:], 0))
        if LF:
            ld = (((fl.detail.float() - x1) / (1 - tv).clamp(min=1 / 3)) ** 2)[kb].mean()
            if m.any(): LV['c'].append(lf)
            LV['d'].append(ld.item())
            if LV['lam'] is None and step - s0 >= 500: LV['lam'] = float(np.mean(LV['c']) / max(np.mean(LV['d']), 1e-6)); log(arm, 'detail weight', round(LV['lam'], 4), '(running code loss %.4f, detail loss %.4f)' % (np.mean(LV['c']), np.mean(LV['d'])))
            lam_v = LV['lam'] if LV['lam'] is not None else float(np.mean(LV['c']) / max(np.mean(LV['d']), 1e-6)) if LV['c'] else 1.0
            loss = loss + lam_v * ld; extra += ' detail %.4f%s' % (np.mean(LV['d'][-250:]), ' (detail step)' if DP else '')
        if AL:
            tg = torch.zeros(v.shape[0], v.shape[1], ck['d'], device=dev)
            for q, (sc, ii, *_r) in enumerate(items): tg[q, :len(ii)] = torch.tensor(sc.al[ii].astype(np.float32), device=dev)
            with torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'): pa = fl.align(fl.mid)
            la = -torch.nn.functional.cosine_similarity(pa.float(), tg, -1)[b['mask_i']].mean(); loss = loss + 0.5 * la; extra += ' align %.3f' % la.item()
        if DL:
            z1h = b['zt'] + (1 - b['t'])[..., None] * v.float(); ld = []
            for q, (sc, ii, *_r) in enumerate(items):
                for c, L in crops(sc, ii, rng):
                    T = (z1h[q, L] * STD_t + MEAN_t).view(4, 4, 4, 8, 2, 2, 2).permute(3, 0, 4, 1, 5, 2, 6).reshape(1, 8, 8, 8, 8)
                    nd = nodes_of(sc)[c[0] * 8:c[0] * 8 + 32, c[1] * 8:c[1] * 8 + 32, c[2] * 8:c[2] * 8 + 32].astype(np.int64)
                    with torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'): lg = ae.decode(T)
                    ld.append(set_loss(lg, torch.tensor(nd, device=dev)[None], Ut, NONE))
            if ld:
                ld = torch.stack(ld).mean()
                if LAM[0] is None: LAM[0] = lf / max(ld.item(), 1e-6); log(arm, 'decoded-label weight', round(LAM[0], 4), '(flow loss %.4f, label loss %.4f at the first step)' % (lf, ld.item()))
                loss = loss + LAM[0] * ld; extra += ' labels %.3f' % ld.item()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(fl.parameters(), 1.0); opt.step(); sched.step(); hist.append(loss.item())
        if 'w' in flags:
            pw = ((per * m).sum(1) / m.sum(1).clamp(min=1)).detach().cpu().numpy()
            for q, j in enumerate(pick): last[j] = max(float(pw[q]), 1e-6)
        if step % 250 == 0 or step == s0:
            log(arm, 'step %d loss %.4f%s | %.3f s/step | peak %.1f GB | RAM %.1f GB | %.1fM' % (step, np.mean(hist[-250:]), extra, (time.time() - tt) / (step - s0 + 1), peak(), ram(), npar / 1e6))
        if step % EV == 0 or step == S:
            vhist.append((step, val_loss())); _, sm, _ = sample_eval(NSV); shist.append((step, sm))
            log(arm, 'step %d held-out loss %.4f | sampled Dice %.3f, coarse %.3f (autoencoder %.3f) | RAM %.1f GB' % (step, vhist[-1][1], sm['all']['dice'] or 0, sm['all'].get('dice_coarse') or 0, sm['all']['dice_ae'] or 0, ram())); save(step)
            if LF: log(arm, 'step %d pieces %.0f (autoencoder on true codes %.0f, truth %.0f) | detail from true codes: Dice %.3f, pieces %.0f' % (step, sm['all']['pieces'], sm['all']['pieces_ae'], sm['all']['pieces_truth'], sm['all']['true_detail_dice'], sm['all']['true_detail_pieces']))
    if os.environ.get('GEN_CHAR'):                                                        # generate only: a character's whole body (elf_body.py input), no training or scoring
        gen_char(os.environ['GEN_CHAR'], whole, add_depth, lambda s_: fit_feat(canon(s_, 'char')), ae, out, mean, std, segs, dev, AMP, log, arm); return
    save(S); res, summ, kept = sample_eval(va[:E('NFINAL', len(va))], keep=True)   # NFINAL: fewer final scans (smoke only)
    np.savez_compressed(os.path.join(out, 'samples.npz'), **kept)
    cv = [c for c in va[:E('NFINAL', len(va))] if c in VC]; EXTRA = {}
    for nm, h in ([('cov', True), ('cov_nohint', False)] if HINT else [('cov', True)]) if cv else []:
        r_, s_, _ = sample_eval(cv, cov=True, hint=h); EXTRA['final_' + nm] = s_; EXTRA['windows_' + nm] = r_
        log(arm, nm, 'Dice %.3f | cover decoded as tissue %.3f (autoencoder %.3f) on %.1f L cover' % (s_['all']['dice'] or 0, s_['all']['cover_tissue_share'], s_['all']['cover_tissue_share_ae'], s_['all']['cover_ml'] / 1000))
    if cv: _, EXTRA['final_plain_same_scans'], _ = sample_eval(cv)
    if TV:
        tw, ts_ = turn_eval(list(TV)[:E('NTURN', len(TV))]); EXTRA['final_turn'] = ts_; EXTRA['windows_turn'] = tw
        for q_ in ('cone', 'out'): log(arm, 'turned arms, %s: Dice %.3f, arm units %.3f (autoencoder %.3f / %.3f), pieces %.0f (truth %.0f) on %d crops' % (('inside the held-out cone' if q_ == 'cone' else 'outside the cone',) + tuple(ts_[q_][k_] or 0 for k_ in ('dice', 'dice_arm', 'dice_ae', 'dice_arm_ae', 'pieces', 'pieces_truth', 'n'))))
    if LF and summ['all'].get('detail_ladder'): log(arm, 'detail steps -> (Dice, pieces) from true codes', json.dumps(summ['all']['detail_ladder']))
    if E('MASKEVAL', 0) and (DY or DQ): log(arm, 'completion test skipped: y and q need the whole outline')
    if E('MASKEVAL', 0) and not (DY or DQ):
        mw, ms = mask_eval(va[:E('NFINAL', len(va))]); EXTRA['final_completion'] = ms; EXTRA['windows_completion'] = mw
        log(arm, 'completion: hidden-part Dice %.3f, extent IoU %.3f (autoencoder %.3f / %.3f) on %d windows' % (ms['dice'] or 0, ms['extent_iou'] or 0, ms['dice_ae'] or 0, ms['extent_iou_ae'] or 0, ms['n']))
    if SP or SKE or E('WHOLE', 0):
        SKM = ['sketch_only_true', 'sketch_only', 'sk_true@1'] + ['sk_gen@%g' % float(q) for q in os.environ.get('SKETCH_S', '1,0.9,0.75,0.5').split(',')] + ['indep']
        if GUID: SKM = ['sketch_only_true', 'sk_true@1', 'sketch_only~Wnone'] + [m_ % w_ for w_ in os.environ.get('GUIDE_W', '0,0.5,1,2').split(',') for m_ in ('sketch_only~W%s', 'sk_gen~W%s@1')] + ['indep']
        if LOOP: SKM = ['sketch_only_true', 'sk_true@1'] + [m_ % k_ for k_ in os.environ.get('LOOP_K', '1,2,4,8,16,auto').split(',') for m_ in ('sketch_only~K%s', 'sk_gen~K%s@' + os.environ.get('LOOP_S', '1'))] + ['indep']
        wo, ws, wk = whole_eval(va[:E('NWHOLE', 16)], (os.environ['WHOLE_MODES'].split(',') if os.environ.get('WHOLE_MODES') else ['spread', 'spread_true', 'spread_near', 'chain', 'indep', 'onion', 'onion_plain'] if SP else SKM if SKE else ['chain', 'indep', 'onion_plain'])); EXTRA['final_whole'] = ws; EXTRA['whole_scans'] = wo
        np.savez_compressed(os.path.join(out, 'whole.npz'), **wk); log(arm, 'whole scans', json.dumps(ws))
    R = dict(arm=arm, params=npar, d=d, layers=layers, flags=flags, train_scans=len(SC), steps=S, B=B, W=W, lr=LR, s_per_step=(time.time() - tt) / max(S - s0 + 1, 1), peak_gb=peak(),
             loss_last500=float(np.mean(hist[-500:])) if hist else None, val_loss_curve=vhist, sample_curve=shist, final=summ, windows=res, **EXTRA)
    json.dump(R, open(os.path.join(out, 'result.json'), 'w'), indent=1); log(arm, 'DONE', json.dumps(dict(params=npar, val_loss=vhist[-1][1], final=summ['all'], s_per_step=R['s_per_step'], peak_gb=R['peak_gb'])))

if __name__ == '__main__':
    try: import cc3d                                                                       # piece counts in the scoring
    except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'connected-components-3d'], check=True)
    repo = sys.argv[1] if len(sys.argv) > 1 else None; LOCAL = os.environ.get('LOCAL'); C_ = os.environ.get('COMMIT', 'main')
    if os.environ.get('GPUS') and not os.environ.get('ARM'):                             # only on the cards named (e.g. H100,A100,RTX PRO 6000): a silent fallback exits at once
        import torch; name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
        if not any(g.strip().lower() in name.lower() for g in os.environ['GPUS'].split(',')): log('GPU', name, 'is not one of', os.environ['GPUS'], '- not starting'); sys.exit(3)
    OUT = E('OUT', 't3_flow'); os.makedirs(OUT, exist_ok=True)
    if not os.environ.get('CODE_DIR'):
        os.makedirs('code/data', exist_ok=True); raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C_
        for f in ('tvae.py', 'body_ae.py', 'body_flow.py', 'body_covers.py', 'body_coords.py', 'body_mask.py', 'body_spread.py', 'body_sketch.py', 'body_turn.py', 'body_cache.py', 'body_depth.py', 'jobs/t3_encode_job.py', 'data/heldout_body_v1.json', 'data/body_template_v1.json', 'data/frame_flags_v1.json'): urllib.request.urlretrieve(raw + f, 'code/' + os.path.basename(f) if f.startswith('jobs/') else 'code/' + f)
        os.environ['CODE_DIR'] = os.path.abspath('code')
    sys.path.insert(0, os.environ['CODE_DIR'])
    if os.environ.get('ARM'):
        sp = json.load(open(os.path.join(OUT, 'split.json'))); arm_main(os.environ['ARM'], sp, os.path.join(OUT, os.environ['ARM'].replace(':', '_'))); sys.exit(0)
    CACHE, CODES = E('CACHE', 'body_cache_v1'), E('CODES', 'codes_t2')
    if LOCAL: cdir, kdir, aef = LOCAL, E('LOCAL_CODES', ''), E('AE', ''); depf = E('LOCAL_DEPTH', '') or None
    else:
        from huggingface_hub import snapshot_download, hf_hub_download
        root = snapshot_download(repo, repo_type='dataset', allow_patterns=[CACHE + '/*', CODES + '/*'] + ([os.environ['COV'] + '/*'] if os.environ.get('COV') else []) + ([os.environ['TURN'] + '/*'] if os.environ.get('TURN') else []) + ([os.environ['ARM_CACHE'] + '/*'] if os.environ.get('ARM_CACHE') else []), max_workers=16)
        cdir, kdir = os.path.join(root, CACHE), os.path.join(root, CODES); aef = hf_hub_download(repo, E('AE', 't2_ae/8_set_rk8/ae.pt'), repo_type='dataset')
        depf = hf_hub_download(repo, os.environ['DEPTH'], repo_type='dataset') if os.environ.get('DEPTH') else None
    st = json.load(open(os.path.join(kdir, 'stats.json')))
    tr, va = st['train'], st['val']
    if E('NTRAIN', 0): tr = tr[:E('NTRAIN', 0)]
    if E('NVAL', 0): va = va[:E('NVAL', 0)]
    covd = (E('LOCAL_COV', '') if LOCAL else os.path.join(root, os.environ['COV'])) if os.environ.get('COV') else None
    if covd and not LOCAL:                                                                # a copy that does not open, or lacks codes, is fetched once more (C3: one bad file stopped both arms)
        import zipfile; bad = []
        for f in sorted(os.listdir(covd)):
            if not f.endswith('.npz'): continue
            try: ok = zipfile.is_zipfile(os.path.join(covd, f)) and 'tok' in np.load(os.path.join(covd, f)).files
            except Exception: ok = False
            if not ok: bad.append(f)
        for f in bad:
            try: hf_hub_download(repo, os.environ['COV'] + '/' + f, repo_type='dataset', force_download=True)
            except Exception as ex: log('re-download failed', f, type(ex).__name__)
        log('covered copies checked', len(os.listdir(covd)), 'unreadable or without codes', len(bad), bad[:5])
    turnd = (E('LOCAL_TURN', '') if LOCAL else os.path.join(root, os.environ['TURN'])) if os.environ.get('TURN') else None
    armc = (E('ARM_CACHE_DIR', '') if LOCAL else os.path.join(root, os.environ['ARM_CACHE'])) if os.environ.get('ARM_CACHE') else None
    json.dump(dict(cdir=cdir, kdir=kdir, aef=aef, codes=CODES, cov=covd, turn=turnd, armc=armc, depth=depf, train=tr, val=va), open(os.path.join(OUT, 'split.json'), 'w'))
    arms = E('ARMS', '30m,30m:f,30m:w,30m:p,100m,300m').split(','); log('train', len(tr), 'val', len(va), 'arms', arms)
    done = set(); fl_ = []
    if repo and not LOCAL:
        from huggingface_hub import HfApi, hf_hub_download
        if os.environ.get('HEAVY'): import shutil; shutil.copy(hf_hub_download(repo, os.environ['HEAVY'], repo_type='dataset'), 'heavy.json')
        fl_ = HfApi().list_repo_files(repo, repo_type='dataset'); done = {a for a in arms if '%s/%s/result.json' % (OUT, a.replace(':', '_')) in fl_}
        for a in arms:
            f = '%s/%s/flow.pt' % (OUT, a.replace(':', '_'))
            if a not in done and f in fl_: hf_hub_download(repo, f, repo_type='dataset', local_dir='.'); log('checkpoint found for', a)
            elif a not in done and os.environ.get('INIT_FROM'):
                import shutil; src = os.environ['INIT_FROM'] % a.replace(':', '_') if '%s' in os.environ['INIT_FROM'] else os.environ['INIT_FROM']; p = hf_hub_download(repo, src, repo_type='dataset')
                os.makedirs(os.path.dirname(f), exist_ok=True); shutil.copy(p, f); log('starting', a, 'from', src)
        if done: log('already done (skipped):', sorted(done))
        if os.environ.get('GEN_CHAR') and not os.path.isdir(os.environ['GEN_CHAR']):        # a character's input folder in the repo (e.g. elf_body): fetched here, children get the local path
            for f in ('elf.npz', 'elf_meta.json', 'elf_depth.npz'): hf_hub_download(repo, os.environ['GEN_CHAR'] + '/' + f, repo_type='dataset', local_dir='.')
            os.environ['GEN_CHAR'] = os.path.abspath(os.environ['GEN_CHAR']); log('character input', os.environ['GEN_CHAR'])
    stop = threading.Event()
    def uploader():
        while not stop.wait(1200):
            if LOCAL or not repo: continue
            try:
                from huggingface_hub import HfApi
                HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='T3 checkpoint', ignore_patterns=['*.tmp'])
            except Exception as ex: log('upload failed', type(ex).__name__)
    threading.Thread(target=uploader, daemon=True).start()
    todo = [a for a in arms if a not in done]; PAR = E('PAR', 6)
    for g in range(0, len(todo), PAR):
        grp = todo[g:g + PAR]; log('starting', grp)
        ps = [subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__)] + sys.argv[1:], env=dict(os.environ, ARM=a)) for a in grp]
        log('finished', dict(zip(grp, [p.wait() for p in ps])))
    stop.set(); summ = {}
    for a in arms:
        f = os.path.join(OUT, a.replace(':', '_'), 'result.json')
        if os.path.exists(f): r = json.load(open(f)); summ[a] = dict(params=r['params'], val_loss=r['val_loss_curve'][-1][1] if r['val_loss_curve'] else None, final=r['final'], s_per_step=r['s_per_step'], peak_gb=r['peak_gb'])
    json.dump(summ, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    if repo and not LOCAL:
        from huggingface_hub import HfApi
        for k in range(5):
            try: HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='T3 summary', ignore_patterns=['*.tmp']); break
            except Exception as ex: log('upload retry', k, type(ex).__name__); time.sleep(60)
    log('SUMMARY', json.dumps(summ))
