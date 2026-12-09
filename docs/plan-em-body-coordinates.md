# Plan: body coordinates and EM completion (2026-12-07, for review)

**Why.** The generator's confetti is not made by the decoder, by the code space, or by the window's cut edge
(`decode_check.py`, G6, the window-edge check: the generator's stray share is 2.4x the autoencoder's at every
distance from the cut). It is a lack of agreement between neighbouring tokens. MARROW, the same kind of model, makes
coherent heads because every training item is the whole object in one canonical frame. The body generator sees
random windows of partial scans whose only position is relative to a random window centre. Every CT is an open tube
network (`body_topology.py`: 0 of 1,226 scans closed, 99% one piece, 630 a plain cylinder), so the data can never
show a whole body directly. Two ideas from the literature on learning complete objects from incomplete data:

- **Body coordinates** (atlas placement as in body-part regression, arXiv 2501.13071): every token of every scan gets
  one position in a canonical body, whatever the scan covers.
- **EM completion** (Rozet et al. NeurIPS 2024; DiffPuter 2024; Zhou et al. ICLR 2026): the current model completes
  each partial scan; the next model trains on the completed, whole regions; repeat while the completions improve.

The shell is local (each shell token describes only its own cell's skin and how much of it was seen), so an open
contour needs no special handling: cut ends carry no shell and are marked as partly known, as today.

## Steps

**E0. Canonical body coordinates (CPU, local).**
- A template body from the data: the median position and axes of every bone segment (head, neck, thorax, lumbar,
  pelvis, girdles, humeri, femora; later the C4 limb segments), all expressed in the pelvis-spine chain so scans of
  any coverage can be placed. Segment sizes from the median bone lengths.
- Each token's body coordinate: its position in its nearest segment's frame (already in the cache as `segpos`),
  scaled by that scan's segment size and placed in the template segment. One number triple per token, the same
  meaning in every scan.
- **Gate:** organ and bone centroids (liver, kidneys, bladder, heart, vertebrae) land closer together across scans in
  body coordinates than in window-relative or scanner coordinates (spread in cm, on all scans holding them).

**E1. Body-coordinate forcing (Colab L4, ~2 h).** The generator's position input becomes the body coordinate instead
of the offset from a random window centre (segment and segment-frame inputs stay). 30M from `t3u_flow/30m`, 4,000
steps, fresh optimiser, against G6's control (`g6_flow/30m_n`). Scored on Dice and pieces per window (the G6 numbers),
plus the slice picture. This alone may give much of MARROW's "known place" effect.

**E2. Completion skill (Colab L4, ~1-2 h).** For EM the model must outpaint: generate body *and* outside beyond a
cut, where there is no shell. Training gets shell masking: in some windows the shell tokens of one region are
hidden while its codes stay targets, so the model learns to continue the body past a cut from its neighbours and
the body coordinates. **Gate:** on validation scans with a region hidden (e.g. the thighs below the pelvis), the
generated region's Dice and body extent against the truth, and the visible part unchanged.

**E3. EM round 1 (A100 / H100; costed and asked first).**
- E-step: every training scan is extended in the canonical body by one region beyond each cut (not to a whole body
  at first), and the model generates the new cells (visible tokens held fixed, as diffusion forcing allows). The
  completed labels are re-encoded by the units autoencoder.
- M-step: train on the extended scans, real tokens and completed tokens both as targets, the completed ones with a
  weight that the data sets (their share, so real data keeps its weight).
- **Gate:** validation Dice and pieces against E1, the generated regions not drifting from the truth on validation
  scans that hold them. Further rounds and whole-body items only if round 1 helps.

## Cost

| step | where | time | units |
|---|---|---|---|
| E0 template and coordinates | local CPU | ~1 h | 0 |
| E1 body-coordinate arm | Colab L4 | ~2 h | ~4 |
| E2 shell masking + completion test | Colab L4 | ~1-2 h | ~3 |
| E3 E-step (1,074 scans, ~1 region each) + M-step | A100 / H100 | ~5-8 h | ~30-45, asked before |

## Not done here

Whole bodies in one sequence (~18k tokens: after E3 if it helps), shape-only priors for the missing skin, the
covers (C3) and limbs (C4) on top of this (they join once the recipe is fixed).

## E1b + E2 result (2026-12-08)

Three 30M arms trained from scratch side by side, 14k steps each, on the same data and seeds (Colab, `e1b_flow/`):
the control on scanner positions (`30m:x`), body coordinates as the position input (`30m:b`, E1), and body
coordinates plus masked completion windows (`30m:bm`, E2). Scored on 130 validation windows (26 scans × 5 regions).

| arm | Dice | pieces per window | held-out flow loss | completion: hidden-part Dice | completion: body extent IoU |
|---|---|---|---|---|---|
| truth | – | 372 | – | – | – |
| autoencoder (ceiling) | 0.981 | 978 | – | 0.979 | 0.999 |
| control (`x`) | 0.479 | 2,080 | 0.406 | 0.372 | 0.639 |
| body coordinates (`b`) | 0.475 | 2,079 | 0.402 | 0.330 | 0.637 |
| body coordinates + completion (`bm`) | 0.458 | 2,416 | 0.431 | **0.456** | **0.896** |

- **E1, body coordinates: no effect.** Dice, pieces and loss match the control in every region (head, thorax, lumbar,
  pelvis, femur within ±0.015). The scanner position was not what the model lacked; dropped as a confetti fix. Kept
  as the frame for completion (EM needs a shared body frame to say where a missing region goes).
- **E2, completion: gate passed.** With one side of a cut hidden (no shell), the models trained only on full windows
  cannot tell where the body ends (extent IoU 0.64: they fill the outside with tissue or stop short); the masked
  model continues the body to 0.90 and its tissue to Dice 0.456, close to its full-shell Dice. So the model can
  outpaint past a cut, which the EM step needs.
- **Its price:** on ordinary full-shell windows the masked model is a little worse (Dice −0.02, pieces +16%, loss
  +0.025), as half of its windows were masked and it saw fewer plain ones in the same 14k steps.
- **The confetti is untouched by both.** Every arm sits at 2,100–2,400 pieces per window against 372 in the truth and
  978 for the autoencoder (slice pictures: `E:/interior_data/e1b/pics/`, coronal slices of two validation windows).
  Neither the position input nor completion training makes neighbouring tokens agree.

## E1c result (2026-12-08): four times the steps

Both arms 30M from scratch, 56k steps, 130 validation windows (truth 372 pieces per window, autoencoder 978).

| arm | Dice 14k | Dice 56k | pieces 14k | pieces 56k |
|---|---|---|---|---|
| plain (`30m:x`) | 0.479 | 0.556 | 2,080 | 1,411 |
| body coordinates + completion (`30m:bm`) | – | 0.536 | 2,416 | 1,548 |

Completion test at 56k (one region's shell hidden): `bm` extent IoU 0.93, Dice 0.56; the plain model 0.63 and 0.39.

- Training length removes about a third of the shattering and lifts Dice by 0.08. It does not reach the autoencoder's
  floor, and the curve had flattened by the end of the schedule.
- Body coordinates still give no gain on ordinary generation; the completion skill holds and improves with steps
  (extent IoU 0.90 to 0.93), which is what the EM round needs.
- Next: the recipe steps A1 to A9 of `interior-model-plan-v9.md`; A6 and A7 are tried on this run's `bm` model.
- Pictures: `E:/interior_data/c4/e1c/{pelvis,thorax}_14k_vs_56k.png`. Results: `e1c_flow/` in the private dataset.
