# Finer tokens for the body autoencoder (plan, 2026-12-04)

Before the full body autoencoder (T2). Betti matching and clDice are dropped (topology test: clDice lowered Dice
0.851 → 0.778 and quadrupled extra holes; Betti matching too slow). Starting point: 64 channels, leaf-balanced crops,
curve head (`64:set:rk`, Dice 0.856, thin 0.688).

## What the grid check showed (20 validation scans, `grid_check.py`)

| Mean Dice | model (16 mm tokens) | truth on 4 mm grid | 8 mm | 16 mm |
|---|---|---|---|---|
| thin structures | 0.688 | 0.734 | 0.174 | 0.000 |
| all | 0.856 | 0.883 | 0.628 | 0.309 |

- The model already keeps ~4 mm detail inside 16 mm tokens; what is left is finer than 4 mm.
- Errors pile into tokens holding many structures (5–7 structures: 14 % voxels wrong; 1 structure: 0.1 %).
- 128 vs 64 channels gave no gain (rare-and-thin fix test): the number of latent values is not the limit; the
  spatial resolution the transformer and decoder work at is the likelier one.

Token counts per scan (validation mean):

| token size | grid | holding body | holding 2+ structures |
|---|---|---|---|
| 16 mm | 11,106 | 6,677 | 5,578 (84 %) |
| 8 mm | 88,848 | 48,185 | 25,573 (53 %) |
| 4 mm | 710,790 | 347,321 | 71,919 (21 %) |

Consequence for "uneven tokens": inside the body, 16 mm cubes are almost all busy (84 % hold 2+ structures), so
splitting only the busy 16 mm tokens saves little over even 8 mm tokens. The real savings are (a) dropping tokens that
are pure outside air (~46 % of the grid at 8 mm) and (b) unevenness one level finer, at 4 mm, where only 21 % of cubes
hold a boundary. So: **even 8 mm base inside the body, air skipped, and a finer upgrade only where boundaries are.**

## Design

1. **8 mm base tokens** (patch 4 voxels instead of 8). Latent values per volume kept equal to now: 8 channels per
   8 mm token = 64 per 16 mm cube. This isolates "finer spatial resolution" from "more latent values".
2. **Air skipped (deferred):** tokens whose cube is entirely outside the body would not be tokens (decoded as outside;
   exact rule, no threshold). It changes speed, not accuracy, so it is built only if the smoke shows 8 mm too slow.
3. **Crops:** same physical size as now (128 mm) = 16³ = 4,096 tokens, fewer after air is dropped; full attention
   with SDPA (flash), 3D rotary positions as now. Leaf-balanced crop sampling and the curve head kept.
4. **Finer upgrade (second step, only if thin structures are still capped) — where Ocula's idea comes in.**
   A fixed budget of 4 mm detail tokens per region, spent where the coarse reconstruction is unsure. Preferred route:
   a small learned "where to refine" scorer (Ocula's gaze, but taught by our own reconstruction error, not a language
   model teacher); simple baseline: every 4 mm cube holding a boundary (21 % of body cubes). Fallback if extra tokens
   cost too much: Ocula's warp — a fixed token count with the sampling grid stretched toward boundaries. Built for the
   generator's detail stage (diffusion forcing, region by region), after the full body autoencoder.
5. **Cheap side arm:** a deeper 2 mm refiner on the current 16 mm model (now one 3³ conv after the unpatchify). If this
   alone closes most of the thin gap, the decoder head was the bottleneck and 8 mm tokens may not be needed.

## Test (one Colab A100 run, two arms in parallel, then CPU scoring as for the topology test)

| arm | tokens | change | why |
|---|---|---|---|
| `64:set:rk` | 16 mm | none (done) | baseline |
| `64:set:rkf` | 16 mm | deeper 2 mm refiner | is the decoder head the limit? |
| `8:set:rk8` | 8 mm | 8 ch per token | is token resolution the limit? |
| `8:set:rk8f` | 8 mm | + deeper refiner | both |

Judged on thin- and rare-structure Dice, surface agreement, splits / holes (6 scans), with "neither" structures not
dropping; plus s/step and peak memory, which decide whether T2 can afford 8 mm.

Gate: smoke 300 steps per arm on the A100 first (step time, memory, loss going down; ~15 min). Full run only after.

## Cost (Colab A100, ~15 units/h)

| step | time | units |
|---|---|---|
| code + local CPU test (tiny crops) | — | 0 |
| smoke, 3 new arms × 300 steps | ~20 min | ~5 |
| full, 3 new arms × 10k steps | ~2–4 h (8 mm step time to be measured in smoke) | ~30–60 |
| CPU scoring | ~30 min | <1 |

## Risks

- 8 mm step time: attention cost grows with the square of tokens per crop (512 → up to 4,096). Estimated 2–4×
  slower per step; smoke measures it. If too slow: smaller crops (64 mm) or windowed attention.
- Generator downstream: ~48k body tokens per scan at 8 mm (vs 6.7k) — fine for region-by-region generation, too many
  for one full-attention pass. The 16 mm codes could stay as the generator's first stage, 8 mm as the detail stage.
- Reconstruction tiling (`reconstruct`) and the saved prediction format need the patch size as a parameter.

## Before the first full body training (T2)

Data steps D1–D5 and T0/T1 are done (body cache, held-out sets, design tests). What is left:
1. This test: smoke → full run → CPU scoring → pick 16 mm or 8 mm tokens, refiner on or off.
2. Clean-up per structure (largest piece / filled holes), chosen on validation from the scores the CPU scoring
   already computes — replaces the dropped topology losses for stray pieces.
3. Re-cost T2 with the chosen tokens (plan v8 14.20 priced it at A100 ~5 h, ~27 units for 16 mm) and ask.
The 4 mm detail step and the learned "where to refine" scorer come after T2, with the generator's detail stage.

## Result (full run t1d_ae, Colab A100, 10k steps, 3 arms in parallel; CPU scoring, 2026-12-04)

Validation, 20 scans, 2,091 structure rows (mean Dice / surface agreement / share missed):

| arm | all | thin (≤11 mm) | rare | neither | s/step* | peak GB |
|---|---|---|---|---|---|---|
| `64:set:r` crops only | 0.851 / 0.906 / 1.8 % | 0.679 / 0.785 / 6.6 % | 0.879 | 0.914 | — | — |
| `64:set:rk` curve head | 0.856 / 0.913 / 1.7 % | 0.688 / 0.798 / 6.1 % | 0.883 | 0.916 | 0.35 | 7.5 |
| `64:set:rkf` deeper refiner | 0.843 / 0.896 / 2.4 % | 0.658 / 0.760 / 8.7 % | 0.868 | 0.914 | 0.49 | 8.1 |
| **`8:set:rk8` 8 mm tokens** | **0.902 / 0.951 / 0.9 %** | **0.786 / 0.882 / 3.1 %** | **0.908** | **0.948** | 0.56 | 10.5 |
| `8:set:rk8f` 8 mm + refiner | 0.887 / 0.938 / 1.1 % | 0.749 / 0.847 / 3.8 % | 0.904 | 0.939 | 0.56 | 11.0 |

*three arms sharing one GPU; relative only.

- Token resolution was the limit: 8 mm tokens at the same latent values per volume lift thin structures +0.10 Dice,
  halve missed structures; 83 structures better by >0.05, 3 worse (erector_spinae_right, obturator_internus_left most).
- The deeper refiner hurts on both token sizes → dropped.
- Pieces (6 scans): 8 mm halves extra holes (rows with holes 38 % → 17 %, holes 1,686 → 735) and fewer rows split
  (22 % → 17 %), but more specks (islands per row 32 → 53, 92 % ≤ 5 voxels).
- Clean-up per structure, picked on half the scans and scored on the other half: largest piece mostly
  (`lcc` ~60 % of rows); 8 mm all 0.902 → 0.908, thin 0.786 → 0.798. Keep it as the default post-step.

Choice for T2: **8 mm tokens, 8 channels, curve head, leaf-balanced crops, no deeper refiner, per-structure clean-up.**
The generator need not see 8× more tokens: the 2×2×2 block of 8 mm codes in one 16 mm cube is 64 values, the same size
as today's 16 mm token, so the generator can keep 16 mm tokens and the decoder still works at 8 mm.

## Full body autoencoder (T2) result (Colab A100, 2026-12-05)

`8:set:rk8` on all 1,074 training scans, 50k steps, 0.34 s/step, 10.6 GB peak, ~4.7 h. Held-out loss (64 fixed val
crops) 0.426 at 2k → 0.082 at 24k → 0.0657 at 50k, flat over the last ~6k steps: the length was about right.
Private repo `t2_ae/` (model, val reconstructions, CPU scores, `check/`).

| validation (mean Dice / surface / missed) | 16 mm curve head | 8 mm, 10k steps | **T2** |
|---|---|---|---|
| same 20 scans, all | 0.856 / 0.913 / 1.7 % | 0.902 / 0.951 / 0.9 % | **0.947 / 0.974 / 0.5 %** |
| thin (≤11 mm) | 0.688 | 0.786 | **0.879** |
| rare | 0.877 | 0.904 | **0.951** |
| all 57 scans, all / thin | — | — | 0.945 / 0.874 |

- Clean-up per structure (2-fold over scans): all 0.945 → 0.950, thin 0.874 → 0.887; largest piece picked most.
- Pieces (6 scans) vs the 10k-step 8 mm arm: rows with holes 16 % → 8 %, split 13 % → 10 %, islands 71 → 52 per row
  (98 % specks).
- Volume: median reconstructed/true 0.99; 91 % of structure-scans within ±10 %. Exceptions are stray pieces: left
  quadratus lumborum, erector spinae and obturator internus come out ~2× (spill into fat) with median Dice 0.54–0.63;
  the largest-piece clean-up brings them to 0.92 / 0.94 / 0.98. Right psoas 1.45× (median 0.81), not fixed by clean-up.
- **Pass mark vs the head model's per-compartment autoencoder scores** (MARROW-VAE-S1.1-t16: brain 0.99, skull 0.89,
  spine 0.80, airway 0.69, fat layer 0.69, other bone 0.41; tissue VAE: air 0.79, thin fat 0.41): body brain 0.995
  (median), skull 0.98, cervical vertebrae 0.93–0.96, trachea 0.98, gas 0.83, subcutaneous fat 0.98, other fat 0.95.
  Eyes are not labelled in the body data. Only 2 of 222 structures have median Dice below 0.69, both seen in a single
  validation scan (right biceps femoris short head 0.14, right longus colli 0.25). **Passed.**
