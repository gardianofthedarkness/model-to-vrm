# Generator scaling test (T3) on the full body autoencoder (plan, 2026-12-05)

The full body autoencoder (T2, `t2_ae/`, 8 mm tokens, 8 channels) passed its check (val Dice 0.945, thin 0.874). Next
is the generator: the shell- and skeleton-conditioned flow transformer that writes the autoencoder's codes for a new
body. T3 picks its size and answers the side questions before the long run (T4). Plan v8 14.20 priced T3 as 300 scans,
5k steps, 30M / 100M / 300M; this plan updates that for the 8 mm autoencoder and fixes two weak points.

## What exists

- `body_flow.py` (T0, 38.5M at d 512 × 12 layers): interior tokens (noisy code, own noise level per token = diffusion
  forcing), shell tokens, skeleton tokens, one source token; windows of the W ≤ 4,000 nearest 16 mm tokens; velocity
  loss. T0 ran it end to end (L4, 0.35 s/step, 4.5 GB, batch 2).
- `body_cache_v1`: median 6,070 body tokens per scan at 16 mm, max 26,800 → a 4,000-token window covers about two
  thirds of a median scan; whole bodies come from several windows (diffusion forcing joins them).

## Design

1. **Codes: 2×2×2 grouping.** Each 16 mm token gets the 8 codes of its eight 8 mm sub-tokens concatenated (64 values),
   so the generator keeps today's token count (no 8× attention cost). Codes normalised per channel over training scans
   (as T0). Decoding: ungroup → T2 decoder → per-structure clean-up (largest piece etc., as chosen on validation).
2. **Code-space check first (gate, cheap).** A generator never hits codes exactly. Decode validation codes with noise
   added (0, 0.1, 0.2, 0.4 × each channel's spread; `code_fragility.py` idea) and score per structure. If thin
   structures collapse at small noise, the code space is hard to generate in and must be fixed before spending on
   generators (stronger KL, or noise during autoencoder training). Run inside the encode job.
3. **Data: all 1,074 training scans, not 300.** Cost is per step, not per scan (the codes are cached once). With 300
   scans a large model overfits first and the test would favour small models for the wrong reason; T4 trains on all
   scans, so T3 must too.
4. **Size picked from data, not from a fixed step count.** Arms 30M / 100M / 300M (d 512 × 10, d 768 × 14,
   d 1024 × 24). Each logs held-out loss on fixed validation windows every 1,000 steps. 5k steps under-trains the
   large model (large models start slower), so each arm runs 10k steps and the size is the one with the lowest held-out
   loss extrapolated to T4's compute budget (a power law fitted to each curve). Held-out loss is only a proxy, so every
   2,000 steps the arms also sample 8 validation windows from noise and score per-structure Dice against the truth,
   with the autoencoder's own reconstruction of the same window as the ceiling (as T0).
5. **Side arms on the 30M only, packed on the same A100 as parallel processes** (they are small):
   - partial data (plan rule 14.15): with vs without the pelvis-only scans; other regions must not drop;
   - E6, label filter: train on E3-filtered vs unfiltered labels; score on filter-clean scans;
   - E5, sampling: uniform vs loss-weighted scan sampling.
   Each is one 30M run beside the 30M baseline. They only change T4 if the gain is clear on held-out scans.

## Steps

| step | what | card | time | units |
|---|---|---|---|---|
| G0 | code: grouping + normalisation in `body_flow.Scan`, held-out loss + sampled-window scoring in a T3 job, resume as T2; local CPU test with tiny models | — | — | 0 |
| G1 | encode all 1,226 scans with T2 (codes cached on HF) + code-space check (gate) | Colab A100 | ~0.5 h | ~3 |
| G2 | smoke: each size 300 steps (step time, memory, loss going down, batch size that fits) | Colab A100 | ~0.3 h | ~2 |
| G3 | scaling arms, 10k steps each (30M + 3 side arms packed ~1.5 h, 100M ~1.5 h, 300M ~3.5 h) | Colab A100 | ~6.5 h | ~35 |
| G4 | scoring on CPU (curves, extrapolation, per-structure Dice of sampled windows) | Colab CPU | ~0.5 h | <1 |
| | **total** | | **~8 h** | **~40 (~$4)** |

Times scale from T0 (38.5M, 0.35 s/step on L4; an A100 ~2.5× faster) by parameters; uncertain by ~2× until G2 measures
them. Colab A100 ≈ 5.4 units/h (T2: 4.7 h, ~27 units). G2 re-costs G3 before it starts.

## After T3

T4: the full generator at the chosen size (~50k steps; plan v8 priced 100M ≈ 20 h ≈ 110 units, 300M ≈ 60 h ≈ 325;
re-costed from G3's measured step times and asked first), then T5 (scoring against the baselines, the elf's body with
input / output / overlay).

## Risks

- Code space too fragile (G1 gate fails): fix the autoencoder first (fine-tune with noise on codes, ~1 h A100).
- 64 values per grouped token are a harder target than 8: if the 30M cannot fit it at all, generate 8 mm tokens inside
  16 mm windows instead (8× tokens per window, smaller windows).
- Seams between windows are not judged in T3 (one window per sample); T4 checks them.

## G1 and G2 results (2026-12-05)

**G1 (codes, gate).** All 1,226 scans encoded with T2 (Colab T4, ~1.9 h; `codes_t2/` on HF). Code-space check on 12
validation scans, noise in units of each channel's spread → mean / median structure Dice: 0 → 0.932 / 0.968,
0.05 → 0.929 / 0.966, 0.1 → 0.922 / 0.960, 0.2 → 0.896 / 0.938, 0.4 → 0.772 / 0.820. Small code errors cost little
(0.1 → −0.01), so the gate passes and the autoencoder needs no fix first. First to break at 0.2–0.4: gas, C1/C4/C6.
Data: 1,074 train / 57 val / 89 test; 109 training scans are lower-body only (partial-data arm); 7% of training tokens
fall under the E3 filter (filter arm).

**G2 (smoke, Colab T4; no A100, L4 or H100 could be allocated all day).** Three bugs found and fixed before any
long run:
- the built-in transformer layer expanded the padding mask to (batch, heads, S, S), 3.3 GB at 4 × 7k tokens, and
  newer torch did the same inside its memory-efficient kernel: each window now runs alone without padding, so no
  mask is passed (outputs equal to the built-in layer within 1e-6); optional layer recompute (`CKPT`);
- evaluation cast whole-body label volumes to int64 (~1 GB each): only the window crop is cast now; peak RAM logged
  (6.2 GB of 12.7);
- the final evaluation samples all 57 val scans (~1 h per arm on a T4, ~6 min on an A100): `NFINAL` limits it for
  smoke runs.

| arm | steps | s/step (T4, recompute on) | peak GPU | held-out loss |
|---|---|---|---|---|
| 30M | 300 | 7.5 | 5.6 GB | 2.02 → 1.48 |
| 30M:f / :w / :p | 30 each | ~7 | 4.8–5.7 GB | → 1.90 / 1.88 / 1.90 |
| 100M | 30 | ~15 | 8.8 GB | → 1.93 |
| 300M | 1 | 37 | 10.8 GB, then out of memory (needs a 24 GB+ card) | — |

The whole path works: training, held-out loss, sampling, window decoding (autoencoder ceiling 0.953 on the sampled
windows; sampled Dice 0.01 at 300 steps, as expected this early). Attention over ~7k-token windows dominates the
cost (~12 TFLOP per step at 30M, more than the weights).

**G3 re-costed.** Size ratios measured: 100M ≈ 2.1× and 300M ≈ 5× the 30M step. The A100 step time is not measured
(no A100 today); from the T4 it is 0.3–0.9 s for the 30M (bf16 flash attention, no recompute). 10k steps per arm,
arms run one after another (one 7k-token window already fills the card, so packing gains little):

| | A100 hours | units (≈5.4/h) |
|---|---|---|
| 30M + 3 side arms | 3.3–10 | 18–54 |
| 100M | 1.8–5.3 | 10–29 |
| 300M | 4.2–12.5 | 23–68 |
| **G3 total** | **9–28** | **50–150** |

The plan priced G3 at ~35 units; the measured window cost puts it at 50–150. The first 15 minutes on an A100 narrow
this range before most of the cost is spent.

## G3 results: scaling arms (2026-12-06)

All arms 10k steps on Colab L4 / A100, scored on the final check: every one of the 57 validation scans, one 4,000-token
window per region centre (117 windows), sampled from noise (Euler, 32 steps), decoded by the T2 autoencoder. Intervals
are 95% paired bootstrap over windows (window noise only; one seed per arm).

| arm | sampled Dice | thorax | lumbar | pelvis | thighs |
|---|---|---|---|---|---|
| autoencoder (ceiling) | 0.944 | 0.941 | 0.944 | 0.951 | 0.945 |
| 30M | 0.192 [0.184, 0.200] | 0.158 | 0.195 | 0.240 | 0.230 |
| 100M | 0.259 [0.245, 0.272] | 0.202 | 0.256 | 0.341 | 0.328 |
| 300M | 0.299 [0.284, 0.316] | 0.233 | 0.285 | 0.399 | 0.392 |

- **Size helps, with shrinking returns:** 30M → 100M +0.067 [+0.061, +0.073]; 100M → 300M +0.041 [+0.037, +0.045].
- **Label filter (30M:f): no gain.** −0.003 [−0.005, −0.001] on the 83 windows of filter-clean scans. Not used in T4.
- **Loss-weighted scan sampling (30M:w): slightly worse,** −0.005 [−0.006, −0.003]. Not used in T4.
- **Without the 109 lower-body-only scans (30M:p):** thorax +0.011 [+0.008, +0.014], lumbar +0.008 [+0.004, +0.011],
  pelvis and thighs unchanged. Partial scans seem to cost the upper body a little: a possible failure of the
  partial-data rule (14.15), one seed only. To recheck in T4 (per-token region weights or a region token) before the
  head-only scans of the head/body merge are added.

## G4 results: where the generator fails (2026-12-06)

**Coarse vs fine.** The same 117 windows scored at each depth of the label tree (depth 1 = 11 groups such as bone,
muscle, organs; depth 9 = all 270 leaves):

| | depth 1 | 2 | 3 | 5 | 7 | 9 (leaves) |
|---|---|---|---|---|---|---|
| autoencoder | 0.981 | 0.952 | 0.940 | 0.945 | 0.944 | 0.944 |
| 30M | 0.520 | 0.353 | 0.267 | 0.241 | 0.198 | 0.192 |
| 100M | 0.557 | 0.395 | 0.314 | 0.304 | 0.267 | 0.259 |
| 300M | 0.578 | 0.421 | 0.341 | 0.340 | 0.309 | 0.299 |

The generator already misses the coarse layout (0.58 against 0.98), not only the fine labels. Most of the loss is
in the first three depths: which tissue goes where, not which named muscle.

**Diagnostics** on the 300M (every third final window, 39 windows; Dice at depths 1 / 3 / 9):

| test | depth 1 | depth 3 | leaves |
|---|---|---|---|
| Euler 32 steps (as G3) | 0.562 | 0.335 | 0.292 |
| Euler 128 steps | 0.558 | 0.332 | 0.289 |
| Heun 32 steps | 0.557 | 0.330 | 0.287 |
| without shell tokens | 0.351 | 0.245 | 0.235 |
| without skeleton tokens | 0.562 | 0.335 | 0.292 |
| one step from pure noise (t = 0) | 0.544 | 0.304 | 0.277 |
| one step from t = 0.10 / 0.25 / 0.50 | 0.690 / 0.830 / 0.912 | 0.468 / 0.653 / 0.794 | 0.421 / 0.613 / 0.784 |

- **The sampler is not the problem:** more steps or a second-order sampler change nothing.
- **The shell is used** (removing it drops coarse Dice from 0.56 to 0.35). Removing the skeleton tokens changes
  nothing, but this is not a real test: every token's segment frame already carries the skeleton.
- **Sampling equals one step from pure noise** (0.56 against 0.54): the model mostly predicts the average body for the
  shell and adds little in the later steps. With 10–25% of the true signal it reaches 0.69–0.83. This is underfitting,
  not a sampling or conditioning failure, so the cure is more training.

## G5 result: 300M trained longer (2026-12-06)

The 300M continued from its 10k checkpoint to 40k steps (a new one-cycle schedule over the added 30k steps), Colab A100
80 GB, 0.54 s/step, peak 27 GB, about 4.5 h (~60 units). Same final check as G3.

| | 300M, 10k steps | 300M, 40k steps |
|---|---|---|
| held-out loss | 0.377 | 0.301 |
| sampled Dice (leaves) | 0.299 | 0.381 |
| thorax / lumbar / pelvis / thighs | 0.233 / 0.285 / 0.399 / 0.392 | 0.307 / 0.364 / 0.489 / 0.488 |
| coarse (depth 1) | 0.578 | 0.627 |

- Better on 115 of 117 windows; every region +0.07 to +0.10.
- **Four times the steps gained twice what three times the size gained** (+0.082 against +0.041 for 100M → 300M).
  At this data size the generator is short of training, not of parameters.
- Held-out loss was nearly flat from 10k to 15k and the Dice gain came late, mostly while the learning rate decayed
  (30k–40k). T4 should be one long schedule, not stacked short runs.
- Results: `t3_flow_long/300m/` (checkpoint, result, samples) on the private HF dataset.

## Decision for T4

- **Size 300M.** 1B is not justified yet: the measured gain from training longer is larger, and a 1B step would cost
  about 3× on the same card.
- **Length: as long as the budget allows, one schedule.** Held-out loss was still falling at 40k (0.311 → 0.303 →
  0.301 over the last 10k). The next point to measure is about 100k steps (~15 A100 hours, ~200 units); asked
  and costed before it starts.
- **Data: the merged head and body set first** (plan-unify-head-body.md, U2–U4), so T4 trains once on the final label
  tree.
- No label filter and no loss-weighted sampling. The partial-data effect is rechecked inside T4.
- A side-by-side animation (truth, autoencoder, 30M, 100M, 300M at 10k and 40k, four validation windows) is kept only
  on the private HF dataset (`t3_flow/g4/anim/`), as no scan render goes into a report.

## G6 result: can the training make the generator sharper? (2026-12-07)

Question: the generator's output shatters although the units autoencoder decodes real codes cleanly. A decoding
check on one validation window (`decode_check.py`) showed that the codes form tight islands per unit (radius 0.32,
4.6 apart, nearest island right for 100% of single-unit cells, the same unit's island 0.12 apart between two bodies)
and that the generator's cells land on islands about as often as real cells do (42% vs 44% away from any island).
The difference is where: real in-between cells trace boundaries, the generator's are sprinkled through the window.

Test (Colab L4, `g6_flow/`): from the units 30M (`t3u_flow/30m`, 10k steps), 4,000 more steps three ways, each with a
fresh optimiser, scored on all 57 validation scans (130 windows):

| arm | Dice | pieces per window | held-out flow loss |
|---|---|---|---|
| truth | – | 372 | – |
| autoencoder on the true codes | 0.981 | 978 | – |
| control (`30m:n`) | 0.471 | 2,053 | 0.405 |
| alignment to the autoencoder encoder's features (`30m:na`, REPA) | 0.471 | 2,053 | 0.405 |
| decoded-label loss through the frozen decoder (`30m:nd`) | 0.424 | 4,790 | 0.463 |

- **Alignment: no effect.** The alignment reached cosine 0.97 within a few hundred steps: the encoder's token
  features (mean of the 8 cells, after its final norm) share one large direction, so the target was easy and taught
  nothing. A fair REPA test would need a centred or richer target; not pursued.
- **Decoded-label loss: worse** (Dice −0.047, pieces ×2.3). It asks every token's one-step clean estimate to decode to
  the right unit at every noise level; at high noise the right unit is not knowable, so the model learns confident
  guesses token by token, and sampling turns them into speckle. Commitment without agreement between neighbours adds
  noise.
- So per-token losses do not fix the confetti. What it needs is agreement across tokens: more training (G5: still
  underfit), a coarse layout decided first and details after, or generation that commits tokens in rounds
  conditioned on those already fixed (masked / discrete generation).
