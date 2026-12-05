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
