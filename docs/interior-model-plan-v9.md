# Interior model: design v9 (the generator recipe)

**Status, 2026-12-10. Stages 0 to 2 done (results in section 5); the recipe for the long run is rotary + noise-heavy
(A1 `r`, A4 `h`) with one noise level only in its mixed form (A3); next: the decoder (A8) and a whole-body first
sketch for A7. First drafted 2026-12-08.** v8
([archive/interior-model-plan-v8.md](archive/interior-model-plan-v8.md)) was the last numbered plan. Since 2026-12-05
the plan has lived in topic documents: [plan-generator-scaling.md](plan-generator-scaling.md),
[plan-unify-head-body.md](plan-unify-head-body.md), [plan-body-compartments.md](plan-body-compartments.md),
[plan-em-body-coordinates.md](plan-em-body-coordinates.md). v9 does for them what v8 did for v7: it keeps everything
that still holds and replaces one part, the way the generator is built and trained.

**What changed and why.** The body generator is the v8 design (shell-conditioned flow matching over autoencoder codes)
scaled to the full body. Its output shatters: a window that holds 372 separate pieces in the truth, and 978 after the
autoencoder alone, comes out of the generator with about 2,080. Six tests aimed at this have now failed or passed
without touching it (section 1). On 2026-12-08 the Atlas paper (World Labs, "Atlas: Autoregressive View Synthesis from
Reconstruction to Generation") was read against our code. Atlas has no shattering fix as such; its clean output comes
from a set of standard recipe parts, and our generator lacks most of them (section 2). v9 adopts those parts, tested
one at a time on the small model before any long run (sections 3 to 5).

## 1. Where the generator stands (measured)

All on the units autoencoder (`t2u_ae/8_set_rk8`, Dice 0.98), 4,000-token windows, 130 validation windows.

| | Dice | pieces per window |
|---|---|---|
| truth | – | 372 |
| autoencoder on the true codes | 0.981 | 978 |
| 30M generator, 14k steps (E1b control) | 0.479 | 2,080 |
| 30M generator, 56k steps (E1c control) | 0.556 | 1,411 |

What has been ruled out, with the test that did it:

| suspected cause | test | result |
|---|---|---|
| sampler (steps, order of the solver) | G4: Euler 128, Heun 32 | no change |
| shell not used | G4: without shell tokens | coarse Dice 0.56 → 0.35, so it is used |
| decoder or code space | G1 code-noise gate, `decode_check.py` | codes are tight islands; decoder is clean on real codes |
| window cut edge | window-edge check | stray share 2.4× the autoencoder's at every distance from the cut |
| per-token training losses | G6: alignment, decoded-label loss | no effect; worse (4,790 pieces) |
| which position is fed in | E1: body coordinates | no effect (2,079 against 2,080) |
| partial windows | E2: completion training | completion works (extent IoU 0.64 → 0.90); pieces unchanged |

What has helped: **size a little, steps more** (G5: four times the steps gained twice what three times the size
gained). G4 also showed that a full sample is barely better than one step from pure noise (coarse Dice 0.56 against
0.54): the model decides little after its first step.

**E1c (finished 2026-12-08): four times the steps.** The same 30M model at 56k steps: Dice 0.479 to 0.556, pieces
2,080 to 1,411. A third of the shattering goes with training length alone, but 1,411 is still well above the
autoencoder's 978, and the gain had flattened by the end (validation loss 0.3164 to 0.3161 over the last 4k steps, as
the learning rate ran out). The body-coordinate + completion arm ends at Dice 0.536 and 1,548 pieces, behind the plain
arm at both lengths; on the completion test it reaches extent IoU 0.93 and Dice 0.56 on a hidden region, against 0.63
and 0.39 for the plain model. So steps help and are not the whole answer: the recipe steps below are still needed,
and every long run should be at least this long. Results: `e1c_flow/` in the private dataset.

**Diagnosis carried into v9.** The confetti is a lack of agreement between neighbouring tokens (G6), in a model that
is underfitted (G5) and does its work in the first step from noise (G4).

## 2. What Atlas does that we do not

Checked against `body_flow.py` and `jobs/t3_flow_job.py` on 2026-12-08. Atlas generates 2D views, not volumes; the
parts below do not depend on that.

| # | Atlas | ours today |
|---|---|---|
| 1 | Position enters every attention layer as a rotation of queries and keys (rotary), so a score depends on the offset between two tokens; queries and keys normalised | Absolute position as random Fourier features, added once at the input |
| 2 | Averaged weights (EMA) for sampling | Raw weights |
| 3 | One noise level for everything being generated, clean context (teacher forcing); beat per-piece noise 0.311 to 0.319 | Half the steps give every token its own noise level; plain sampling never does |
| 4 | Noise levels drawn towards the noisy end, more so with more tokens; pure noise 10% of the time | Uniform; pure noise almost never trained |
| 5 | Predicts the clean token; loss weighted towards the nearly clean end | Predicts velocity, unweighted loss |
| 6 | Guidance (2.5) on the conditions, trained with condition dropout | None |
| 7 | Coarse first, then fill in: far-apart pieces first, the rest between finished ones | All tokens of a window at once; windows not yet joined |
| 8 | Strong convolutional decoder | Our autoencoder alone leaves 978 pieces where the truth has 372 |
| 9 | A critic on the generator's own output (distillation) | None |

Atlas also confirms what G5 measured: its quality rises log-linearly with compute, and its ablation models (5B) train
130k steps.

## 3. The v9 recipe: steps A1 to A9

One step per Atlas technique, numbered as the rows of section 2. Each is a switch on the existing trainer. None is
adopted until its own test shows a gain. Details are written step by step, starting with A1 (section 4).

- **A1. Rotary position in 3D, in every layer.** Each attention head's channels are split into three groups for x, y
  and z; queries and keys are rotated by the token's position on the window's own grid and normalised. Aimed at the
  diagnosis directly: every layer can tell who its neighbours are. Grid positions only (decided 2026-12-09): Atlas's
  camera encoding (RICE) and a bone-frame or body-coordinate version of it are not adopted. RICE exists because Atlas's
  tokens lie in separate photographs that only the cameras relate; our tokens share one grid, scans lie alike in the
  scanner, and body coordinates as an input changed nothing (E1, E1c). Orientation is a question for posed bodies
  later, not for the shattering.
- **A2. Averaged weights. Noted, not adopted for now (decided 2026-12-09).** Atlas averages because its learning rate
  stays constant, so the weights never settle; its average spans about 5,000 steps of several hundred thousand, and it
  reports the average performing poorly after short runs. Our schedule already decays the rate to near zero (E1c's
  loss was flat over its last 4k steps) and our test runs are 14k steps. Revisit only if a long run uses a constant
  learning rate.
- **A3. One noise level per generated set.** Plain windows: one level for all tokens. Completion windows: clean
  visible tokens, one level for the hidden ones (as E2 already does half the time). Per-token noise is dropped from
  plain training. **This revisits v8 14.13** (Stage 2 by diffusion forcing); agreed 2026-12-09. Measured in the code:
  the sampler moves all tokens at one shared level, while half the training steps give every token its own level, a
  mixture sampling never produces and in which a noisy token can lean on a cleaner neighbour. One arm (flag `o`): the
  30M control trained with one level only, 14k steps, beside the A1 arms and against the same control (~3 units).
- **A4. Noise-heavy levels. On hold behind a measurement (decided 2026-12-09).** Atlas shifts training towards heavy
  noise because neighbouring pixels are redundant (medium noise is too easy on large pictures), and adds a share of
  pure noise because its logit-normal curve never reaches that end. The second reason does not apply: our levels are
  drawn evenly. The first is unknown for our codes. **Prior condition before any wiring:** on the E1c 56k model
  (`e1c_flow/30m_x`), no training: noise true windows up to a level, let the model denoise from there, decode, count
  pieces and Dice; repeat over a ladder of levels. Shattering that appears only from heavy noise supports A4;
  shattering from light noise too rules it out and points at the refinement steps (A3). If adopted, the shift and the
  pure-noise share come from held-out loss per noise level, not fixed by hand.
- **A5. Clean-token prediction. Tested before deciding (user, 2026-12-09).** The network outputs its guess of the
  clean code and the velocity is derived from it; the loss stays the velocity error, as in Atlas. Atlas follows JiT:
  a velocity contains the noise, which the network must reproduce value by value, while a clean code is structured.
  Our tokens are small (64 values against a width of 512), which argues against a gain; a possible link to the
  shattering argues for a test: noise a small model fails to remove is independent from token to token, and
  independent error between neighbours is what decodes as confetti. Two parts:
  - *Free, with A4's measurement:* on the E1c 56k model, at each noise level, how much of the error of the model's
    implied clean guess follows the input noise (unremoved noise) and how much is a wrong but smooth guess.
  - *One arm (flag `j`):* the 30M control with clean-code output, 14k steps, beside the other arms, same control
    (~3 units). The loss weight near the clean end is clamped as Atlas publishes it (0.05), taken from the paper,
    not tuned.
  - *Scaling follow-up, only if the 30M arm gains (user's hypothesis, 2026-12-09):* velocity output may be why size
    paid little (G3: 30M to 100M +0.067 Dice, 100M to 300M +0.041; G5: steps paid twice as much). Test: 100M with
    clean-code output against a 100M velocity control, both 14k steps on today's codes (G3's arms used the old codes
    and are not comparable). Two readings are possible and the test separates them: size pays more with clean output
    (the hypothesis), or the small model catches up with the big one and size pays less. Cost measured in the smoke
    run and shown before it starts.
- **A6. Shell guidance. Under review (2026-12-09).** Atlas drops its cameras in 10% of training samples and at
  sampling pushes the prediction away from the camera-less one; without it the pose error rises (11.5 against 9.09)
  and image error slightly. Its motive is a condition the model follows too loosely. Ours follows its condition:
  G4 showed the shell is used, and the fault is neighbours disagreeing. Correction to the first draft: the completion
  model has only seen windows with one side's shell hidden (cut between the 30th and 70th percentile), never a
  window with no shell, so a guidance trial on it would run outside its training and prove little. A sound test
  needs shell dropout in training (one flag, one arm).
  **User's view (2026-12-09), kept open:** deep tissue should still carry the shell's influence, and the whole
  shell should tell the rough person (age, sex, build), as a camera tells a view. What the code does today: a window
  is given only the shell tokens inside its own radius (about 21 cm); age and sex come from the scan's record through
  the source token, not from the shell; all skeleton tokens are given. **Noted experiment (local, no training):**
  on the E1c 56k samples, agreement with the truth and pieces binned by depth below the skin (0-16, 16-32, 32-64,
  64+ mm), generator against autoencoder (`E:/interior_data/c4/e1c/depth.py`, result `depth.json`). If the generator
  falls off with depth while the autoencoder does not, the shell's influence fades inwards and guidance (or a
  whole-shell summary token) has a motive; if not, the point stays not adopted.
- **A7. Spread-out generation. Decided first (user, 2026-12-09); design in section 4b.** One unified model for
  the whole body stays; what changes is the order of generation: tokens spread over the whole body first, then the
  tokens between them. It is settled before the arms because it fixes what they train on.
- **A8. The decoder. Under review (2026-12-09).** Atlas trains no decoder: it borrows a frozen image autoencoder
  (FLUX.2) built on far more data than its own, whose decoder turns slightly wrong latents into clean pictures. We
  have no such thing to borrow and train our own, so two questions are ours. (1) The floor: 978 pieces on true codes
  against 372 in the truth, handled by the existing items (`ae-4mm-detail`, per-structure clean-up). (2) Tolerance:
  the generator's codes are never exact, and a decoder that turns small code errors into stray pieces would make
  the generator look worse than it is. **Noted check (local, no training):** true codes plus Gaussian noise on a
  ladder of sizes up to the generator's measured code error, decoded, pieces counted. Pieces that rise steeply with
  small noise mean the decoder amplifies; the remedy would be a decoder-only fine-tune on noised codes, costed then.
  Note: our decoder is a transformer over the code grid, so a cell's output depends on its neighbours' codes.
  Check done (M1 result); the decoder-only fine-tune is planned as **A8b** (with the M1 result, section 5).
- **A9. Distillation with a critic. Under review (2026-12-09).** Atlas distils its finished model into an 8-step
  student (from 50 steps, guidance baked in): the motive is speed. Two parts ride along. The student trains on its
  own generated history, not on true context, which reduces drift on long rollouts (the paper says: reduces, does
  not remove). And a small adversarial loss (weight 0.003, one real-or-generated verdict per sequence, pooled over
  all its tokens). Speed is not our problem (32 steps of a 30M model; G4: one step nearly equals the full sample).
  The adversarial part judges a whole sequence at once and at a small weight, so it is not a detector of local
  confetti. The part that does meet us later is training on the model's own outputs: with A7, fill windows are
  trained on true anchors but will be given generated ones, the mismatch v8 14.13 was meant for. To be taken up
  with A7's gate (how much fill quality drops on generated anchors), not before. The critic on decoded output of the
  first draft stays with F3.
  **Decoder tolerance check for A8 queued (`E:/interior_data/c4/e1c/tolerance.py`).**

Unchanged from v8 and the topic documents: the product and tissue target, the units autoencoder and its codes, shell
and skeleton conditioning, windows of 4,000 tokens, the data and label tree, completion training and the EM plan, the
head and body merge, the size decision (300M for the long run), and all infrastructure rules.

## 4. A1 in detail: rotary position encoding

### 4.1 What the code does today (read and measured 2026-12-08)

- A window holds up to 4,000 interior tokens (16 mm apart, each carrying the 64 code values of its eight 8 mm cells),
  the shell tokens inside the window's radius, up to 11 skeleton tokens and one source token, all in one sequence
  (`body_flow.BodyFlow`).
- Each interior and shell token's place enters once, summed into the token before layer 1: 32 random Fourier features
  of its offset from the window centre (`fpos`), its bone segment (an embedding), and Fourier features of its
  coordinates in that segment's frame (`fseg`).
- Attention is the stock layer: 64 channels per head (8 heads at 30M), no position inside it.
- **The position features are coarse.** Measured on a validation scan: a window's radius is about 21 cm (13 tokens);
  the finest of the 32 features has a wavelength of about 18 cm (11 tokens); between two neighbouring tokens the
  features turn by 7 degrees at the median and 19 degrees at most. So nothing in the input changes quickly enough to
  separate a token from its neighbours sharply, and no later layer is told positions again.

This last point is a second, simpler explanation of the same weakness, and it needs its own control: the fault may be
the coarse features, not the absence of rotary encoding as such.

### 4.2 The change

In every layer, for every head, before the scores are computed:

1. **Normalise** each token's query and key to unit length and multiply the score by one learned scale per head
   (starting at the value that reproduces today's scale at the first step).
2. **Rotate.** The head's 64 channels are 32 pairs, shared between the three axes as evenly as 32 allows. A pair with
   rate w on the x axis is turned by the angle w times the token's x position; likewise for y and z. Queries and keys
   get the same rotation. The score between two tokens then depends on their content and on their offset only.
3. **Rates from the geometry, not tuned.** Wavelengths spaced geometrically from two token steps (the shortest the
   grid can carry) to the window's diameter (measured per training set, as above). No other number is chosen.
4. **Tokens without a place.** The source token is not rotated (angle zero), as Atlas does for text. A skeleton
   token is rotated by its segment origin. Shell tokens are rotated like interior tokens.
5. **Inputs.** The segment embedding and segment-frame coordinates stay: they say where in the body a token is, which
   a relative encoding cannot. The window-offset features (`fpos`) stay in the first arm, so the arm changes one
   thing.

Cost: the same weights plus one scale per head; a few elementwise operations per layer; no extra attention memory.

### 4.3 Arms

All 30M from scratch, 14k steps, same data, seeds and scoring as E1b; control is E1b's `30m:x` (2,080 pieces, Dice
0.479).

| arm | flag | what changes | question |
|---|---|---|---|
| fine features | `u` | input features only: the same Fourier features with the wavelength range of 4.2 step 3 | were coarse features the fault? |
| rotary, grid | `r` | 4.2, positions on the window's token grid | does position inside attention help? |

### 4.4 Checks before any Colab time

- **Same model when switched off:** with zero angles and no normalisation the new layer matches the old one to 1e-6.
- **Shift test:** with the window-offset input removed, moving every token by the same offset leaves the output
  unchanged (to rounding). This is the property the explainer page shows; here it is tested on the real layer.
- **Local run on CPU:** a tiny model for a few hundred steps, loss falling, a checkpoint saved and resumed.
- **Attention reach, on the existing model** (`e1b_flow/30m_x`, local, no training): per layer, the share of each
  token's attention that falls on tokens within one and two grid steps, against the share those tokens would get by
  chance. If today's model already attends locally, A1 is less likely to help and we know before paying for it. The
  same measure is taken on each arm afterwards.

### 4.5 Scoring and the gate

Dice, pieces per window, held-out loss, the completion test, attention reach, and slice pictures of the same two
validation windows, on the 130 validation windows. A1 is adopted if the best arm's piece count falls and its Dice does
not, both outside the paired bootstrap interval over windows. If `u` alone closes the gap, the cheaper fix is kept and
rotary is retested on top of it.

### 4.6 Cost and order

| step | where | time | units |
|---|---|---|---|
| code, the four checks of 4.4 | local | – | 0 |
| smoke: 300 steps per arm (step time, memory) | Colab T4 or L4 | ~0.3 h | <1 |
| two arms, 14k steps, side by side | Colab L4 | ~3 h | ~6 |

E1c finished on 2026-12-08, so Colab is free for the arms once the local checks pass.

## 4b. A7 in detail: spread-out generation (draft for review)

**Atlas's motive, and ours.** A scene has more views than the model's context holds. Walking order forgets what left
the window and drifts (LPIPS 0.839 at 2,048 views); far-apart keyframes first, then the stretches between them, each
tied to the same keyframes, does not (0.219). A body likewise has more tokens than a window holds.

**Measured (103 scans of the cache, 16 mm tokens).**

| | tokens in the scan | on every 2nd cell per axis | on every 4th |
|---|---|---|---|
| median scan (32 cm long) | 5,556 | 718 | 96 |
| 90th percentile (67 cm) | 12,261 | 1,538 | 199 |
| largest (83 cm) | 16,381 | 2,105 | 281 |

A window holds 4,000. So the every-2nd lattice of any scan we have fits one pass, and of a whole adult body
(estimated 35-40k tokens, about 4,500 on the lattice) nearly does; the every-4th lattice always does.

**Generation, two passes of the same model.**
1. *Anchors:* the lattice tokens of the whole body in one pass, from noise at one shared level, given the shell
   (subsampled the same way) and all skeleton tokens. This pass sees the whole person at once.
2. *Fill:* windows of 4,000 as today. Inside each, the anchor tokens are clean and the rest start from noise at one
   shared level; anchors beyond the window's radius are also given as clean context while the budget allows.
   Windows no longer depend on each other, only on the anchors, so there is no chain to drift along.

**Training, same model, three kinds of window** (shares to be set by held-out loss, not by hand):
plain windows as today; anchor passes (lattice tokens of the whole scan, one level); fill windows (lattice tokens
clean, the rest one level). All three are "one noise level per generated set, clean context", so A3 holds
throughout, and the completion windows of E2 stay as they are.

**What it changes in the other steps.**
- A1: the rotary wavelengths must reach the body's length, not the window's diameter (two token steps up to the
  longest scan), because the anchor pass spans the whole scan; the fine input features likewise.
- A3: becomes the rule for all three kinds of window; its arm trains them together.
- A6 and the user's point on the shell: the anchor pass and the far anchors give every window whole-person context,
  which a window lacks today (shell only within 21 cm).

**How Atlas picks its first pass (App. A.5, B; read 2026-12-09).** Nothing is learned or judged from content at
generation: keyframes are spread evenly along the given camera path, and visited most-distant-first (bit reversal);
32 keyframes do as well as 64 at 1,024 views. In training, keyframes are picked by farthest-point sampling (start
at a random frame, keep adding the frame that overlaps least with those chosen), and the number of keyframes before
the fill is drawn at random over a wide range, so the model meets many spacings. Two differences from the draft
above: Atlas generates its keyframes one after another, each seeing the earlier ones, where we can generate all
anchors jointly; and an Atlas keyframe is a whole picture, coherent in itself, where our anchor is one lone token.
Taken over: anchors by farthest-point sampling over the body's tokens from a random start, with the anchor count
drawn at random in training, instead of a fixed lattice; an even spread at generation.

**Anchor shape (user, 2026-12-09).** Kept as drafted, leaning to small blocks of neighbouring tokens over lone
tokens; the free check below decides.

**Open questions for the review.** Lattice of every 2nd cell only, or every 4th then every 2nd for whole bodies;
whether anchor codes (a token's own 16 mm cell, generated without its neighbours) decode well enough to hold a fill
window together, which a free check answers: decode truth anchors alone and score them.

**Gate.** Whole scans assembled by anchors then fill, against the same scans assembled window by window in chain
order: Dice, pieces, and pieces crossing window borders. Shown as slices of a whole scan.

**Body-shaped grid instead of cubes (user's idea, 2026-12-10; tried locally, not adopted).** The skin surface is
meshed and simplified; from each vertex a path runs inward along the rise of the skin distance to the body's centre
lines (skeleton of the closed body outline; cut faces of the scan are not skin). Each triangle stacked over K layers
of depth u = d_skin / (d_skin + d_centre) gives prisms, three tetrahedra each. A voxel's new address is (surface
patch above it, layer). Tested on 3 held-out scans at 4 mm (`tetcoord.py`, results in `v9_tetcoord/`): each cell
keeps its most common label and the labels are put back, against cubes with the same number of cells.

| | body grid | cubes, same cell count |
|---|---|---|
| Dice, 3 scans (K from the data) | 0.777 / 0.535 / 0.547 | 0.809 / 0.703 / 0.708 |
| Dice, large scan, K = 1 / 3 / 6 / 10 at ~12-14k cells | 0.48 / 0.57 / 0.62 / 0.62 | 0.71-0.72 |
| inverted tetrahedra | 12-26% | none |
| tissue explained by depth (normalised mutual information): u against plain mm | 0.164 / 0.117 / 0.124 | 0.161 / 0.119 / 0.183 |

- The paths converge on the centre lines, so deep cells are long wedges that cut across organs; the trunk's organs
  are not arranged by depth from the skin. Cubes win on every trunk organ.
- The body grid ties or wins only in **limbs** (arm and thigh bones and muscles) and on the fat layer at 10 layers:
  tubes are arranged by depth from a centre line.
- Inverted tetrahedra (where paths cross at folds such as armpits) would need untangling before any use as a mesh.
- Depth to the centre lines explains tissue no better than depth in mm, which the skin-distance arm (`rhg`) already
  gave the model, for no gain.
- Kept for later: a body-shaped grid for **limbs only**, when the limb data (D2) is used.

**Second try with a smooth depth field (user, 2026-12-10).** Depth solved as a harmonic field (0 on the skin, 1 on
the centre lines, Laplace between, 4,000 Jacobi steps on the 1650); paths follow its rise and cannot cross in theory.

| scan | inverted tetrahedra (was) | Dice body grid / cubes, 6 layers | limbs body / cubes | trunk body / cubes |
|---|---|---|---|---|
| pelvis and thighs | 4.4% (16%) | 0.638 / 0.747 | 0.508 / 0.573 | 0.594 / 0.725 |
| chest to pelvis | 5.0% (18%) | 0.640 / 0.730 | 0.576 / 0.555 | 0.611 / 0.707 |
| chest, arms | 4.8% (17%) | 0.626 / 0.712 | 0.548 / 0.527 | 0.525 / 0.646 |

Folding falls to about 5%. As a token grid it still loses in the trunk; in limbs it is mixed (wins two of three).

**What the body grid does show: depth from the skin tells tissue apart.** For 100-240k pairs of 16 mm tokens within
a window's reach (21 cm), how well does each distance predict that the two hold the same tissue (AUC, 0.5 = no
better than chance):

| scan | grid distance (today's rotary) | skin foot point + depth | same, nearest skin point as foot | depth difference only |
|---|---|---|---|---|
| pelvis and thighs | 0.553 | 0.587 | 0.579 | **0.739** |
| chest to pelvis | 0.603 | 0.656 | 0.649 | **0.656** |
| chest, arms | 0.592 | 0.626 | 0.622 | **0.730** |

Two tokens at the same depth hold the same tissue far more often than two tokens merely near each other: the body is
layered around its outline. Today's rotary measures only grid distance. The skin-distance arm (`rhg`) gave each
token its own depth as input and did not help, but that does not let attention compare depths between tokens, which
is what rotary does.

### A11. Rotary with a depth axis: build plan (2026-12-10, for review)

- **Positions.** Per token: skin distance d (mm, from the closed body outline at 4 mm; the outline only, which the
  shell gives at generation) and the nearest skin point (the simple foot, within 0.01 AUC of the path-following one).
  Computed for all 1,226 scans on the local CPU (about 40 min), saved as `body_depth_v1` on the private dataset.
- **Arm `rhy` (planned as `rhb`):** the rotary channel pairs of each head shared over four axes, x, y, z on the grid
  as today plus d. Depth wavelengths from two token steps to the deepest point of the scans. Shell tokens use their
  own depth, skeleton tokens the depth at their position.
- **Arm `rhyq` (planned as `rhbf`):** x, y, z replaced by the foot point, plus d (positions entirely in body terms).
- Same settings as the other stage-1 arms (14k steps, depth bands and completion checks), against `rh`.
- If one wins, the whole-body sketch (section 4c) is built on it; its sketch tokens get the same positions.

| run | card | time | cost |
|---|---|---|---|
| depth and foot for 1,226 scans | local CPU | about 40 min | none |
| plumbing test | local | about 10 min | none |
| `rhy` and `rhyq` in parallel | Colab A100 | about 1.5 h | about 20 compute units |

Gate: held-out Dice and the depth bands against `rh` (0.529; 0.790 / 0.609 / 0.606 / 0.587), beyond the arms'
run-to-run spread.

**Result (2026-12-10, Colab L4, both arms in parallel, 3.3 h; code 6cc4fd3; `v9_arms/30m_rhy|rhyq`,
`v9_arm_checks/30m_rhy|rhyq`).** 130 held-out windows, same seed and scoring as `rh`.

| arm | Dice | set accuracy | pieces (truth 372) | val loss | depth bands 0-16 / 16-32 / 32-64 / 64+ mm |
|---|---|---|---|---|---|
| `rh` (grid only) | 0.529 | 0.668 | 2,076 | 0.435 | 0.790 / 0.609 / 0.606 / 0.587 |
| `rhy` (grid + depth) | **0.542** | **0.680** | 2,119 | 0.436 | **0.797 / 0.626 / 0.619 / 0.593** |
| `rhyq` (skin point + depth) | 0.540 | 0.678 | 2,395 | 0.470 | 0.795 / 0.626 / 0.618 / 0.590 |

- **`rhy` wins, by a small but steady margin.** Paired over the 130 windows: +0.013 mean Dice per window (95% interval
  +0.009 to +0.017), better in 89 of 130. Every region gains; thorax most (0.477 → 0.497), femur least (+0.003).
  All four depth bands rise, most in the 16-64 mm middle (+0.013 to +0.017). Pieces +2%; free in compute.
- **`rhyq` loses on pieces:** +15% stray pieces and a worse validation loss. Replacing x, y, z by the nearest skin
  point merges tokens that share a skin point but sit far apart inside the body; grid x, y, z plus depth keeps both.
- The interval covers window-to-window variation only; a second training seed was not run. Taken as real but modest:
  depth is kept, not a breakthrough.
- **Decision:** `rhy` positions (grid x, y, z + skin depth) become the default; the whole-body sketch (4c) is built on
  them, its sketch tokens taking the same depth axis.

**Follow-up: other rotary schemes, free check (2026-12-11, local; `rotcheck.py`, results `v9_rotcheck/`).** A
positions-only stand-in for one rotary head: per token pair closer than 21 cm, the cos/sin of each axis's difference at
32 frequency pairs split over the scheme's axes (as the model splits channels; wavelengths from twice the neighbour
step to the axis range). A logistic readout learns "same tissue" on 4 scans and is scored on the other 4, then swapped.
8 scans, 60,000 pairs each.

| scheme | 16 mm cubes | limbs | trunk | body-shaped cells |
|---|---|---|---|---|
| grid (`rh`) | 0.560 | 0.532 | 0.560 | 0.546 |
| grid + depth (`rhy`) | 0.691 | 0.763 | 0.692 | 0.583 |
| grid + log depth | 0.665 | 0.755 | 0.665 | |
| grid + harmonic depth | 0.638 | 0.692 | 0.625 | 0.561 |
| skin point + depth (`rhyq`) | 0.700 | 0.768 | 0.700 | 0.559 |
| centre-line point + distance to it | 0.557 | 0.551 | 0.548 | |
| centre-line point + both depths | 0.696 | 0.758 | 0.691 | |
| grid + both depths | 0.685 | 0.746 | 0.688 | |
| depth only | 0.698 | 0.794 | 0.695 | |

- Every scheme with skin depth lands at 0.69-0.70; without it, 0.56. Skin depth is the whole positional gain; the
  frame for x, y, z (grid, skin point, centre line) adds nothing measurable on top, and distance to the centre line
  adds nothing either.
- Plain depth in mm beats log depth and harmonic depth: the current depth axis is already the best of those tried.
- Body-shaped cells score lower than cubes under every scheme (0.55-0.58), on top of their worse round trip: dropped
  for the trunk; limbs-only stays parked.
- This stand-in cannot see what `rhyq`'s training showed (more stray pieces with skin-point frames), so it ranks
  schemes by information, not by how well a model trains on them. No scheme beats `rhy` by enough to justify another
  arm: **no step 2 run.** Further position gains would have to come from the content side (shell, anchors), not from
  the rotary frame.

## 4c. Whole-body first sketch: build plan (2026-12-10, for review)

**Why.** Stage 2 showed true anchors are worth 0.10 Dice on whole scans, but our anchor pass (scattered 16 mm blocks)
does not get them right (generated 0.536 against true 0.659). The research note says reliable first stages see the
whole object at once at low resolution, and the stage after is trained on a noised version of that sketch.

**Token budget (counted 2026-12-10 on the 97 scans of the cache, interior and shell tokens per scan).**

| token size | interior, median / max | shell, median / max | whole adult (about 38k interior tokens at 16 mm) |
|---|---|---|---|
| 16 mm (today) | 3,415 / 15,837 | 1,908 / 5,409 | 38,000 |
| 32 mm | 554 / 2,309 | | about 6,100: too many for one window |
| 48 mm | 200 / 786 | 202 / 592 | about 2,200 + shell: one window |
| 64 mm | 95 / 376 | 109 / 306 | about 1,100 + shell: one window |

So 48 mm and 64 mm both fit a whole adult in one window; 32 mm does not.

**Step 0. What a sketch token holds (free check, local, under 20 min).** For each 48 mm and 64 mm block (27 or 64
of today's 16 mm tokens):
- (a) the mean of the block's codes;
- (b) the block's codes projected onto their first 64 principal components, fitted on training scans.

Each is expanded back to 16 mm codes, decoded with the frozen autoencoder and scored against the truth on held-out
scans: Dice at 2 mm and agreement of labels pooled to 16 mm (the layout). Kept: the coarsest size and simplest
content that keeps the layout, compared with the true-anchor content of stage 2. If neither keeps it, a small
coarse autoencoder (block of codes to 64 numbers and back) is trained first on a small card. That fallback is the
only new model this plan may need.

**Step 0 result (2026-12-11, local; `sketch_step0.py`, 10 held-out scans; PCA fitted on 60 training scans' blocks).**
Whole scans decoded with the block content given back to every body token; mean per-structure Dice at 2 mm, and
layout = agreement of the majority structure per 16 mm token.

| content | 48 mm: Dice / layout | 64 mm: Dice / layout |
|---|---|---|
| block mean (all tokens) | 0.345 / 0.537 | 0.225 / 0.441 |
| block mean (body tokens) | 0.369 / 0.565 | 0.264 / 0.483 |
| 64 principal components | **0.702 / 0.858** | 0.567 / 0.780 |
| autoencoder on true codes (ceiling) | 0.983 / 0.995 | |

64 components keep 72% of a 48 mm block's code variance (66% at 64 mm). A mean throws the layout away; 64 components
at 48 mm keep it (0.70 Dice already above the true-anchor whole scans, 0.659). **Chosen: 48 mm, PCA content; no coarse
autoencoder needed.**

**Step 1. Build (flag `e`, since `w` was taken by loss-weighted sampling; on top of `rhy`, the A11 default).**
- A fifth token kind, *sketch*: its own input layer and output head (64 numbers each), placed at the block centre.
  Rotary positions as for every other token (the wavelengths already reach the longest scan).
- The shell at sketch size: shell tokens averaged into the same blocks.
- Three kinds of training window, a third each as in `rhs` (the anchor-pass and anchor-fill kinds are replaced):
  1. plain windows, as `rh`;
  2. *sketch windows*: all sketch tokens of the scan from noise at one level, with the sketch shell, the skeleton
     and the source token; loss on the sketch tokens;
  3. *fill windows*: 4,000 fine tokens at one level, plus all sketch tokens of the scan noised at their own level
     s, which the model is told (Cascaded Diffusion's noise conditioning); loss on the fine tokens only.
- Generation: one sketch pass (32 steps), then fill windows covering the scan, all given the same generated sketch
  at a level s chosen on held-out scans (clean and three noisier levels tried). No window depends on another.
- Whole-scan test, reusing the stage-2 whole-scan code: true sketch and generated sketch, against `rh` independent
  windows (0.569) and `rhs` true / generated anchors (0.659 / 0.536). Pieces with and without the A8 clean-up.

**Step 2. Runs.** Local plumbing test (tiny, CPU/1650), then one 30M run on the Colab A100, 30k steps, like `rhs`.

| run | card | time | cost |
|---|---|---|---|
| step 0 check | local | under 20 min | none |
| plumbing test | local | about 10 min | none |
| `rhw` 30M, 30k steps, plus whole-scan test | Colab A100 | about 2.5 h | about 35 compute units |
| coarse autoencoder, only if step 0 fails | Colab L4 | about 1 h | about 5 compute units |

**Gate.** The generated sketch is adopted if whole scans assembled sketch-then-fill beat independent windows (0.569)
by more than the scan-to-scan spread, and the drop from true to generated sketch is smaller than `rhs`'s 0.12. If
the true sketch already falls well short of true anchors (0.659), the sketch is too coarse to carry the layout and
step 0 is revisited. If the true sketch is good but the generated one is not, the next step is own-output training
of the fill (A9).

**Step 2 result (2026-12-11, Colab L4, `v9_arms/30m_rhye`, 30M, 30k steps, code 6b9a8ea).** 16 held-out whole
scans, assembled each way, decoded with the frozen autoencoder (ceiling 0.982); mean per-structure Dice at 2 mm,
spread = scan-to-scan standard deviation.

| whole scan assembled from | Dice | spread | pieces |
|---|---|---|---|
| true sketch alone (block codes from PCA) | 0.700 | 0.058 | 5,893 |
| generated sketch alone | 0.450 | 0.066 | 7,834 |
| true sketch, then fill | **0.787** | 0.034 | 2,682 |
| generated sketch, then fill (sketch kept as is) | 0.599 | 0.087 | 2,582 |
| generated sketch re-noised to 0.5, then fill | 0.605 | 0.084 | 2,668 |
| independent windows, same model | 0.628 | 0.070 | 2,767 |

Paired over the 16 scans: generated sketch then fill minus independent windows -0.029 (standard error 0.011, better
in 3 of 16); true minus generated sketch, both then filled, +0.187 (s.e. 0.021, better in 16 of 16); true minus
generated sketch alone +0.250 (16 of 16). Plain windows of this run: Dice 0.569, pieces 1,818 (rhy at 14k steps:
0.542, 2,119; the step counts differ, so this is not a clean comparison).

- **Gate: not adopted as is.** Sketch-then-fill with the generated sketch loses to independent windows, and the drop
  from true to generated sketch (0.187) is larger than `rhs`'s 0.12.
- **The idea works; the generated sketch is the weak link.** With the true sketch, fill reaches 0.787, far above true
  anchors (0.659) and independent windows (0.628), so a 48 mm sketch does carry the layout and the fill does use it.
  The generated sketch alone (0.450) is far from the true one (0.700): the model cannot yet draw the coarse body.
  Re-noising the generated sketch before filling barely helps (0.605), so the fill cannot repair a wrong sketch.
- **Consequence.** A12's trigger is met (drop of 0.187 against a scan-to-scan spread of about 0.06-0.09). A12 (loop the
  sketch pass) targets exactly this. A9 (own-output training of the fill) is the gate's other named route, but the
  numbers point at the sketch, not the fill. Visual check: `E:/interior_data/sketch_vis` (private), three scans.

## 4d. A12. Looped sketch pass: build plan (2026-12-11, written at the user's request; waits for the 4c result)

**Source.** LoopMap (Pan et al., Meta / CMU, arXiv 2612.10865, 2026-12-07). Read verbatim: method (sec. 3), main
results; from a summary only, not yet checked: the controlled study, ablations and training cost.
- Finding: a trained transformer carries constraints about one hop between neighbouring items per layer, so a fixed
  depth limits how far a chain of constraints stays consistent.
- Recipe: run the same layers again. Pass k starts from A = X + W_Z Z(k-1) (X the input tokens, re-injected every
  pass as an anchor; Z the last pass's output; W_Z starts at zero, so one pass is the pretrained model). Training
  draws k from 1 to 4; the first k-1 passes run without gradients, only the last is supervised, so memory stays at
  one pass. At test time up to 32 passes, stopping when the latent stops changing; stable far past the 4 trained.
- Their ablation: 4 loops beat one pass through a 4x deeper network (67.6 against 62.1 pose AUC@5); passing on
  only the state without the re-injected input fails (42-57 against 68).

**Shared motivation (checked against ours).** Our windows lose the whole-body layout, and accuracy falls away from
the skin where the shell anchors it (0.79 in the outer 16 mm, about 0.6 deeper; a step, then flat, so the fit is
partial). Our sampler already loops in one sense: each of the 32 flow steps is a full pass that re-reads shell and
skeleton. But all a step hands on is the noisy 64-number code per token, the kind of narrow state their ablation
found too weak. The sketch (4c) shortens the distance (a body about 13 sketch tokens across instead of 40); looping
adds depth. They combine.

**When.** Only if the 4c result shows the generated sketch is the weak link: whole scans from the true sketch clearly
better than from the generated one (a drop of more than the scan-to-scan spread). If the fill windows are the weak
link instead, looping them costs about 1.6x per step; that case gets its own cost table first.

**Build (flag `l`, on top of `rhye`; only the sketch windows loop).**
- `BodyFlow`: a fusion layer W_Z (d x d, zero at start) and an optional pass count; pass 1 as today, pass k >= 2 runs
  the same 10 layers on X + W_Z Z(k-1) with the same rotary angles and padding.
- Training: sketch windows draw k from 1 to 4 evenly; the first k-1 passes under no_grad, loss on the last. Plain and
  fill windows keep one pass. Starts from the `rhye` checkpoint (fine-tune, as LoopMap post-trains), so it is a short
  run.
- Sampling: the sketch pass uses K loops at every flow step. The fill windows are unchanged.
- Test: the 4c whole-scan test with the generated sketch at K = 1, 2, 4, 8, 16, plus the sketch alone (expanded to
  fine codes) at each K, against `rhye`'s own K = 1 and the true sketch. Also the latent-change stopping rule (their
  threshold rule) against fixed K.

| run | card | time | cost |
|---|---|---|---|
| plumbing test | local | about 10 min | none |
| fine-tune `rhyel` from `rhye`, 6k steps (sketch windows about 2.5x cost, a third of windows) | Colab L4 | about 3 h | about 7 compute units |
| whole-scan test at five K | same run | about 1 h | about 2 compute units |

**Gate.** Adopted if the generated sketch at some K closes at least half the gap between generated and true sketch on
whole scans, beyond the scan-to-scan spread, and stays stable (no drop) up to K = 16. If K = 1 after the fine-tune
already matches the looped result, the gain was the extra training, not the loops, and looping is dropped.

### 4d result (2026-12-11, Colab L4, 65 min, about 2.5 compute units)

Run `30m:rhyeln` (commit f07357b): `rhye` at 30k steps fine-tuned to 36k with the loop, fresh optimiser; one new
parameter block (W_Z). 16 held-out whole scans, all decoded with the noise-tuned decoder (A8b).

| whole scans, Dice | K=1 | K=2 | K=4 | K=8 | K=16 | auto (mean 8.8 passes) |
|---|---|---|---|---|---|---|
| generated sketch alone | 0.460 | 0.464 | 0.463 | 0.462 | 0.462 | 0.462 |
| generated sketch, then fill | 0.599 | 0.606 | 0.602 | 0.603 | 0.603 | 0.601 |

True sketch alone 0.708, true sketch then fill 0.795; independent windows 0.627.

Paired over the 16 scans, against K = 1: K = 2 +0.007 (standard error 0.005, better in 11 of 16), K = 4 to 16 and
auto +0.002 to +0.004 (s.e. about 0.007). Half the gap would need +0.098.

- **Gate: not adopted; looping is dropped.** The best K closes about 4% of the gap, within the scan-to-scan spread. It
  is stable (no drop up to K = 16, and auto settles after about 9 passes), so the loop does no harm, but the sketch
  does not get better from more passes.
- **The extra training changed little.** At K = 1 the fine-tuned model scores as `rhye` did (0.599). Plain windows
  are also unchanged (Dice 0.568 against 0.569), with fewer stray pieces (1,314 against 1,818 per window set, and
  1,992 against 2,582 on whole scans). Most of that is the decoder, not the training: `rhye` was scored with the
  old decoder, and the new one alone takes about 19% off `rhye`'s pieces (A8b table), which puts it near 1,480. The
  rest (about 11%) comes from the 6k extra steps, not from the loop, because plain windows never loop.
- **What this says.** Re-reading its own coarse output does not let the model draw a better coarse body. The weak
  link is still the generated sketch (0.46 against 0.71 for the true one), and it is not a depth-of-reasoning
  problem that more passes fix. The next route for the sketch is open.

## 4e. Shell-native autoencoder: tokens laid out by skin position and depth (2026-12-11, user's idea, for review)

**The idea.** Today the autoencoder cuts the body into 16 mm cubes and the shell only enters the generator as a
condition. Here the token layout itself comes from the shell. Each token is a column under a patch of skin (about
16 mm across), cut into depth slabs. Inside a token the 4 mm samples sit on (along skin, along skin, depth) axes, not
x, y, z. The autoencoder is the same network with the same 64 numbers per token, trained on these resampled blocks.
Decoding maps each voxel back through the token whose column holds it. The generator then gets skin position plus
depth as its native position, with no extra position input.

**Shared motivation (checked against ours).**
- The shell is where we start: in this layout every token sits directly under its own patch of the input surface.
- Layers parallel to the skin (skin, fat, fascia, superficial muscle; fascia is a priority tissue) are flat planes in
  this layout. In cubes they are 4 mm staircases cutting through tokens at angles.
- Thin cylinders (fingers, toes, wrists, and later the limbs in general): a finger is about 15-20 mm across, one or two
  16 mm cubes, mostly empty. In shell coordinates its cross-section is resolved from skin to axis, and the columns
  converge onto the bone.
- Measured: depth difference predicts "same tissue" far better than grid distance (AUC 0.66-0.74 against 0.55-0.60,
  section 4b, body-shaped grid check). Limbs gain most (0.79 with depth only).

**What earlier tests say against it, and how this plan differs.**
- Body-shaped cells lost in the trunk (Dice 0.54-0.64 against 0.70-0.75 for cubes). That test kept **one label per
  cell**. A 64-number token holds a whole block, so the fair test compares blocks at equal code size, not single
  labels.
- Deep trunk columns converge on the centre lines and become long wedges crossing organs. The trunk's inside is not
  layered by depth. So two layouts are tested: **shell everywhere**, and **shell band** (shell tokens down to a depth
  chosen from data, where the depth signal fades, and cubes below it). Limbs, hands and feet would be all band.
- Folding at concave places (armpit, groin, and between fingers) was about 5% with the harmonic depth field. It is
  measured on hands.
- Skin-point positions in the generator (`rhyq`) gave 15% more stray pieces. That was a position frame on top of cube
  tokens, not a different layout, so it does not decide this.

**Data.** The TotalSegmentator scans have no hands or feet (labels stop at the humerus and femur). Hands and feet come
from VSD whole-body CT (D2, adults): TotalSegmentator `appendicular_bones` (licensed task, private job) plus tissue by
CT value (fat, muscle, skin) on 3 to 4 scans for step 0. Outside the labelled set is unknown, per the partial-data
rule.

**Step 0. Free check: how much survives a 64-number code in each layout (local, about 15 min per scan).** PCA-64 per
token stands in for the learned autoencoder, as it did for the sketch (4c step 0). Same token count in both layouts.
- Scans: 6 TotalSegmentator held-out scans (trunk, arms, thighs) plus 3 VSD hands and feet.
- Per layout (cubes / shell everywhere / shell band at 2-3 band depths): the resampling round trip alone (the
  ceiling), then PCA-64 reconstruction.
- Reported by tissue and depth band. Read hardest on skin, fat layer, muscle near the skin, finger and toe bones, and
  the trunk organs (to see the loss there).
- Folding share on hands and feet.

**Gate for step 1.** A shell layout must beat cubes on the thin and layered tissues (skin, fat layer, finger and toe
bones) by more than the scan-to-scan spread, without losing overall. If it wins only in the band or the limbs, the
hybrid (shell band + cubes) is what goes on, and its seam between the two token kinds gets its own check.

**Step 1. Learned autoencoder smoke (only if step 0 passes).** The same `BodyAE` on shell blocks against the cube
autoencoder, both at the same short step count on about 200 scans. Gate per tissue (eye and air first, as always),
then thin and layered tissues.

**Step 2. Generator arm (only if step 1 passes).** Encode codes in the new layout; `30m:rhy` at 14k steps on them
against `rhy` on cubes, scored on the same held-out windows after decoding back to voxels.

| step | card | time | cost |
|---|---|---|---|
| 0: VSD hand/foot labels (3-4 scans) | Colab T4 | about 30 min | about 1 compute unit |
| 0: layout and PCA check | local | about 2 h in short runs | none |
| 1: autoencoder smoke, two arms | Colab L4 | about 2 h | about 5 compute units |
| 2: generator arm | Colab L4 | about 3 h | about 7 compute units (asked first, with the step 1 result) |

**Step 0, first half: 6 TotalSegmentator held-out scans (2026-12-11, local; `shell_step0.py`, results
`E:/interior_data/shell_step0/ts_voxel.json`).** Two scans each rich in arms, thighs and trunk; PCA bases fitted on 6
training scans per layout; token counts matched to within 1-3%. Tangent position = the voxel's own position projected
on its patch's tangents (taking it from the nearest skin voxel snaps it to the 2 mm grid and cost a further 0.04-0.06).

| mean of 6 scans | cubes | shell everywhere | band 16 mm | band 32 mm | band 48 mm |
|---|---|---|---|---|---|
| round trip alone (ceiling) | 1.000 | 0.920 | 0.997 | 0.987 | 0.975 |
| PCA-64 Dice | **0.972** | 0.861 | 0.967 | 0.954 | 0.936 |
| PCA-64 agreement 0-8 mm below the skin | **0.989** | 0.980 | 0.982 | 0.981 | 0.981 |
| 8-16 mm | **0.982** | 0.945 | 0.952 | 0.951 | 0.949 |
| fat layer Dice | **0.977** | 0.939 | 0.970 | 0.960 | 0.951 |
| arm muscle / thigh muscle Dice | **0.990 / 0.981** | 0.931 / 0.902 | 0.977 / 0.974 | 0.957 / 0.961 | 0.942 / 0.942 |

- Cubes win at every depth and on every tissue, including the fat layer and the limb muscles. The best shell version
  (band 16 mm) is behind on all 6 scans (by 0.003 to 0.010). Shell blocks are also harder to compress: 64 components
  keep 0.78 of the variance against 0.91 for cubes.
- So for the trunk, arms and thighs the layout loses. Hands and feet (VSD) are the second half and the test the idea
  was made for.

**Step 0, second half: VSD post-mortem lower-limb scans with hands and feet (2026-12-11; labels `vsd_ts_job.py`,
Colab T4, 47 min, in the private VSD repo `ts_tasks_v1/`; results `E:/interior_data/shell_step0/vsd_voxel.json`).**
TotalSegmentator `total`, `appendicular_bones`, `tissue_types` and `body` on 6 scans; hands are in 5, feet in 5.
Bases fitted on 2 scans (031, 006), scored on 4 (004, 029, 018, 007). Labels are TotalSegmentator's own (no
reference), so they judge the layouts against each other, not the labels.

| mean of 4 scans, PCA-64 Dice | cubes | shell everywhere | band 16 mm | band 32 mm | band 48 mm |
|---|---|---|---|---|---|
| all structures | **0.903** | 0.734 | 0.891 | 0.878 | 0.852 |
| hand bones (carpals, metacarpals, phalanges) | **0.854** | 0.784 | 0.779 | 0.777 | 0.781 |
| foot bones (tarsals, metatarsals, phalanges) | **0.879** | 0.838 | 0.849 | 0.840 | 0.839 |
| tibia, fibula | **0.946** | 0.869 | 0.930 | 0.900 | 0.873 |
| subcutaneous fat / skeletal muscle | **0.967 / 0.958** | 0.931 / 0.900 | 0.956 / 0.949 | 0.948 / 0.937 | 0.942 / 0.923 |
| agreement 0-8 mm below the skin | **0.930** | 0.897 | 0.899 | 0.898 | 0.898 |

- Cubes win on hands in all 4 scans (0.84-0.87 against 0.77-0.79), and on feet, shin bones, fat and muscle. The
  hands and feet were the case the idea was made for, and the gap there is the largest (0.07 on hand bones).
- Picture: `E:/interior_data/shell_step0/hand_004.png` (private).
- **Gate: failed; 4e stops at step 0. No autoencoder or generator run.** Why, as far as this check shows: resampling
  into a curved layout loses detail before any code is fitted (round trip 0.98-0.99 even in the band), and shell blocks
  compress worse (64 components keep 0.76-0.78 of the variance against 0.90-0.91 for cubes). Patches about 18-20 mm
  across are wider than a finger, so a patch wraps around it and its flat tangent frame mixes depth with position.
- Limits of the check: PCA stands in for a learned autoencoder, and the patches are a simple design (one spacing,
  flat frames). A finer, adaptive patch on fingers might do better, but it would need more tokens, and the equal-count
  comparison is the point. The useful part of the idea (structure-following tokens) is carried on in 4f, where the
  voxels stay in cubes.

## 4f. Learned token grouping inside the generator (2026-12-11, user's find; build plan below, for review; not built)

**Source.** HiT, "Hierarchical Diffusion Transformer for End-to-End Image Generation" (Wu et al., arXiv 2611.22962,
2026-11-17, CC BY 4.0). Method read in full 2026-12-11: see the build plan at the end of this section.
- Pixel-space image generation without an autoencoder. Every 16-pixel patch is a token at the input. Inside the
  network the model scores which neighbouring tokens belong together (learned affinity) and hard-groups them, pooling
  each group into one token: 256 → 128 → 64 tokens in two stages. The middle blocks (3/3/6/3/3 layout) run on the
  groups, then the groups are split back onto their patches. A ratio loss (from H-Net) holds the group count near a
  target, so the count varies with image and noise level.
- Reported: ImageNet 256 FID 1.48 against 1.86 for JiT-H/16, the same model without grouping; comparable quality at
  about 40% of the training compute. Learned grouping 6.61 FID against 7.11 for fixed grouping (from the summary, not
  checked in the table).

**Shared motivation (checked against ours).**
- The layout of tokens should follow structure, not a fixed grid. That is the idea behind the shell layout (4e), but
  4e's first half shows that re-cutting the voxels into structure-shaped tokens costs detail. HiT keeps the fine
  tokens as they are and moves the structure into the network. That keeps our cube autoencoder (Dice 0.98) untouched.
- Our weak link is the whole-body sketch (4c, 4d): it uses fixed 48 mm blocks, and the model cannot draw it (0.46
  against 0.71 for the true sketch). HiT's own test found learned groups better than fixed ones, which is exactly
  our fixed-block case.
- We measured what a grouping should follow: two tokens at the same depth below the skin hold the same tissue far
  more often than two tokens that are merely close (AUC 0.66-0.74 against 0.55-0.60). A learned affinity can use
  depth, shell and content; a fixed 48 mm block cannot.

**Where it differs from ours (to settle before building).**
- 2D images, a fixed 256 patches per image. Our windows hold up to 4,000 tokens of varying shape in 3D, with padding.
  Group counts that vary per window must fit our padded batches.
- No thin or folded structures were tested. A group must not merge across a thin wall (a fascia sheet, a bowel wall)
  just because both sides look alike. The affinity sees the noisy codes, so grouping is weakest exactly where the
  layout is still undecided (high noise).
- Our generator works on codes, not pixels; their gain partly comes from replacing an autoencoder, which we keep.

**Build (outline only).** On `rhy` (or `rhye` without its fixed sketch): two grouping stages inside the 10 layers
(neighbours within one rotary step; affinity from the token states plus the depth difference), soft pooling, ungroup
back to 16 mm tokens; ratio loss with targets of 1/2 and 1/4. Group tokens take the mean position of their members
for rotary.

**Check before any run (free, local).** Using true codes: group tokens by a fixed stand-in affinity (code
similarity plus depth difference) at ratios 1/4 and 1/8, replace each group by its mean code, decode, and score
against the same ratio done by fixed cubes (2x2x2, 3x3x3 blocks), as 4c step 0 did. If structure-following groups do
not hold clearly more than fixed blocks at equal count, the learned version has little to find.

**Gate.** Against `rhy` at equal steps: whole-scan Dice with independent windows, pieces, and the 4c whole-scan test
if the groups stand in for the sketch.

| step | card | time | cost |
|---|---|---|---|
| read the method in full; free grouping check | local | about 2 h | none |
| one arm against `rhy`, 14k steps | Colab L4 | about 3 h | about 7 compute units (asked first) |

**Free grouping check: result (2026-12-11, local; `group_check.py`, results `E:/interior_data/group_check/`, also
`v9_group_check/` in the private dataset).** 10 held-out scans, true codes, noise-tuned decoder. Tokens merged to 1/4
and 1/8 of their count, all groups contiguous; each token gets its group's mean code. Ward clustering (merges keeping
the within-group spread smallest, which is what a mean code loses) on: position + depth below the skin in mm
(geometry: known from the shell at any noise level); the codes (content); both (each scaled to unit total variance,
equal weight). Autoencoder on all tokens: Dice 0.984.

| mean of 10 scans: Dice / layout | fixed blocks | geometry groups | content groups | both |
|---|---|---|---|---|
| 1/4 of the tokens (2x2x1 blocks) | 0.615 / 0.720 | 0.696 / 0.816 | **0.916 / 0.957** | 0.907 / 0.952 |
| 1/8 (2x2x2 blocks) | 0.548 / 0.683 | 0.556 / 0.739 | **0.853 / 0.924** | 0.839 / 0.916 |

Paired over the 10 scans against fixed blocks: geometry +0.081 Dice at 1/4 (standard error 0.011, better in 10 of
10), layout +0.096 (10 of 10); at 1/8 Dice level (+0.008, 5 of 10), layout +0.056 (10 of 10). Content +0.30 Dice at
both ratios (10 of 10). Picture: `E:/interior_data/group_check/s0420.png` (private).

- **Gate for building: passed.** Structure-following groups hold far more than fixed blocks at the same count.
- **The content number is a ceiling, not a fair score.** A content group's outline is itself information: it traces
  the organs, and the 64 numbers of its mean code do not have to. A generator must produce those outlines from its own
  noisy states, so how much of the +0.30 it can reach is exactly what a training run measures.
- **Geometry alone is fair and still helps** at 1/4 (+0.08): the shell tells, before any code exists, which tokens
  are likely the same tissue. So a learned affinity should take depth and position as inputs, not codes alone.
  Adding geometry to clean content adds nothing (0.907 against 0.916): with clean codes, content says it all.
- For the sketch (4c): fixed 48 mm blocks are 1/27 of the tokens. At 1/8 fixed blocks already lose most of the layout
  (0.548), while content groups keep 0.853. The sketch's weak point may be its fixed blocks as much as the model.
- Before building: read HiT's method in full (affinity, hard grouping with soft pooling, ratio loss, how the
  ungrouping restores each token).

### 4f build plan (2026-12-11, written after reading HiT in full; for review, not built)

**HiT's method, as the paper states it** (arXiv 2611.22962 v1, sections 3-4 and appendix A; read in full by an agent,
tail of appendix A from its summary).
- **Layout.** 18 blocks as 3/3/6/3/3: full-size encoder, one grouping stage (2x fewer tokens), 3 blocks, a second
  stage (2x again), 6 core blocks on the groups, then ungrouping in reverse. Each level has a skip: the encoder states,
  through a learned d x d projection that starts as the identity, are added to the ungrouped output. Condition tokens
  (class, time) bypass grouping.
- **Affinity.** Two projections of the token states give unit vectors q_i, k_i; S_ij = ½(q_i·k_j + q_j·k_i), over
  all token pairs (no neighbourhood). No timestep input of its own: grouping changes with noise only through the
  states.
- **Hard groups.** Average-linkage merging (merge the two groups with the highest mean affinity) while the affinity
  stays above a threshold τ. τ is set once before training on 1,024 fixed noisy examples so the counts hit the
  target, then frozen. Counts vary per image.
- **Soft pooling and ungrouping.** Each token's weight on each group: e_ig = mean of S_ij over the group's members,
  A_ig = softmax over groups of e_ig / 0.05. Group token = A-weighted mean of all tokens' states; after the core, each
  token reads back Σ_g A_ig z_g, plus its skip. The hard partition is held fixed in the backward pass; gradients
  reach the router only through A (no straight-through trick).
- **Ratio loss** (H-Net's): L = 1 + (f_h − ρ)(f_s − ρ) / (ρ(1 − ρ)) per stage, ρ the target fraction, f_h the hard
  count fraction over the whole batch (constant in backprop), f_s a soft count: N − Σ over the merge tree's merges of
  sigmoid((affinity − τ) / 0.1). Weight 0.01.
- **Group positions.** None by default; a centroid rotary position helped the smaller model (12.27 → 11.35 FID).
- **Ablations that matter to us.** Learned against fixed groups 6.61 against 7.11 FID (table 7, now checked). Soft
  readback over all groups against hard readback: 6.61 against 7.97; pooling only within the hard group 10.2-10.3
  (table 3): the soft weights are most of the gain. 2x then 2x beats 4x in one stage (6.61 against 9.59) and beats
  deeper compression (2x4 6.89, 4x4 10.78). Fewer full-size blocks hurts (2/2/10/2/2: 8.48).
- Not stated: code, compute, failure modes, how variable group counts are batched.

**What carries over, and what changes for us.**
1. *Only interior tokens are grouped.* Shell, skeleton and source tokens stay as they are in every layer, as HiT's
   condition tokens do. A group token keeps the noise level of its members only through its pooled state.
2. *Neighbours only, not all pairs.* Two reasons. All-pairs average linkage on 4,000 tokens costs seconds per window
   on the CPU, every step. And `rhyq` showed that letting far-apart tokens share a frame makes stray pieces; the
   free check's groups were contiguous and still won. Hard groups come from rounds of heavy-edge matching on the
   6-neighbour token graph (each group joins the neighbour group it has the highest mean affinity with, if the
   choice is mutual and above τ). This is the standard coarsening step of multilevel graph partitioning (METIS,
   Graclus; `torch_cluster.graclus_cluster` does it on the GPU). If that package will not install on Colab, the same
   step is about 20 lines of scatter operations. Up to two rounds per stage, so a stage can merge up to 4x where
   the body is plain.
3. *Soft weights stay local.* A_ig over the groups of a token's own and neighbouring groups. That keeps the memory
   small, and a token cannot read from an organ two hand-widths away. HiT's soft weights are global; this is a
   difference, and it is in the arm's notes.
4. *The router also sees depth.* Its input is the token state plus Fourier features of the depth below the skin.
   The free check showed that depth is the one input that helps fairly while codes are still noisy (+0.08 Dice at
   1/4). No other hand-set affinity term.
5. *Group positions:* the A-weighted mean of x, y, z and depth, used by rotary in the core layers. HiT's default is
   none, but HiT's small model gained from centroids, and our attention has no other position input.
6. *Layout for `30m` (10 layers):* 2/2/2/2/2 with two 2x stages, so the core runs on about 1/4 of the interior
   tokens. Same width, so the parameters are the same as `rhy` plus about 1.5% (router and skip projections).
7. *Batching:* already solved. `BodyFlow.run` runs each window alone with its padding dropped, so a different group
   count per window needs no padding or mask.
8. *τ:* set at the start on 256 fixed noisy training windows (stage 1 first, then stage 2), then frozen; the ratio
   loss (weight 0.01, targets ½ per stage) holds the count.

**The arm: `30m:rhyv`** (`v` = learned grouping). Everything else as `rhy`: 14k steps, W 4,000, B 4, same seed,
same data and noise ladder. Code: `body_flow.py` (a `Group` module and `run` split into 5 parts) and
`t3_flow_job.py` (flag `v`, ratio loss, τ set-up, group counts and soft-count fraction in the log).

**Checks before any Colab time (local, under 20 min).**
- Tiny model, 50 steps: the group counts follow the target within 10% after τ is set; the router's weights get
  gradients; the ratio loss moves the counts when the target is changed; with the router forced to "never merge"
  the model's output equals the plain model's (skip at identity, A = identity).
- Time and memory per step against `rhy` on the local card at W 1,000.
- A picture of the hard groups on one window at t = 0.1, 0.5, 0.9 (from the untrained router, plumbing only).

**Scoring and gate.** Against `rhy` at 14k steps, both scored with the noise-tuned decoder (`8_set_rk8n`; `rhy`'s
checkpoint re-scored in the same job, since its table above used the old decoder):
- 130 held-out windows: Dice, set accuracy, pieces, the four depth bands; paired interval per window.
- 16 whole scans with independent windows (the 4d test).
- Seconds per step (the core runs on 1/4 of the tokens, so it should be cheaper).
- Pictures of the learned groups at t = 0.1, 0.5, 0.9 on two held-out scans: do they follow organs?
- **Pass:** held-out Dice better than `rhy` with the paired interval above 0, and pieces not more than 10% worse.
  If it passes, the next step is to let the groups stand in for the fixed 48 mm sketch (4c), which is where the
  free check says the most is lost.
- **Fail:** dropped. Grouping that cannot beat plain attention at equal parameters here would not rescue the
  sketch either.

| step | card | time | cost |
|---|---|---|---|
| build + local checks | local | about half a day | none |
| `rhyv` + `rhy` re-score | Colab L4 | about 3 h | about 7 compute units (asked first) |

**Built and checked locally (2026-12-11; `group_test.py`, results `E:/interior_data/group_test/`).**
- The first matching rule (only pairs that are each other's best neighbour) was too cautious: even with no threshold
  a stage kept 86% of its units, so the count target was out of reach. Replaced by locally dominant matching
  (repeat the mutual-best pairing among still-free units, up to 8 passes per round): now a stage reaches any target.
- 6-neighbour edges equal a brute-force search. Flow loss reaches both stages' routers.
- Thresholds by bisection keep 0.500 / 0.500 of the units (target ½). In 60 training steps the counts stay near the
  target (0.49 / 0.52); with the target moved to 0.3 they follow (0.26 / 0.26).
- At 30m size, W 1,000, B 4 on the local card: 2.5 s per step against 3.3 for `rhy` (23% faster), 4.3 GB peak
  against 4.5; parameters 32.9M against 32.3M (+2%).
- The training job end to end at tiny size (threshold set-up, ratio loss, checkpoint, sampling, whole-scan test with
  independent windows) runs without error.
- **First Colab start stopped after 10 minutes (2026-12-11).** On the full data, stage 2 could keep no fewer than
  0.64 of its units even with no threshold. Cause: the router ran in bf16, whose rounding makes many exactly equal
  affinities, and tied units kept picking the same lowest-numbered neighbour, so the matching stalled. Fix (d0fa985):
  router in float32, a tiny fixed jitter per pair to break exact ties, up to 64 matching passes. Measured at 30m
  size, W 4,000, bf16, no threshold: the floor fell from 0.32 / 0.60 to 0.17 / 0.16 kept per stage. No checkpoint
  of the stopped start was saved; the run restarted from scratch.
- Queue: `v9_group` (train `30m:rhyv`, 14k steps, noise-tuned decoder, whole-scan test on 16 scans) and
  `v9_group_ref` (`rhy`'s checkpoint, evaluation only, same decoder and test). Not started.

**Result (2026-12-12, Colab L4, code d0fa985; `v9_arms/30m_rhyv`, `v9_group_ref/30m_rhy`): fail, dropped.**
- Both scored with the same noise-tuned decoder; paired over 130 held-out windows (bootstrap 95%):
  Dice 0.5428 against 0.5441, difference −0.0013 [−0.0050, +0.0024], 64 of 130 windows better.
  Set accuracy +0.0019 [−0.0015, +0.0052]. Separate pieces 8% more (+125 per window [+101, +148]).
- Whole scans, independent windows, 16 scans: Dice 0.582 against 0.590, −0.008 [−0.028, +0.006], 4 of 16 better.
- Sampled Dice curve (18 windows) tracked `rhy` within 0.01 at every checkpoint (12k: 0.574 against 0.577).
  Held-out flow loss higher throughout (14k: 0.477 against 0.436) — the pooled core loses per-token detail that
  the ungroup skip only partly restores.
- Speed 0.85 s per step over the whole run, against 0.82 for `rhy` (which shared its card); the local 23% saving did
  not show at W 4,000 on the L4. Peak 8.4 GB.
- Group counts held the ½ target in both stages throughout. Early (step 2,000) groups grew with less noise (0.28 →
  0.14 groups per token); by 14k this faded (0.25 / 0.28 / 0.24 at t 0.1 / 0.5 / 0.9). Groups loosely follow organ
  borders (lung, liver) but mostly look like even 2–4-token blocks (`v9_group_final/learned_groups.png`).
- Gate: Dice does not beat `rhy`; pieces within 10%. Grouping is a tie at equal parameters, so it is not adopted.
  What we take from it: structure-following tokens bring nothing measurable at 16 mm tokens and this model size.

## 4g. A6. Whole-shell guidance for the sketch pass (2026-12-12, user's choice; build plan for review, not built)

**Why now.** Every route tried after 4c left the same gap: the generated 48 mm sketch scores 0.45 alone and 0.60 after
fill, against 0.70 and 0.79 for the true sketch. The sketch window already holds the whole body, so reach is not
the missing piece. What it is given of the shell is: each 48 mm block's shell is the *average* of its up to 27
skin tokens (`body_sketch.raw_blocks`), so the sketch pass sees a blurred person.

**Free check (2026-12-12, local, `a6_depth.py`, the `rhye` run's saved whole-scan codes, 16 held-out scans, noise-tuned
decoder; `E:/interior_data/a6_check/depth.json`).** Agreement with the truth by depth below the skin:

| depth (mm) | 0-16 | 16-32 | 32-48 | 48-64 | 64-96 | 96-128 | 128+ |
|---|---|---|---|---|---|---|---|
| share of the body | 22% | 22% | 19% | 16% | 17% | 4% | 0.3% |
| true sketch alone | 0.817 | 0.808 | 0.822 | 0.824 | 0.825 | 0.783 | 0.725 |
| generated sketch alone | 0.675 | 0.563 | 0.578 | 0.598 | 0.585 | 0.499 | 0.419 |
| true sketch, then fill | 0.872 | 0.828 | 0.842 | 0.846 | 0.850 | 0.788 | 0.688 |
| generated sketch, then fill | 0.767 | 0.627 | 0.640 | 0.658 | 0.645 | 0.531 | 0.454 |
| independent windows | 0.779 | 0.654 | 0.670 | 0.679 | 0.677 | 0.591 | 0.508 |
| autoencoder on true codes | 0.987 | 0.985 | 0.985 | 0.984 | 0.983 | 0.973 | 0.949 |

- The true sketch is flat with depth: a 48 mm sketch can carry the deep layout.
- The generated sketch is already 0.14 short **right under the skin**, where the shell touches it directly. The
  blurred shell does not pin even the outer layer.
- Below one token it is 0.24 short and flat to 96 mm: a step, not a fade, as M4 found for the fine model. So the
  shell's pull does not die out with distance. Either the sketch pass gets too little from the shell, or the shell
  cannot settle more. The two changes below tell these apart.

**What changes (flags on `rhye`; everything else as `rhye`).**
1. **Full shell in the sketch window (flag `F`).** Sketch windows get every 16 mm shell token of the scan
   (median 1,908, max 5,409) in place of the 48 mm block averages. These are the same tokens plain windows already
   see, so no new input layer. Sketch tokens plus shell come to median about 2,100, max about 6,200; past W
   the existing rule thins the shell at random (W 4,000 keeps all of it in most scans).
2. **Shell dropout and guidance (flag `G`).** In 10% of sketch windows every shell token is removed (Atlas's
   share for its cameras), with the skeleton and source token kept. At sampling, the sketch velocity is
   v = v(shell) + w · (v(shell) − v(no shell)). The weight w is picked on held-out scans from {0, 0.5, 1, 2}; w = 0 is
   the plain model. Fill windows stay as they are.
   The no-shell sample is itself a measurement: if it scores close to the shell sample, the sketch pass hardly uses
   the shell, and guidance has room. If it scores far lower, the shell is used and its information is the limit.

**Run.** One arm, `30m:rhyeFG`, fine-tuned from `rhye` at 30k steps to 36k, with a fresh optimiser. This is the same
form as the looped-sketch result (4d), whose 6k extra steps alone changed nothing at K = 1 (0.599), so that result is
the control for extra training. Whole-scan test on the same 16 scans:
- sketch alone and sketch then fill at w ∈ {0, 0.5, 1, 2};
- the no-shell sketch;
- true sketch, and independent windows;
- agreement by depth for each (as the table above).

| step | card | time | cost |
|---|---|---|---|
| free depth check | local | 20 min | done |
| build + local plumbing test (tiny model; full-shell windows fit, dropout, guided sampling) | local | under 20 min | none |
| `rhyeFG`, 6k steps + whole-scan test | Colab L4 | about 1.3 h | about 3 compute units |

**Gate.** Adopted if generated sketch then fill, at the best w, beats independent windows (0.628) with the paired
interval above 0 over the 16 scans. A stronger result also closes the near-skin gap (0-16 mm, 0.675 → toward 0.817).
- If full shell helps but guidance adds nothing, keep `F` and drop `G`.
- If the no-shell sketch is nearly as good as the shell sketch at w = 0 but no w helps, the sketch pass's
  problem is not the shell, and the next route is the sketch model's own capacity or training length (stage 4).
- If neither change moves the sketch, the shell carries less of the deep layout than we assumed, and that bounds
  what any shell route can give.

**Result (2026-12-12, Colab L4, 55 min, code c049811; `v9_arms/30m_rhyeFGn`): fail, not adopted.** 16 held-out whole
scans, noise-tuned decoder; paired against independent windows of the same model (bootstrap 95%).

| whole scan from | Dice | pieces | minus independent windows |
|---|---|---|---|
| true sketch, then fill | 0.798 | 2,049 | +0.173 [+0.137, +0.209], 16 of 16 |
| true sketch alone | 0.708 | 4,652 | |
| generated sketch alone: no shell / w 0 / 0.5 / 1 / 2 | 0.390 / 0.463 / 0.476 / **0.480** / 0.476 | 7,146 / 5,919 / 5,740 / 5,663 / 5,685 | |
| generated sketch, then fill: w 0 / 0.5 / 1 / 2 | 0.607 / **0.612** / 0.610 / 0.610 | about 1,970 | best −0.013 [−0.022, −0.005], 5 of 16 |
| independent windows | 0.625 | 2,039 | |

Agreement by depth (`a6_check/depth_fg.json`; before = `rhye` in the table above):

| depth (mm) | 0-16 | 16-32 | 32-48 | 48-64 | 64-96 |
|---|---|---|---|---|---|
| generated sketch, before | 0.675 | 0.563 | 0.578 | 0.598 | 0.585 |
| no shell | 0.581 | 0.512 | 0.536 | 0.553 | 0.541 |
| full shell, w 0 | 0.679 | 0.574 | 0.585 | 0.606 | 0.593 |
| full shell, w 1 | 0.690 | 0.583 | 0.593 | 0.623 | 0.615 |
| true sketch | 0.817 | 0.808 | 0.822 | 0.824 | 0.825 |

- **Gate failed.** The best guided sketch then fill still loses to independent windows.
- **The shell is used.** Without it the sketch loses 0.073 [0.054, 0.098], on all 16 scans, most of it near the skin
  (0.10 in the outer 16 mm).
- **Full resolution adds almost nothing over the blurred shell** (0-16 mm: 0.675 → 0.679 at w 0). So the near-skin gap
  to the true sketch (0.14) was not the averaging. Guidance adds a little at every depth (+0.01 to +0.02), and
  nothing more past w 0.5–1.
- **Reading.** Of the plan's three outcomes, this is the last: neither change moves the sketch much. The shell
  settles about 0.07 of the sketch, and the model already takes that from a blurred shell. The rest of the gap
  to the true sketch (0.23) is the sketch pass's own drawing, not missing shell input. That points at capacity and
  training length (stage 4) rather than at more conditioning.
- Plain windows of this run: Dice 0.574, pieces 1,316 (`rhye` 0.569 / 1,818); that is the 6k extra steps.
- Pictures (private): `E:/interior_data/a6_check/vis/` (s0249, s0045, s0466).

## 4h. A13. Rotary with a mirror axis: free check (2026-12-13, user's question; no arm trained yet)

**Idea.** Rotary lets attention compare tokens by their offset along each axis. Adding the depth axis helped (A11);
replacing the grid by body positions hurt (`rhyq`). A further added axis: each token's unsigned distance from the
body's midplane, so a token and its left-right counterpart share a value. It lets the two sides be compared; it does
not force symmetry (heart and liver stay as they are).

**Free check (local, CPU, `a12_mirror.py`, 16 held-out scans, results `v9_checks/mirror_check.json`).** Midplane per
scan from its left/right unit pairs (normal: main direction of right-minus-left centroids; offset: mean pair midpoint).
Gate set before the run: G2 (no loss on `rotcheck.py`'s measure) together with either G1 (the stand-in gains at least
0.02 across the midplane) or G3 (the mirror partner's code beats a not-mirrored control at the same distance and
depth, and closes at least a quarter of the gap to the grid neighbour).

| position scheme (stand-in AUC) | same unit, under 21 cm, 8 scans | same unit, 16 scans | same family, across the midplane |
|---|---|---|---|
| grid | 0.575 | 0.621 | 0.581 |
| grid + depth | 0.626 | 0.670 | 0.651 |
| grid + depth + mirror | 0.642 | 0.669 | 0.658 |
| grid + mirror | 0.576 | 0.623 | 0.579 |

| the other token | share of a token's code variance it explains |
|---|---|
| mirror partner (82% of body tokens have one) | 0.175 |
| random token at the same depth | 0.020 |
| same distance and depth, not mirrored | 0.036 |
| grid neighbour | 0.413 |

- **G1 fails** (+0.008), **G2 passes**, **G3 passes**: partner minus the not-mirrored control is +0.140 (95% 0.089 to
  0.189), 37% of the gap to the grid neighbour. By family: muscles 0.56-0.79, lung 0.51, kidney 0.43, femur 0.43;
  liver 0.03, heart negative. **Gate passed on G2 + G3.**
- What it says: the partner's content is informative, but the axis as a position hardly helps the stand-in, so expect
  a gain below depth's +0.02. Unpaired families gain about as much as paired ones (0.38 against 0.39): most of this is
  general left-right likeness of fat and muscle, not organ pairing.
- For a training arm: the midplane is within 1-9 mm on 13 scans but 13, 18 and 31 mm off on three with few left/right
  pairs, so it needs a sturdier fit (all bone and skin tokens, not unit centroids). Upper-arm muscle is strongly
  negative (1,290 rows), to be looked at with the arm data.
- Other anatomy axes noted and not checked: fraction along the nearest bone (for limbs and posed bodies), height as a
  fraction of the trunk.

**Arm `rhyM` (user go 2026-12-13; code 6afa91b, queue step `v9_mirror`).** `rhy` plus flag `M`: a fifth rotary axis,
each token's unsigned distance from the midplane (`body_flow.mirror_axis`); skeleton tokens at their origin's distance,
the source token unturned. Wavelengths from two token steps to the largest distance in training. No new weights. The
32 channel pairs of a head go 8 / 6 / 6 / 6 / 6 to x, y, z, depth, mirror (`rhy`: 8 each to four axes), so y, z and
depth each give up two pairs: a loss on those axes would show as more pieces or a higher held-out loss.

*The midplane (`a13_midplane.py`, 57 held-out scans, against the left/right structure pairs' midpoints).* It must come
from what a character also has (outline and bone frames), not from labels. Three rules tried:

| rule | off by, median | 90% | worst |
|---|---|---|---|
| bone frames' left-right axes | 3.0 mm | 6.8 mm | 56 mm, normal 79 deg off (a cut pelvis: its frame fell back to principal axes) |
| outline's mirror plane (reflection matching of the 4 mm skin points) | 5.7 mm | 12.8 mm | 18.8 mm |
| **outline's direction, through the midline bones' centres** | **3.5 mm** | **10.3 mm** | **19.4 mm** |

The third is used: no blow-ups, and the pairs' own spread about their best plane is 3.1 mm in the median (10.7 mm at
90%), so it is at the floor of what the pairs can tell. On token centres alone the reflection matching locked to the
16 mm grid; the 4 mm skin points (already in `body_depth_v1`) avoid that.

*Run.* 30M, 14k steps, same data, seed, 130 windows and 16-scan whole test as `rhy` (reference `v9_group_ref`, noise-tuned
decoder). Colab L4, started 2026-12-13. Local smoke (6 scans, 4 steps) ran end to end.
*Gate.* Adopted into the recipe if, paired over the 130 windows, Dice is not lower than `rhy` (bootstrap 95% interval
not wholly below zero) and either Dice is higher (interval above zero) or pieces fall by at least the amount rotary
itself gave (a seventh). Paired structures (kidneys, lungs, femurs, left/right muscles) are reported apart.

*Result (2026-12-13, 114 min on the L4, `v9_arms/30m_rhyM`, score `a13_score.py`): gate failed, flag `M` not adopted.*
Paired against `rhy`, differences `rhyM` minus `rhy` with bootstrap 95% intervals:

| measure | `rhy` | `rhyM` | difference |
|---|---|---|---|
| Dice, 130 windows | 0.544 | 0.542 | -0.003 (-0.005 to -0.000) |
| pieces per window | 1564 | 1564 | -0.6 (-15 to +14) |
| token-set accuracy | 0.681 | 0.681 | -0.000 (-0.003 to +0.002) |
| whole-body Dice, 16 scans | 0.590 | 0.581 | -0.009 (-0.020 to +0.002) |
| held-out loss | 0.4355 | 0.4372 | |

Left/right structures as a group: -0.001 (-0.005 to +0.002); the rest: -0.004 (-0.007 to -0.001). By family, only the
humerus bone gained (+0.021, +0.006 to +0.037) and the femur bone lost (-0.013, -0.019 to -0.007); kidneys -0.015
(-0.030 to 0.000). Reading: the free check's G1 was the honest one. Given grid and depth, the distance from the
midplane is information the model already has (the midplane is nearly a grid plane: tilt median 0.1 deg), and the
pairs taken from y, z and depth cost slightly more than the fifth axis returned. The free check's passed gates (G2, G3)
measured that mirror partners are alike, not that the model fails to use it. Not carried into the next retrain.

*Arm pose in the data (`a14_armpose.py`, 2026-12-13, user's suspicion for the elf's arms).* Of 1,226 cached scans, 234
hold most of an upper arm (20 cm or more of humerus bone or muscle). Shoulder-to-elbow direction from the trunk's
downward axis: raised or overhead (over 120 deg) in 188 scans, at the side (under 30 deg) in 46, within 15 deg of a
T-pose in 18 at most. A T-pose arm is close to unseen. Candidate routes, none run: pose the character's arms to the data
with its rig, generate, carry the interior back (no training); bone-cylinder rotary axes (along, out from, around the
nearest bone); limb tokens resampled in the bone's cylinder (new limb autoencoder and a generator retrain).

*Arms-at-the-side elf test (2026-12-13, queue step `v9_elf_side`, 13 min on an L4; files under `v9_elf_side/` in the
private repo).* Her mesh and fitted atlas were posed with her AccuRIG skin weights (one rigid turn per arm about its
shoulder, linear blend; weights at any point from its 8 nearest skin points) to 16.7 deg from straight down, the median
of the scans' at-the-side group. The same 300M 60k model generated the interior; each T-pose body voxel then looked up
the posed volume where the pose sends it (3.2% of the moved voxels land outside the posed body). Inside her arms
(skin weight of an arm over a half, 7.6 litres), old T-pose generation against the carried-back one:

| unit | T-pose: ml / pieces / share in largest piece | at the side, carried back |
|---|---|---|
| bone humerus left | 241 / 20 / 21% | 177 / 1 / 100% |
| bone humerus right | 192 / 22 / 35% | 250 / 7 / 69% |
| muscle humerus left | 1307 / 17 / 100% | 903 / 3 / 100% |
| muscle humerus right | 974 / 6 / 85% | 901 / 3 / 100% |
| breast in the arm | 587 | none |
| femur bone and muscle in the arm | none | 279 (hands hanging beside the thighs) |

In the render the arm bones run unbroken from shoulder to wrist where they were scattered blobs. Pose is confirmed as
the main cause of the elf's arm failure; the remaining errors are the hands (blobs, partly labelled as thigh) and the
blend at the shoulder. This is the no-training version of bone-cylinder tokenization.

*Bone-cylinder free check (`a15_bonecyl.py`, 2026-12-13): inconclusive.* Within one pose group, cylinder coordinates
(along, out from, around the arm's bone axis) predict an arm token's tissue better than grid + depth (AUC 0.87 against
0.78 at the side, 0.91 against 0.86 overhead). Across pose groups nothing carries over (0.62 to 0.64), but the
measurement is not sound: the `humerus` unit is the whole arm's bones (34 to 41 cm, so the fitted axis is not the
humerus); overhead arms are cut by the top of the scan at 20 to 23 cm, so "along the bone" means different anatomy in
the two groups; 16 mm majority labels are too coarse for the radial coordinate; codes are local for 22 arm scans only.
A sound version needs a humerus-only axis from voxel labels and arms matched for field of view. The a14 pose counts
use the same unit ("20 cm of arm bones", not of humerus); the angles stand.

## 4i. Direction-aware positions and turned limbs (2026-12-13, user's direction; two tests done)

The user's point: posing the input to match the scans is not the route. The model must fill poses it has not seen,
so the encoding has to know how a limb lies ("cylindric direction"). Build, with the autoencoder frozen:

| Part | What | Where |
|---|---|---|
| Turned limbs (`T<N>`) | A real arm is cut out of its scan (everything within 3 tokens of the arm bone), turned rigidly to a random direction, tokenised as the cache (cut faces are not skin), encoded with the frozen autoencoder. N% of training windows come from these crops. | `body_turn.py`, `jobs/turn_prep_job.py` |
| Direction-aware positions (`D`) | The rotary x, y, z of a token are its offset turned into its own bone segment's frame, so two tokens of one limb keep their relative position in every pose; each token also gets its segment's axes on the grid as an input. | `BodyFlow(bframe=True)` |
| Arm frames | The cache's humerus frame is the bone's principal axes; on a cut or bent arm it points anywhere (within 30 degrees of the arm in a quarter of 110 arms, either way round). Rebuilt from the arm's own direction for both arms of the test. | `body_turn.arm_frames` |

**A16: how many scans hold an arm (correction of the arm-pose table in 4h).** The earlier count used the whole extent
of the arm-bone label. That label also has stray voxels on the ribs (bone is assigned to the nearest segment, so ribs
beside a shoulder stump become "humerus"), which stretched shoulder stumps to "20 cm arms". By the largest connected
piece of arm bone (1st to 99th percentile along its main direction):

| Largest connected arm-bone piece | Sides (of 1,148 with any arm bone, 1,226 scans) |
|---|---|
| under 10 cm | 185 |
| 10 to 20 cm (shoulder stump, upper arm cut by the field of view) | 861 |
| 20 cm or more (a real arm) | 102, in 59 scans (89 sides in 51 training scans, 4 sides in 2 validation scans) |
| 30 cm or more (upper arm and forearm) | 53, in 34 scans |

Of the 102 real arms, 61 lie along the body (within 30 degrees of its long axis), 41 in between, none left-right.
So the generator has seen an arm in about 5% of its scans, and never a horizontal one. The arms-at-the-side elf
result stands (it used the same generator), but the "234 scans with arms, 188 raised" table does not.

**Gate (passed): can the frozen autoencoder rebuild a turned arm?** Four arms, each unturned and in three random
turns: arm units Dice 0.989 unturned, 0.960 to 0.962 turned; all units 0.961 against 0.912 to 0.926; set accuracy
0.990 against 0.972. The loss is the nearest-neighbour resampling; the autoencoder stays frozen. The encoder
reproduces the stored codes of an unturned scan to 0.010 spreads (rms).

**The test (queue steps `v9_turn_prep`, `v9_turn`).** Held-out directions: a cone of 30 degrees around the grid's
left-right axis, where a T-pose arm lies. Every 4th training scan with an arm is held out as well (validation has
only two). Training arms get 4 turns each, all outside the cone; test arms get 3 turns inside and 3 outside. Two 30M
arms, 14k steps, same data, 30% of windows from turned crops:

| Arm | Positions |
|---|---|
| `30m:rhyT30` (control) | today's: rotary on grid x, y, z and depth |
| `30m:rhyDT30` | rotary in each token's bone frame and depth, plus the frame's axes as input |

Score: sampled windows on the test arms' turned crops, decoded and compared with the turned labels (Dice over all
units and over the arm's units, pieces), apart for directions inside the cone and outside it; the usual region
windows on untouched validation scans show whether `D` costs anything on the trunk. `D` goes into the next retrain if
it fills the held-out directions clearly better than the control at no cost elsewhere. If both fail there, the next
step is pose-free cylinder tokens (a new limb autoencoder), asked first.

**Result (2026-12-13, `v9_turn`, L4, 18 + 173 minutes).** Data: 264 training crops from 37 arm scans, 156 test crops
from 15 scans (78 in the cone, 78 outside). Differences are `D` minus control, paired per crop, 95% interval from a
bootstrap over scans.

| Test crops (arm units Dice; autoencoder ceiling 0.97) | Control | `D` | Difference |
|---|---|---|---|
| Directions in the held-out cone | 0.626 | 0.667 | +0.041 (+0.027 to +0.055) |
| Directions outside the cone | 0.636 | 0.663 | +0.027 (+0.009 to +0.044) |

| Untouched validation scans (all units Dice) | Control | `D` | Difference |
|---|---|---|---|
| Head (13 windows) | 0.537 | 0.506 | -0.032 (-0.047 to -0.018) |
| Thorax (49) | 0.483 | 0.461 | -0.021 (-0.027 to -0.016) |
| Lumbar (23) | 0.517 | 0.513 | -0.003 (-0.015 to +0.010) |
| Pelvis (22) | 0.594 | 0.595 | -0.001 (-0.013 to +0.007) |
| Femur (23) | 0.608 | 0.606 | -0.005 (-0.020 to +0.007) |

Three readings. (1) The held-out cone was not harder than the rest for the control (0.626 against 0.636): random
turns alone already carry over to a direction 30 degrees from the nearest seen one, so this test does not show what a
direction far from all training does. (2) `D` helps the turned arms in every direction, and also makes more stray
pieces there (+85 in the cone, +40 outside, on about 1,100). (3) `D` costs on head and thorax, so the rule above is
not met and `D` does not go into the retrain as it is. The cost follows the quality of the stored frames. They are
each bone's principal axes, and over 300 cache scans the share of scans whose frame axes lie within 30 degrees of
the common direction is: pelvis 0.98, lumbar 0.96 to 0.99, femur 0.85 to 0.89, neck 0.83 to 0.95, thorax 0.61 to
0.88, head 0.49 to 0.88, humerus (mostly shoulder stumps) 0.24 to 0.91. By unit group the loss of `D` on untouched
scans is arm units -0.064, girdle -0.041, neck -0.037, head -0.029, legs +0.005. Where the frame is the same from
scan to scan `D` is free; where it is rebuilt from the bone (the turned arms) it helps; where it points anywhere it
hurts. This is a correlation over six parts, not a controlled test.

**Correction and second test (2026-12-13, user go).** Looking closer before rebuilding, two statements above were
wrong and one cause was missed.

- The stored arm frames are good. On 70 real arms the stored long axis lies 3 degrees (median) from the arm's own
  direction, 91% within 30 degrees, 9% the wrong way round. The earlier "a quarter within 30 degrees" was counted on
  the chest-wall pieces first mistaken for arms. The large spread of humerus frames is real pose (arms up or down).
- The frames are not plain principal axes (`body_frames.py`: joints, vertebra lines, a body left-right). What is
  unreliable is a frame built from a bone the scan cuts: median spread around the usual lying orientation 39 degrees
  for a thorax built from cut vertebrae against 7 for a whole one, 43 against 13 for a cut head, 21 against 5 for the
  lumbar spine. 494 of 1,226 scans hold such a segment.
- Missed: `D` turns each token's offset into its own segment's frame, with a hard switch at the segment border. Two
  neighbouring tokens in different segments then sit in unrelated coordinates wherever the two frames differ, and at
  the shoulder they differ by the arm's pose (155 degrees typical between arm and chest).

The fix (flag `Q`, `body_turn.canon_axes`): each segment's axes are taken against that segment's axes in the template
body (`body_coords`, the median pose), Q = T^T A. A body in the usual pose has one Q for all its segments, so
positions do not jump at segment borders; a limb turned away is turned back to the template's. A view-dependent
segment (`data/frame_flags_v1.json`, from the frame records' own "partial" and "cut" marks) takes the Q of the
nearest sound segment along the bone tree, else the usual lying orientation. Median spread of Q after the repair
(before): head 8 (29), thorax 7.5 (10; 90th percentile 28 against 48), neck 10 (15), lumbar 6 (7), pelvis 6. Model
and inputs are otherwise those of `D`.

Second test (queue steps `v9_turn2_prep`, `v9_turn2`): as the first, with the held-out region widened to 60 degrees
around left-right, so a held-out direction is far from every training direction; arms `30m:rhyT30` (control) and
`30m:rhyQT30`. Same rule: `Q` goes into the next retrain if it fills the held-out directions clearly better at no
cost on the untouched scans. Files of the first test: `v9_turn/` in the private repository.

**Result of the second test (2026-12-13; `v9_turn2`, L4, 175 min, exit 0, commit 617f6bb).** Data: 264 training
copies from 37 arm scans (none inside the 60 degree region; 3 scans left out whose own arm lies in it), 156 test
copies from 13 held-out scans plus the 2 validation arm scans, half inside the region. Paired difference `Q` minus
control, bootstrap over scans, 95% interval (`score_turn.py` in the private repository, checked against the first
test's numbers).

| turned arm crops | control | `Q` | difference |
|---|---|---|---|
| arm units, inside the held-out region (autoencoder 0.97) | 0.621 | 0.666 | +0.045 [+0.032, +0.059] |
| arm units, outside | 0.634 | 0.665 | +0.031 [+0.019, +0.044] |
| all units, inside | 0.432 | 0.451 | +0.019 [+0.012, +0.025] |
| all units, outside | 0.441 | 0.454 | +0.014 [+0.007, +0.019] |
| pieces, inside (truth 114) | 1116 | 1181 | +65 [+44, +84] |
| pieces, outside (truth 117) | 1116 | 1193 | +77 [+54, +105] |

| untouched validation windows (all units) | control | `Q` | difference |
|---|---|---|---|
| all (130 windows, 57 scans) | 0.534 | 0.529 | -0.005 [-0.011, +0.001] |
| head | 0.583 | 0.557 | -0.027 [-0.039, -0.014] |
| thorax | 0.475 | 0.462 | -0.012 [-0.019, -0.006] |
| lumbar | 0.508 | 0.516 | +0.009 [-0.004, +0.020] |
| pelvis | 0.592 | 0.594 | +0.001 [-0.012, +0.011] |
| femur | 0.602 | 0.608 | +0.006 [-0.006, +0.017] |

By unit group in the untouched windows: arm -0.062 [-0.088, -0.040], neck -0.044 [-0.065, -0.025], girdle -0.031
[-0.060, -0.001], head -0.005, leg -0.003, other -0.001 (last three within noise). Validation loss 0.4432 against
0.4494.

Reading.

- `Q` against `D`: the gain on the turned arm crops is the same (+0.045 against +0.041 inside, +0.031 against +0.027
  outside). The cost on the untouched windows is about halved overall (-0.005, now within noise, against -0.013) and
  on the thorax (-0.012 against -0.021); head (-0.027 against -0.032) and the arm units of scans in their own pose
  (-0.062 against -0.064) are not repaired. One orientation per body removed the part of the cost that came from the
  segment borders, not the rest.
- The rule is not met: clearly better on the turned crops, but at a cost on head, thorax, neck and on real arms in
  their own pose. `Q` is not adopted.
- The held-out region is not harder for the control, at 60 degrees as at 30 (inside minus outside -0.013). A model
  with plain rotary positions, trained on turned arm crops, fills a direction it has never seen about as well as one
  it has. So on this test there is no unseen-direction gap for a direction signal to close, and the gain of `D` and
  `Q` is a general gain on turned crops (inside and outside alike), not a gain in the unseen directions.
- What the test does not cover: the crops are arms cut free (3 tokens of margin), with no body around them. The
  elf's failure is an arm in an unseen direction attached to a whole body. The test as built cannot show that case.

Open after this test: whether training with turned arm crops alone (the control arm, no direction signal) already
changes the elf's arms. Both checkpoints are kept (`v9_turn2/*/flow.pt`).

## 5. Order of experiments, by what depends on what (2026-12-09)

Status of the nine points (2026-12-10, after stages 1 and 2): **A1 adopted** (arm `r`; `u` dropped); A2 noted, not
adopted; **A3 adopted in its mixed form only** (one level for the generated tokens, clean known context; not one level
for every window); **A4 adopted** (arm `h`); **A5 dropped** (arm `j` worse, so stage 3's 100M pair is dropped); A6
open; **A7 built and tested: the idea holds, its anchor pass does not yet** (stage 2 result); A8 next (section 5,
"A8 proposal"); A9 not for now.

### Stage 0. Free measurements (local, no training). They decide things, so they come first.

| # | measurement | on | decides |
|---|---|---|---|
| M1 | decoder tolerance: true codes plus error up to the generator's own size, decoded, pieces counted (`tolerance.py`) | autoencoder | **A8, and how every later piece count is read.** If the decoder amplifies small errors, a decoder-only fine-tune on noised codes is costed and, once done, all arms are rescored with it (their checkpoints stay valid). |
| M2 | anchors decoded without their neighbours, lone tokens against small blocks (`anchors.py`) | autoencoder | **A7's anchor shape**, which fixes the training masks of stage 2. |
| M3 | noise ladder: true windows noised to a level, denoised from there, pieces and Dice per level; the error split into leftover noise and smooth wrong guesses | E1c 56k model | **A4** (adopt only if shattering starts at heavy noise); **early evidence for A5** (leftover noise supports clean output); says whether refinement steps are the weak part (A3). |
| M4 | agreement and pieces by depth below the skin (`depth.py`) | E1c 56k samples | **A6** (a fall-off with depth gives guidance or a whole-shell summary a motive). |
| M5 | attention reach of the existing layers | E1b 14k model | early evidence for **A1**; not a gate. |

**M1 result (2026-12-09, 130 windows, `v9_checks/tolerance.json`).** True codes plus scattered Gaussian error, sized as
a fraction of the generator's own code error (which is 0.81 of the codes' spread):

| codes decoded | pieces per window | agreement with truth |
|---|---|---|
| truth labels | 372 | 1 |
| true codes | 979 | 0.986 |
| + 1/8 of the generator's error, scattered | 1,148 | 0.982 |
| + 1/4 | 1,816 | 0.974 |
| + 1/2 | 6,070 | 0.944 |
| + all of it | 29,063 | 0.748 |
| the generator's output | 1,410 | 0.647 |

- The decoder amplifies scattered error steeply: a quarter of the generator's error size, scattered, already makes more
  pieces than the generator.
- The generator's error is mostly not scattered: it makes 1,410 pieces where scattered error of its size makes 29,063,
  and it agrees with the truth less (0.647) than that scattered error does (0.748). Its error is mostly smooth and
  wrong (shapes in the wrong place); the confetti comes from a small scattered remainder, worth about 1/8 to 1/4 of
  its error, magnified by the decoder.
- Consequences: a decoder-only fine-tune on noised codes is a real candidate against the pieces (to be costed); the
  arms are still needed, and Dice and pieces must be read as two different faults: smooth error (Dice) and
  scattered error (pieces).

**A8b. Decoder-only fine-tune on noised codes: build plan (2026-12-11, user go to plan; not yet run).**
- **Why now.** CoordAE (Yang et al., arXiv 2612.10521, 2026-12-07; images only, no code released) replaces the VAE
  latent with coordinates into shared learned grids. Not adopted as a whole: its 130M generator does not beat the
  VAE baseline in its own table (gFID 1.67 against LightningDiT 1.35), its reconstruction is worse (rFID 0.92 against
  0.28), and switching would mean re-encoding every scan and retraining every generator, for a gap that is mostly
  generation (true codes 0.98 Dice, generated 0.54), not reconstruction. Its one ingredient with a large ablation
  effect is noise on the latent while the decoder trains: nearby latents must decode alike (without it rFID 0.96 ->
  4.75, gFID 10.6 -> 14.3). That is the remedy M1 already pointed to for our scattered-error confetti.
- **What changes.** The encoder is frozen, so every code, every generator checkpoint and every saved sample stays
  valid; only the decoder moves. Starting point: `t2u_ae/8_set_rk8/ae.pt`.
- **Training.** Same data, crops and set loss as the autoencoder's own training (`t1_ae_job.py`). Each crop's true
  codes get scattered Gaussian error with a size drawn evenly from 0 to 1/4 of the generator's measured code error
  (M1: the scattered remainder is about 1/8 to 1/4 of it; 0 keeps clean reconstruction in the mix). The loss is on the
  true labels, so the decoder learns to read a slightly wrong code as the nearest clean layout.
- **Scoring (local, free once trained).** (1) True codes: Dice and pieces must not fall (ceiling 0.983 Dice, 979
  pieces). (2) M1's tolerance ladder again: pieces against error size. (3) Rescore the saved samples of `rh`, `rhy`
  and the sketch run with the new decoder: pieces and Dice, against the old decoder on the same codes.

| run | card | time | cost |
|---|---|---|---|
| plumbing test | local | about 10 min | none |
| decoder fine-tune | Colab L4 | about 1 h | about 3 compute units |
| rescoring (true codes, ladder, three arms' samples) | local | under 20 min each | none |

- **Gate.** Adopted as the decoder for all later scoring if generated samples lose at least a third of their excess
  pieces (pieces above the true-code decoding) with Dice not lower, and true-code Dice drops by no more than 0.005.
  If pieces fall but generated Dice falls too, the decoder is smoothing real thin structure away: not adopted, and the
  piece clean-up (A8 steps 1-2) stays the route.

**A8b result (2026-12-11).** Fine-tune: Colab L4, 46 min, 6,000 steps, noise up to 0.2025 of the code spread
(`t2u_ae_nz/8_set_rk8n`, code 612880f). Its own check on the 57 held-out scans' true codes: Dice 0.9848 (old
0.9842), held-out loss 0.0302 (old 0.0311). Rescoring (local, `a8b_rescore.py`, `dec_ft/a8b_rescore.json`): the
same codes decoded by both decoders on 33 held-out windows (every fourth of the 130); pieces are counted per leaf
here, so compare them only between the two decoders, not with M1's counts.

| codes | pieces, old decoder | pieces, new | Dice, old | Dice, new |
|---|---|---|---|---|
| true codes | 2,295 | 2,090 | 0.981 | 0.982 |
| + 1/8 of the generator's error, scattered | 2,452 | 2,148 | 0.977 | 0.979 |
| + 1/4 | 3,188 | 2,406 | 0.968 | 0.972 |
| + 1/2 | 8,420 | 4,409 | 0.920 | 0.944 |
| `rh` samples | 3,743 | 2,959 | 0.530 | 0.532 |
| `rhy` samples | 3,736 | 2,955 | 0.547 | 0.550 |
| `rhye` (sketch run) samples | 3,351 | 2,725 | 0.580 | 0.582 |

- **Gate passed; adopted.** Generated samples lose 21% of all pieces; of their excess over true-code decoding, `rhy`
  keeps 865 of 1,442 with each decoder's own baseline (40% gone) or 660 against the old baseline (54% gone). Dice is
  not lower anywhere (slightly higher), and true-code Dice rose rather than fell.
- The decoder is now about twice as tolerant of scattered error (half the generator's error: 4,409 pieces against
  8,420). It does not touch the smooth error: Dice on generated codes moves by only 0.002-0.003.
- From now on all arms are scored with `t2u_ae_nz/8_set_rk8n`; the encoder is unchanged, so every code set and
  generator stays valid. Numbers above this line were scored with the old decoder.

**M2 result (2026-12-09, 12 whole scans, `v9_checks/anchors.json`).** True codes with everything but the anchors
zeroed, three tokens of gap between anchors; agreement with the truth inside the anchors:

| anchor | alone | with all neighbours |
|---|---|---|
| one token | 0.937 | 0.983 |
| block of 2 tokens per side | 0.965 | 0.983 |
| block of 3 tokens per side | 0.973 | 0.984 |

Anchors stand on their own: a lone token keeps 95% of what it shows with full context, a 2-token block 98%, a
3-token block 99%. **Decision for A7: blocks of 2 tokens per side** (most of the gain; a 3-token block costs 3.4 times
the tokens of a 2-token one for one more point). The anchor pass therefore yields a usable coarse body by itself.

**M4 result (2026-12-09, 130 windows, `v9_checks/depth.json`).** Agreement with the truth by depth below the skin:

| depth | share of the body | generator | autoencoder |
|---|---|---|---|
| 0-16 mm | 16% | 0.805 | 0.989 |
| 16-32 mm | 18% | 0.634 | 0.986 |
| 32-64 mm | 35% | 0.624 | 0.984 |
| 64 mm and deeper | 31% | 0.599 | 0.985 |

The autoencoder is flat, so depth is not a decoding problem. The generator is good in the first token under the
skin and then drops in one step to about 0.6, with little further fall to the centre. So what the shell settles
directly is one token deep; from 2 cm inwards the model is about equally unsure everywhere. (The outer layer is
also the easiest tissue, skin and fat, which accounts for part of the step.) For A6: the motive is real, deep
tissue is under-determined, but the shape is a step and not a fade, which points less at turning the local shell
up (guidance) and more at giving the model what the local shell cannot: the whole person (the anchor pass of A7).
A6 stays open; judged again after A7's gate.

**M3 result (2026-12-09, 64 windows, `v9_checks/ladder.json`).** True codes noised to a level, denoised from there
(t = 0 pure noise, 1 clean):

| start | agreement | pieces | one forward: share of the error that is leftover input noise | likeness of the error between neighbours |
|---|---|---|---|---|
| pure noise | 0.650 | 1,441 | 0% | 0.27 |
| t = 0.25 | 0.896 | 1,372 | 2% | 0.11 |
| t = 0.5 | 0.945 | 1,278 | 6% | 0.08 |
| t = 0.75 | 0.970 | 1,133 | 20% | 0.06 |
| t = 0.875 | 0.980 | 1,043 | 40% | 0.05 |
| autoencoder on true codes | 0.986 | 1,008 | | |

- **Wrong shapes are decided in the first quarter of the path.** Given the truth at t = 0.25 the model ends at 0.90;
  from pure noise at 0.65. Everything after t = 0.25 costs 0.09 in all. The error there is smooth (neighbours alike,
  0.27) and none of it is leftover noise: the model commits to a wrong layout. Supports **A4** for Dice, and the
  anchor pass of **A7**.
- **Confetti is added all along the path, most in its second half.** Of the 433 pieces above the autoencoder's, 69
  come before t = 0.25, 94 by 0.5, 145 by 0.75, 90 by 0.875, 35 after. Towards the clean end the error turns
  scattered (likeness 0.05) and up to 40% of it is leftover input noise. Supports **A5** (clean output) and **A8**
  for the pieces; **A4 would not remove them**.
- Refinement works for accuracy (from t = 0.5 the model reaches 0.945) but not for cleanliness.

**M5 result (64 windows, `v9_checks/attention.json`).** Share of a token's attention on tokens within one step
(chance 0.13%): layers 1-4: 0.2-0.7%; layer 5: 4.6%; layers 6-8: 17-23%; layers 9-10: 6.7% and 2.5%. The first four
layers hardly tell neighbours from the rest; locality appears from layer 5. Supports **A1** as a way to give the
early layers what they lack; with M1 (most error is smooth) it is no longer expected to be the main fix.

**After stage 0.** Two faults: wrong layout, decided at heavy noise (A7, A4, training length), and confetti, added
in the later steps and magnified by the decoder (A8, A5, A3). A4 gets an arm; the decoder fine-tune is costed.

### Stage 1. Single changes, 30M, 14k steps, one shared control (E1b `30m:x`). ~12 units.

| arm | point | depends on |
|---|---|---|
| `u` fine input features | A1 | nothing |
| `r` rotary on the grid | A1 | A7's decision only through its range: wavelengths reach the body's length |
| `o` one noise level | A3 | nothing |
| `j` clean-code output | A5 | nothing (M3 tells early what to expect) |

Each arm changes one thing, so each gain is attributable. They run together. If M3 supports A4, its arm joins here;
if M4 supports A6, a shell-dropout arm joins here.

**Stage 1 result (2026-12-09, 130 windows; all arms 30M, 14k steps, 1,074 training scans, B 4, W 4,000, AdamW 2e-4,
seed 0; results `v9_arms/` in the private dataset).** Each arm changes one thing against E1b `30m:x`:

| arm | Dice | pieces | set accuracy | held-out loss | completion Dice |
|---|---|---|---|---|---|
| control `x` | 0.479 | 2,080 | 0.634 | 0.406 | 0.372 |
| `u` fine input features | 0.481 | 2,094 | 0.639 | 0.403 | 0.367 |
| `r` rotary + QK-norm | 0.480 | **1,784** | 0.634 | **0.351** | 0.373 |
| `o` one noise level always | 0.498 | 2,133 | 0.652 | – | **0.210** |
| `j` clean-code output | 0.448 | 3,047 | 0.592 | – | 0.330 |
| `h` noise-heavy levels (median t 0.17) | **0.529** | 2,339 | **0.670** | 0.476 | 0.387 |
| `rh` (combined) | 0.529 | 2,075 | 0.668 | – | **0.435** |
| `rho` (combined) | 0.537 | 2,152 | 0.677 | – | 0.375 |

- **A4 (`h`) is the gain:** Dice up in every region. M3 said the layout is settled before t = 0.25; drawing levels
  there trains exactly that part.
- **A1 (`r`) is the cleanup:** no Dice, but the lowest held-out loss and a seventh fewer pieces. With `h` the Dice
  gains do not add, the piece cut does (2,075 against 2,339), and completion is the best so far. **`rh` is the recipe.**
- **A3 (`o`)** gains a little and wrecks completion, which needs clean known tokens beside noisy ones. Kept only as
  one level for the generated tokens with clean context.
- **A5 (`j`)** is worse on everything; our 64-value tokens are small, Atlas's motive (wide tokens) does not hold.
- Per-arm checks (`v9_arm_checks/`): every arm is good in the outer 16 mm (0.77-0.79 agreement) and drops to 0.55-0.62
  below; noise-heavy arms lift the deep bands most; rotary cuts pieces per litre at every depth (`rh` 9-14% below
  `h`). The 56k E1c control (Dice 0.556, 1,411 pieces) still beats every 14k arm: length stays the largest single
  factor. The attention check does not apply to rotary models (it does not rotate) and is not read for them.

### Stage 2. Spread-out generation (A7), on the winners of stage 1 combined.

One 30M run with the three kinds of window of section 4b (plain, anchor pass, fill), anchors shaped as M2 decides.
Depends on: A3's result (its rule is the rule of all three kinds), A1's winner, M2.
Gate: whole scans assembled by anchors then fill against chain order. The same test measures the drop from true
to generated anchors, which decides **A9's own-output training**.

**Stage 2 result (2026-12-10, 16 whole validation scans, 3-4 windows each; `v9_arms/30m_rhs`, `v9_whole/`).** Arm
`rhs` = `rh` + A7 as built in section 4b (thirds of plain, anchor-pass and fill windows; anchors 2x2x2 blocks by
farthest-point sampling, share 1/64 to 1/8; no loss on clean tokens). On plain windows it equals `rh` (Dice 0.528),
so the extra window kinds cost nothing. Whole scans:

| assembly | model | Dice | pieces | share at seams | accuracy at seams / inside |
|---|---|---|---|---|---|
| anchors then fill, **true anchors** | `rhs` | **0.659** | 3,273 | 12% | 0.817 / 0.798 |
| independent windows | `rh` | 0.569 | 3,000 | 10% | 0.692 / 0.715 |
| chain (each window given the earlier ones) | `rh` | 0.557 | 2,898 | 8% | 0.633 / 0.711 |
| anchors then fill, nearby anchors only | `rhs` | 0.546 | 3,221 | 10% | 0.696 / 0.696 |
| anchors then fill, generated anchors | `rhs` | 0.536 | 3,274 | 12% | 0.717 / 0.694 |
| outside in, rings from the shell (user's idea, 2026-12-09) | `rh` | 0.531 | 2,879 | 86% | 0.642 / 0.930 |
| outside in, after an anchor pass | `rhs` | 0.510 | 3,430 | 91% | 0.652 / 0.933 |

- **Anchors are worth 0.10 Dice when right, and our anchor pass does not make them right.** The weak part is the
  first sketch of the body, not the fill and not the seams (at 3-4 windows per scan only ~10% of tokens are at a
  seam, and independent windows already do well there).
- **Outside in** makes each ring well inside (0.93) but puts 85-90% of tokens on a ring boundary (0.64). Not adopted;
  a model trained on ring context would still pay for the boundaries. Neither model had seen ring context, so this
  is a first look, not a final verdict.
- **Research (interior-research session, 2026-12-10, `side-session-notes/.../coarse-global-layout-research.md`):**
  reliable first stages see the whole object at once at low resolution (MAISI, XCube, PDD, Lumiere); coarse layouts
  built patch by patch (LT3SD, SemCity, BlockFusion) show our anchor-pass errors. The second stage is made robust by
  training it on noised coarse input with the noise level given (Cascaded Diffusion, Pyramidal Flow), then on its
  own outputs (Diffusion Forcing, Self Forcing). **Next for A7: one window holding the whole body at 48-64 mm tokens
  (2,000-4,000 tokens) as the anchor pass; fill trained on noised anchors.** Build plan in section 4c.

**Skin distances in each interior token (user's idea, 2026-12-10; arm `rhg`, flag `g`; dropped).** Each interior
token's 64 signed skin distances concatenated with its noisy code before `zin`. Against `rh`: Dice 0.530 vs 0.529,
set accuracy 0.672 vs 0.668, pieces 2,184 vs 2,076, held-out loss 0.447 vs 0.435. Agreement by depth (0-16, 16-32,
32-64, 64+ mm): 0.794 / 0.619 / 0.610 / 0.590 vs 0.790 / 0.609 / 0.606 / 0.587, with more pieces per litre in every
band. The shell tokens already give this through attention; the deep layers are weak for other reasons (first sketch,
decoder). Its completion score (0.151) is not meaningful: the test zeroes the hidden side's distances, never seen
in training.

**A8 proposal (2026-12-10; steps 1-2 approved and started 2026-12-10).** What the decoder is (`body_ae.py`): 8 transformer blocks over
the 16 mm code grid, then each token is unpacked to 32 channels per 2 mm voxel, one 3x3x3 convolution, and a 1x1 head
to the leaves. So almost all of its spatial reasoning is at 16 mm; at voxel level it has one small smoothing step.
Two faults to treat separately: the floor (978 pieces on true codes, truth 372) and amplification (M1: a quarter of
the generator's error, scattered, already gives 1,816).

1. **Measure first (local, no GPU job).** Size of every stray piece from the autoencoder on true codes and from `rh`
   samples, against the truth's own piece sizes per structure. If the extra pieces are mostly a few voxels, step 2
   removes most of the floor for free.
2. **Clean-up after decoding (no training).** Pieces smaller than the truth's own smallest pieces of that structure
   (a size taken from the training labels, per structure, not set by hand) are given to their neighbours.
3. **Decoder-only fine-tune on imperfect codes.** Encoder frozen, so the codes, the generator checkpoints and every
   arm stay valid; only decoding changes. Training codes: true codes (so clean Dice holds), true codes plus scattered
   error up to the size M1/M3 measured, and the generator's own clean guesses on noised true windows (the real error
   shape), each with the truth labels as target. The same idea as the image models' decoder fine-tunes on their
   generators' latents. It can remove confetti; it cannot fix wrong layout (Dice), which stays the generator's job.
4. **Only if 3 levels off:** a stronger voxel-level part (a few convolution blocks at 4 and 2 mm, as Atlas's
   convolutional decoder). On clean codes a deeper 2 mm refiner lost before (finer-tokens test), so it is tried only
   with the noisy-code training of 3, where it has a reason to help.

Gate: clean-code Dice not below 0.98; pieces on true codes, on codes + 1/4 scattered error, and on `rh` samples; then
all arms rescored with the new decoder. Smoke on a small card first; cost shown before the full run.

**A8 steps 1-2 result (2026-12-10, `rh`, 130 held-out windows; `v9_a8/` in the private repo).** Pieces counted as the
job counts them (26-neighbours, outside excluded). The extra pieces are crumbs: of `rh`'s 2,069 per window, 1,647 are
1-7 voxels and 341 are 8-63; a stray piece (no voxel on the truth's same class) has median size 2 voxels, and all
strays together hold 1.2% of tissue voxels. Large pieces (512+ voxels): 32 per window against the truth's 38. The
truth itself has 263 pieces of 1-7 voxels per window, and in whole training scans most structures are one piece, with
1-voxel crumbs in fat layer (~54 per scan) and other soft (~29); so "smaller than the truth's smallest piece" would be
1 voxel and remove nothing. Clean-up used instead: pieces below S voxels take the class of the nearest kept voxel; S
the power of two with the best Dice on half the scans, tested on the other half:

| decoded from | S chosen | test Dice before / after | test pieces before / after | truth pieces |
|---|---|---|---|---|
| `rh` samples | 256 | 0.513 / 0.513 | 1,995 / 103 | 380 |
| true codes (autoencoder) | 0 (flat to S = 16: 0.980, 140 pieces) | 0.980 / 0.980 | 1,017 / 1,017 | 380 |

- **The piece count is cosmetic.** Removing 95% of the pieces moves Dice by under 0.001 on either input. The gap to the
  truth (Dice 0.51 against 0.98) is layout, not crumbs; the decoder is not where the generator loses.
- Every later piece count is reported with and without this clean-up (S fitted per model as here). Step 3 (decoder
  fine-tune) is not needed for pieces and is not run unless a later result points at the decoder.
- **Consequence for A10 (latent forcing):** its expected gain was mostly fewer pieces, which the clean-up gives for free.
  The smoke run goes ahead (already running); the full arms are run only if it shows a Dice gain, since Dice is where
  the generator is short.

**A10. Latent forcing for the 2 mm detail (build plan, 2026-12-10, for review; nothing built).** Source: Baade et al.,
*Latent Forcing: Reordering the Diffusion Trajectory for Pixel-Space Image Generation* (ICML 2026, arXiv 2602.11401,
code MIT). One transformer denoises a coarse latent and the raw pixels in the same tokens (the two inputs added per
patch, no extra tokens), each on its own noise time; the latent is cleaned first, then the pixels; the latent is
then thrown away, so nothing is decoded and nothing is lost to a decoder. Their order test: latent first FID 12.4,
mixed 13.5-21, pixels first ~55. Training the pixel phase with the latent slightly noised (up to 25%) took FID 16.5
to 10.9. Clean-output prediction for the pixel half (each token holds 768 raw values).

Why it fits us: our decoder is where clean Dice stops (0.98) and where pieces come from (978 on true codes, ~2,000
on `rh` samples, M1 amplification). Here the detail is generated, so it can correct a slightly wrong sketch instead of
magnifying it. Our codes are their latent; our 2 mm labels are their pixels.

What changes (`body_flow.py`, flag `L`; everything else as `rh`):
1. **Detail per token.** The 8x8x8 voxels of a 16 mm token, each label written as 6 sign bits (51 classes; analog
   bits, Chen et al. 2023): 3,072 numbers per token. Read out as the class whose bit pattern is nearest. Unknown
   voxels carry no loss (partial-label rule). Labels from the job's existing `nodes` (already downloaded; no new data).
2. **Inputs.** Noisy detail -> 128-wide bottleneck -> d, added to the token's code input (as the paper); a second time
   embedding for the detail's own time. Output: a second head d -> 3,072, clean-detail prediction with the paper's
   velocity weighting. Codes keep velocity prediction (our arm `j` lost on 64-number codes; the paper's reason for
   clean output is many raw values per token, which holds for the detail half only). ~3.5M extra weights.
3. **Schedule (cascaded, the paper's winner).** A training step is a code step or a detail step, half each (the paper
   is flat over 0.3-0.5; half is the neutral choice). Code step: as `rh` (noise-heavy code times), detail fully
   noised. Detail step: detail time drawn as `rh` draws its times, the code at a time in [1 - beta, 1]. Loss weights
   set from measured running loss sizes so the two halves count equally (the paper's rule), not set by hand.
4. **Sampling.** 32 code steps (as `rh`), then detail steps with the code held clean; no decoder. Step count of the
   detail phase from the smoke run (the agreement-vs-steps curve), not chosen in advance.

Arms (30M, 14k steps, B 4, W 4000, same split, seed, 130 held-out windows): `rhL0` (beta 0: clean codes in detail
steps) and `rhL25` (beta 0.25, the paper's best). Control: `rh` (done). Scores: Dice, pieces, set accuracy, depth
bands, and **detail from true codes** (only the detail phase, given the true codes: the decoder's 0.98 / 978 pieces is
the number to beat). Gate: pieces clearly below `rh`'s 2,076 with Dice not below 0.529; detail-from-true-codes pieces
below the decoder's 978.

Order and cost: (a) local tiny-settings test (shapes, loss falls, both phases sample), free; (b) smoke on a small
Colab card, 2k steps, VRAM and step time profiled, no ask; (c) the two arms on an A100: `rhg` ran 0.27 s/step, so
~1.1 h each plus ~0.5 h scoring, ~3.5 A100 hours in total, asked first with the cost table. Risks: 3,072 outputs per
token may train slower than codes (the smoke run's loss curve shows it); analog bits may blur thin structures (the
depth and thin scores show it); a decoder-free model loses the free re-use of our codes for other heads.

**A10 smoke result (2026-12-10, `v9_lf_smoke/30m_rhL25`, A100, 2,000 steps; stopped there).**

| at 2,000 steps | `rh` | `rhL25` |
|---|---|---|
| sampled Dice (18 windows) | 0.388 | 0.360 |
| held-out code loss | 0.700 | 0.968 |
| detail from true codes: Dice / pieces | decoder 0.985 / 834 | 0.773 / 9,411 |
| seconds per step / peak GB | 0.21 / 7.5 | 1.07-1.22 / 10.4 |

Detail steps 4 / 8 / 16 / 32 (true codes): Dice 0.782 / 0.787 / 0.789 / 0.789, so 8 are enough. The codes learn
slower (half the steps are detail steps), the generated detail is far below the decoder and much noisier, and a step
costs 5x (the bit tensors are built on the CPU). With the A8 result (pieces are cosmetic, the gap is layout), there is
no reason to expect a Dice gain from 14k steps: the full arms are not run. A10 is shelved; code kept behind flag `L`.

### Stage 3. Size (A5's follow-up). Dropped 2026-12-10: arm `j` lost, so there is nothing to scale.

100M pair, clean output against velocity, 14k steps: does size pay more or less with clean output. Decides the size
of the long run.

### Stage 4. The long run (asked first, with a cost table).

The recipe that survived stages 1 to 3, at the size stage 3 supports and at least E1c's length; then the first
completion round. Waits for the head and body merge (decision 3).

**Long-run plan (2026-12-12, user: "go to the long run"; for review, not started).**
- **Recipe:** `rhye` (rotary positions, noise-heavy levels, depth axis, the 48 mm sketch kind). The sketch kind is
  kept, although sketch-then-fill lost at 30M, because the open question is exactly whether a bigger, longer-trained
  model draws the sketch well. Sketch windows are cheap (about 2,000 tokens). Its whole-scan test reports both
  assemblies; independent windows stay the default until the sketch beats them. Full shell (`F`) and guidance (`G`)
  are left out (4g: under 0.02). Noise-tuned decoder; A8 piece clean-up in scoring.
- **Size and length:** the 8 mm-era scaling runs (G3/G5) found 4× the steps paid twice what 3× the size paid, and
  picked 300M. Windows are still 4,000 tokens, so their step times carry over: 300M ran 0.54–0.73 s per step on an
  A100 (G5, G3), and 30M `rhg` ran 0.27 s per step (A10 smoke).
- **Order:** a short profiling run on the chosen card first (speed, memory, a held-out score, no ask needed under the
  small-run rule), then the run, saving every 2,000 steps so a dropped session resumes. Evaluated every 10k steps
  on 18 windows (sampled Dice), at the end on all 130 windows plus 16 whole scans.

| option | card | steps | time | cost (A100 13.1 units/h, L4 2.3/h) |
|---|---|---|---|---|
| a. 30M (today's size) | L4 | 100k | 14–22 h | 32–51 units |
| b. 300M | A100 | 60k | 9–12 h | 120–160 units |
| c. 300M | A100 | 100k | 15–20 h | 200–265 units |
| profiling run before b or c | A100 | 500 | about 20 min | about 5 units |

- **Data (decision 3).** Today's codes hold the trunk, the head as TotalSegmentator labels it (no eyes, teeth or
  tongue), femur and humerus but no shin, foot, forearm or hand, and no hair or cloth covers. Adding the MARROW heads
  (U2–U4), the limbs (C4) or covers (C3) changes the autoencoder's classes, so the codes are re-encoded. A long run
  on today's codes is then continued on the new codes, not repeated. Its first 50k+ steps learn
  the body layout, which the new labels refine rather than replace. The cost of that continuation is unknown until
  tried. Waiting for U2–U4 and C4 first costs a few days of data work and about 10 units of autoencoder fine-tuning.

**Long-run result (2026-12-13, option b on today's codes, Colab G4 RTX PRO 6000, 0.30 s/step, 37.8 GB peak,
about 5.1 h, about 65 units).** Run `v9_long`, weights and full results in the private repo under `v9_long/`.
- Held-out loss 0.434 → 0.358 → 0.331 → 0.319 → 0.313 → 0.312 at 10k…60k steps: still falling at 60k, but slowly.
- Sampled Dice on the 18 tracking windows: 0.574, 0.605, 0.643, 0.659, 0.667, 0.674.
- **Final, all 130 held-out windows: Dice 0.636** (decoder ceiling 0.982, set accuracy 0.742).
  By region: head 0.693, thorax 0.604, lumbar 0.597, pelvis 0.673, femur 0.703.
  Whole scans (8 with a score): 0.693.
- Best structures: outside 0.96, femurs 0.88–0.90, brain 0.89, neck bone and muscles 0.81–0.83.
  Worst: gallbladder 0.06, left atrial appendage 0.11, pancreas 0.26, kidneys 0.37–0.41, spleen 0.46,
  humeri 0.45–0.47. Small, movable abdominal organs stay the weak point.
- Pieces: 1,004 per window against 372 in the truth (the decoder alone gives 827), so stray fragments remain.
- Earlier 30M `rhye` best was 0.574 on a different window set, so the size+length gain is not measured on equal
  terms; a 30M arm scored on the same 130 windows would settle it (cheap, on an L4).

**Rikka through the long-run generator (2026-12-13, user's ask: how it carries over to anime figures).** Queue step
`v9_rikka`, Colab L4, 9.4 min; input `rikka_body/` (elf_body.py on her original-pose figure: bones from her 16 atlas
slice fits by atlas_warp.py, size 1.527 m per mesh unit from the robust leg fit because her shoes spoil the foot
measures, 1.50 m tall in shoes, 48 litres with hair and clothes, 15,444 tokens, no neck segment found); result
`rikka_body/gen_v9_300m_60k_indep_s0.npz`, 9 windows, 999 pieces after the rule (4,026 raw).
- Carries over: skull and brain, and the trunk organs in the right places and order (lungs, heart, liver, gut;
  spleen 135 ml, kidneys 133 / 71 ml, pancreas 42 ml, which the elf lacked).
- Does not: no spine, pelvis or upper femurs to speak of, ribs in fragments, lungs 1.1 l (left 0.2 l), brain 2.9 l,
  the crossed lower legs fused into one bone mass, fat filling cardigan, skirt and hair.
- Reading: the elf's thin dress left her outline close to a body; Rikka's thick cardigan and skirt hide the trunk and
  hips, and the generator takes cloth for body. The gap is the covered shell (cloth-sim augmentation, plan v8 14.14)
  and poses outside the scans, not anime proportions as such.

### Which findings carry forward

| finding | used by |
|---|---|
| E1c: steps remove a third of the pieces, flat at the end | length of every later run; the long run |
| E1 / E1c: body coordinates give nothing on plain generation | A1 on the grid only |
| E2 / E1c: completion with a clean visible side works (0.93) | A3; the fill pass of A7 |
| G4: one step nearly equals the full sample | read together with M3 for A4 and A3 |
| G5 / G3: steps paid twice what size paid | stage 3 retests it under clean output |
| G6: per-token losses do not fix confetti | A9's critic stays with F3 |
| M1 | reading of all piece counts; A8's remedy |
| M2 | masks of stage 2 |
| M3 | A4; expectation for `j` and `o` |
| M4 | A6 |
| stage 1 winners | the recipe of stage 2 |
| stage 2 gate | A9 own-output training; how whole bodies are assembled |
| stage 3 | size of the long run |

## 6. Risks

- The rotary result on the explainer page is a worked example, not a measurement of our model. Our model may already
  attend to its neighbours; A1 is the measurement.
- A3 gives up per-token noise, which the plan relied on for joining windows. If joined windows drift, Atlas's own
  answer is training on the model's own outputs, which is close to the EM step we already plan.
- The parts may not add. The combined run after the single steps exists to find that out on the small model.
- 978 pieces from the autoencoder remain whatever the generator does (A8).
- The whole-body sketch for A7 is a new model at a new token size; if pooled 16 mm codes do not reconstruct a
  coarse body, a small coarse autoencoder is needed first.

## 7. Decisions for the user

1. ~~Per-token noise (v8 14.13)~~ Agreed 2026-12-09: A3 is a step, tested by one arm with one noise level only.
2. ~~Body coordinates as the rotated positions~~ Decided 2026-12-09: grid positions only; A1 has two arms (`u`, `r`).
3. **Order against the head and body merge.** A1–A7 run on today's body codes while U2–U4 are prepared; the long 300M run waits for
   both. Agree?

## 4j. Plain-structure direction, stage one: five tissues (2026-12-13/14)

User direction: generate the plain structure (tissue shells), leave naming to a later labeller. Stage one keeps only
bone, muscle (tendon inside), air (lungs only: no gut-gas unit in the cache), fat, soft organ. The merge is a copy
(`body_tissue5_v1`, `body_tissue5.py`); original labels untouched. Same recipe as the v9_turn2 control
(`30m:rhyT30`, 14k steps, turn_v2 arms re-cut from the copy), queue steps t5_ae, t5_codes, t5_turn_prep, t5_flow,
t5_elf, v9_turn2_keep. Colab L4, about 10.6 units.

Autoencoder gate (20 validation scans, shell error mm, five-tissue vs 51-unit merged): bone 0.09 vs 0.16, muscle
0.08 vs 0.14, fat 0.10 vs 0.14, soft organ 0.15 vs 0.22, air 0.13 vs 0.21; bone and muscle piece counts at truth.

Generator, 156 turned test arm crops, both read as tissues (control -> five tissues, paired bootstrap over scans):

| tissue | Dice | shell error mm | pieces |
|---|---|---|---|
| bone | 0.575 -> 0.618 (+0.043 [+0.035, +0.052]) | 4.93 -> 4.36 (-0.57 [-0.82, -0.37]) | 195 -> 148 |
| muscle | 0.620 -> 0.631 (+0.011, noise) | 4.57 -> 4.41 (noise) | 236 -> 271 (worse) |
| fat | 0.719 -> 0.725 (noise) | 2.36 -> 2.33 (noise) | 511 -> 404 |
| soft organ (little in arm crops) | 0.033 -> 0.043 | 21.4 -> 23.3 | 327 -> 192 |

Reading: a real but modest gain on bone and fewer stray pieces; muscle and fat unchanged. Naming was not the main
limit at this size: shell error stays 2-4 mm against an autoencoder ceiling of 0.14-0.17 mm, so the generator
itself (size, steps) is the limit. Elf: cleaner pelvis, ribs and leg bones than the control; arms similar.
Not tested here: hair/cloth masking, whole-body windows by tissue, a bigger model.

Flaw in that comparison, found 2026-12-14: on the merged cache the arm-bone unit no longer exists, so the
five-tissue run took the cache's weaker humerus frames for turned crops and plain scans, while the control rebuilt
arm frames from its labels. The handicap was on the five-tissue side, so the gain above is a lower bound. Fixed
with `ARM_CACHE` (frames from the original labels).

### 4k. Five tissues, big retrain (option A, user go 2026-12-14)

Recipe `300m:rhyc50T30`, 60,000 steps from scratch, G4 (96 GB): half the windows from covered copies (hair/cloth
masking, `cov_t5`: 2,205 copies with their own depth; 22 unreadable ones are skipped), 30% of the rest from turned
limb crops (`turn_t5c`: 264 arm and 248 leg training copies drawn in every direction, plus the 156 test arm copies
of turn_v2 unchanged), no sketch pass, decoder fine-tuned on noised codes (`t5_ae_nz`, NOISE_REL 0.2025 reused
from the 51-unit measurement). Queue steps t5_dec_ft4, t5_cov, t5_turn_all2, t5_long_smoke, t5_long, t5_long_elf.

Preparation notes: the first leg run listed arm scans only and made no leg crop (fixed: 36 leg-only training
scans); the fine-tune needs a 20 GB card and a high-memory runtime (a T4 fails either way); its gate passed
(clean Dice 0.988 vs 0.987 before). Turned copies were encoded on a T4 (codes differ from the stored ones by
0.015 of the spread, half-precision arithmetic). Profiling, 500 steps: 0.354 s/step, peak 35.7 GB.
From this run on the queue is started through the Colab CLI (`notebooks/colab_cli`).

**Result (2026-12-14, `t5_long`, 373 min on the G4, 0.369 s/step with evaluations, peak 37.2 GB, about 78 units
with the fine-tune and profiling).** Held-out sampled Dice by step: 0.730 (10k), 0.773 (20k), 0.795 (30k),
0.816 (40k), 0.822 (50k), 0.826 (60k); held-out loss 0.374 and nearly flat over the last 20k steps.

| run (five tissues read out) | steps | held-out Dice, 130 windows | stray pieces (truth 321) | turned test arms, in / out of cone |
|---|---|---|---|---|
| named-unit control `v9_turn2_keep` (30M) | 14k | 0.527 | 1625 | 0.424 / 0.433 |
| small five-tissue `t5_flow` (30M) | 14k | 0.738 | 1096 | 0.564 / 0.574 |
| big retrain `t5_long` (300M) | 60k | **0.808** | **738** | **0.633 / 0.636** |

By region: head 0.819, thorax 0.787, lumbar 0.781, pelvis 0.846, femur 0.846 (autoencoder ceiling 0.988).
Covered copies (57 held-out): Dice 0.802 against 0.808 on the same scans uncovered, so the cover costs 0.006;
7.2% of the cover volume is still decoded as tissue (autoencoder 0.3%). Turned arms score the same inside and
outside the held-out cone, so direction no longer matters; they stay well below the trunk (0.63 against 0.81).

The elf (`t5_long_elf`, picture `t5_long_elf/elf_long.png`, private): arm bones are continuous along both arms,
legs are clean, and 11% of her shell volume is now read as cover, concentrated at the top and back of the head
(her hair), so the skull is head-sized instead of filling the hair. Not judged by the user yet.

Per tissue on the 156 turned test arm crops (same truth in all runs, paired, bootstrap over scans; `judge_t5.py`):

| tissue | Dice: control → small → big | surface distance mm: control → small → big |
|---|---|---|
| bone | 0.575 → 0.618 → **0.721** | 4.93 → 4.36 → **2.91** |
| muscle | 0.620 → 0.631 → **0.717** | 4.57 → 4.41 → **3.44** |
| fat | 0.719 → 0.725 → **0.781** | 2.36 → 2.33 → **1.91** |

Every gain of the big run over the small one is outside the bootstrap interval (bone +0.103 [+0.092, +0.114],
muscle +0.086 [+0.073, +0.100], fat +0.055 [+0.049, +0.061]). Bone and muscle come in fewer pieces (bone 148 →
123, muscle 271 → 204); fat in slightly more (404 → 429). Soft organ in arm crops stays unusable (Dice 0.08).

**User verdict (2026-12-15).** After the interactive elf page the user prefers the old named-unit 300M model
(12 Dec elf) over `t5_long`, except for its arms. Next generator work therefore builds on the named-unit model
and carries over two things from the five-tissue line: the turned-limb crops (arm fix) and the covered copies
(hair and cloth read as cover). Both need re-encoding with the named-unit autoencoder. In elf pictures the true
input shell outline is drawn behind every model's output.

### 4l. ENHANCE.PET 1.6k: what it adds (2026-12-15, label archives only, no images yet)

Mirror `enhance-pet-1.6k` (286 GB). Measured from the detail tables and the label archives
(`enhance_prep/` in the private dataset: `bones.json`, `bones_summary.json`, `label_mapping.md`, `examples.png`).

- Adults: 1,674 of 1,683 kept (4 under 18, 5 with no age dropped). AutoPET 1,010, Leipzig 384, Careggi 199,
  UC Davis total-body 81.
- Scanned length (median): AutoPET 0.98 m, Leipzig 0.98 m, Careggi 0.86 m, UC Davis 1.94 m.
- Arms: at least one whole humerus in 1,363 scans; whole upper arm + forearm in 203 (hands too in 191).
  Whole humeri are held up in about 85% of cases (the PET arms-up position) and down in 15%
  (all 81 UC Davis scans, part of Careggi and Leipzig).
- Legs: whole femur in 245 scans; femur + tibia + fibula in 219 (137 AutoPET, 81 UC Davis); feet in about 214.
- Labels: bones everywhere (including hand, forearm, lower leg, foot), organs, heart and vessels, ten named
  muscles. Body composition (fat, muscle) covers only an L3 slab. No skull, brain, bowel, breast, spinal cord
  or whole-body muscle and fat: those units need TotalSegmentator on the CT, as for the current set.

Whole = not touching the first or last slice and at least 0.8 of the median length of uncut bones of that kind
(a reporting line, not a training value).

### 4m. Direction change by the user: sections along the middle line (2026-12-16)

The user judges the 3D token route wrong at the root for a body: a head is one convex ball, a body is branching
tubes that move. New direction, in their terms: a middle line through limbs and torso from the shell; grey-value CT
sections cut across it; a 2D, trace-aware, autoregressive flow-matching image generator as in Atlas, with the trace
as a data-alignment precondition; judged by CT picture losses on key sections instead of 3D Dice. Reasons given:
image flow matching reaches near-original detail without coarse/detail stages or compartment preprocessing; partial
scans are usable; much derived data. Joints: jitter the section normal at each joint inside the joint's range of
motion. Putting sections back into 3D: stacked sections on a known line are a volume in straightened coordinates,
warped back to the pose (no depth model). ENHANCE.PET conversion is on hold; its 332 limb scans are the first data.

First look (`enhance_prep/sections_first.png`, private; `sections.py`, four scans fetched from the mirror by range
reads with `fetch_ct.py`): sections square to the bone, re-centred on the limb outline, forearm and lower leg framed
by their two bones. Forearm, thigh and lower leg line up across people and across arms-up and arms-down scans. The
upper arm does not yet: in CT it lies against the chest (arms down) or the head (arms up), so its section holds
other body parts and needs the limb cut free. A 5 mm scan shows streaks in sections not parallel to its slices.
