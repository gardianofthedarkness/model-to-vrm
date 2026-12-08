# Plan: body compartments, hair and cloth, limbs, and MARROW-level heads (2026-12-06, for review)

**Goal.** The real body generator stops shattering, keeps tissue out of hair and clothing, covers arms and lower legs,
and reaches MARROW-1.2's head quality inside the full body. It extends `plan-unify-head-body.md` (U1-U5) and replaces
its U4-U5 target: the model generates compartments, not 270 named leaves.

## Why it shatters now (the elf, 2026-12-06)

The 300M generator at 40k steps on the elf: whole trunk organs, but bones and muscles in confetti in the arms, legs
and head, and tissue inside her hair and cloth panels.

- **Labels.** MARROW-S0.2 trained on 7 tissue types cut from CT intensity: speckled truth, so speckled output (thin fat
  5.6x by volume, many fat pieces). MARROW-S1 switched to 14 compartments built from whole named structures
  (`game.py`), with the coarseness set by 16 mm tokens: coherent heads from then on. The body generator is back at
  S0.2's kind of target and finer: 270 leaves, among them intensity classes (subcutaneous fat, other fat, other lean,
  dense unlabelled, gas; 28 of the elf's 73 L). Unsure voxels flip between neighbouring leaves. G4 agrees: Dice 0.63
  at the 11 top groups against 0.38 at the leaves (autoencoder 0.98 / 0.94).
- **Shell.** The body generator never saw hair or clothing; MARROW's hair and cloth augmentation (NH) is what made
  MARROW-1.0 robust on the elf.
- **Limbs.** About 4% of the CT scans are dedicated leg scans and under 0.1% arm scans (`body-data-census.md`); there
  are no forearm, hand, shin or foot segments in the skeleton frames.

## Why the head is worse than MARROW (same data)

Not model size: MARROW's generator is about 14M parameters (width 384, 8 layers, `field_flow.py`); the body
generator is 300M. The differences are:

| | MARROW-1.2 | body generator (G5) |
|---|---|---|
| target | 14 compartments | 270 leaves incl. intensity classes |
| head in training | every item a head (684 items with mirrors and hair variants), 50k + 15k steps | 61 of 1,074 scans hold a head; windows centred at random, so few hold a whole head |
| shell | hair and cloth augmentation | bare CT skin |
| frame | head frame (ears, eyes) | body segment frames (`head` from skull and C1) |
| grid | 1 mm labels, 16 mm tokens | 2 mm labels, 8 mm codes in 16 mm tokens |

So "big enough" is first a matter of head exposure and target, then of size.

## Steps

**C0. Free check (local, minutes).** Cut the existing outputs (G5 samples, the elf) to compartments after decoding
and count pieces per compartment, against the truth cut the same way. Shows how much of the confetti is leaf flipping
inside a compartment (cured by the cut alone) and how much is between compartments (needs C2).

**C0 result (2026-12-06, 4 validation windows + the elf).** The truth itself is shattered: 2,900-7,000 pieces per
window, about 95% of them from intensity classes (gas, dense unlabelled, other fat, other lean, unnamed skeletal
muscle, subcutaneous fat). The 300M at 40k reproduces that count (4,200-7,100 pieces), mostly in the same classes; named
structures are nearly whole in the trunk (a few leaf flips: psoas right 174 pieces vs 3, erector spinae 96 vs 9).
Cutting to tree depth 2 brings the model's pieces close to the truth's (1.0-1.4x). So the labeller is the cause, as in
MARROW-S0.2: the intensity classes must be absorbed into whole units in C1, not kept as targets. The elf's limb
confetti is a separate cause (no limb data, C4).

**C1. Body compartments (CPU).** A cut of the unified label tree (U3), as decided for the body hierarchy: physics
units, each a union of whole named structures. Head: MARROW's 14 exactly, so the head is scored in MARROW's terms.
Body: each bone or bone group per segment and side, muscle groups per segment and side, lungs, heart, liver, kidneys,
spleen, gut, bladder, major vessels, breasts, brain, the fat layer under the skin, other soft tissue. Intensity classes
are merged into the unit they sit in (the subcutaneous fat sheet is its own unit; other fat / lean / dense / gas go
to other soft or the organ they touch). The cut's size (about 30-40 units) comes from the tree and the volumes, not a
hand list. Check: pieces per unit in the truth (a unit whose truth is already speckled is merged further).

**C1 result (2026-12-06).** `body_units.py`, rules fitted on 40 training scans (`data/body_units_v1.json`), checked
on all 57 validation scans: 51 units. Pieces per scan, median 11,107 at the leaves -> 515 as units (21x fewer). Organs,
femurs, pelvis, gut, brain, spinal cord, thigh and pelvis muscles: 1 piece each. Left: the fat layer (313 pieces, 0.7%
of its volume) and other soft (115, 0.6%); multi-bone units in several pieces by anatomy (ribs, clavicle + scapula;
humerus units also hold forearm and hand bones until C4 adds those segments). Merged as too small to generate at 16 mm:
adrenal glands -> other soft, head muscles -> fat layer (the head gets MARROW's 14 compartments in stage 2 anyway).
Rules: intensity pieces and every piece under one token join the unit holding most of their border; nothing tuned.

**C2. Small A/B before the real run (Colab L4).** 30M generator, 10k steps, same windows as G3: compartment target
(new autoencoder on compartments, as MARROW-VAE-S1) against the current leaf target cut to compartments. Scored on
compartment Dice and pieces per unit on the 57 validation scans, and on the elf by eye. About 2-3 h L4, ~6 units.

**C2 result (2026-12-06, Colab L4, ~13 units).** Units autoencoder (`t2u_ae`, T2's recipe on `body_units_v1`, 15k
steps): Dice 0.984. Both generators 30M, 10k steps, same 1,074 training scans; scored as units on G3's 117 final
windows (`c2/score.json`), units arm after the labeller's sub-token piece rule:

| | unit Dice | pieces per unit | pieces (117 windows) | stray share |
|---|---|---|---|---|
| ceiling, units autoencoder (raw) | 0.914 | 33.7 | 971 | 0.049 |
| ceiling, leaf autoencoder cut to units | 0.902 | 16.3 | 375 | 0.046 |
| **units arm** (+ piece rule) | **0.416** | **19.6** | **596** | 0.045 |
| leaf arm cut to units | 0.385 | 28.7 | 791 | 0.040 |
| units arm, raw | 0.414 | 67.0 | 2,397 | 0.056 |

Units win in every region (femur 0.496 vs 0.462, pelvis 0.485 vs 0.453, lumbar 0.417 vs 0.384, thorax 0.346 vs
0.319) with about a quarter fewer pieces. The elf (`viewer/elf_units_meshes.py`): 2,585 pieces as units vs 4,583 for
the leaf arm cut the same way. Lungs 52 + 30 pieces vs 132 + 175, femurs 14 + 6 vs 90 + 102, heart 10 vs 81, liver 23
vs 62; bone confetti down the legs mostly gone. Still left: other soft (668 pieces), the fat layer (510), the rib
cage (91, as before), and tissue in her hair and cloth panels (C3). The raw units arm is noisier than its ceiling, so
the piece rule stays part of decoding. Decision: units are the target from C2b on.

**C3. Hair and cloth on the body shell.** MARROW's NH augmentation (inflated hair shells, cloth shells, cloth mask)
extended to the body: hair down the back, skirts, drapes and hanging panels, sleeves, as variants per training scan.
Cloth simulated on CT bodies later (plan v8 14.14). Checked by the elf: no tissue in her hair or panels.

*C3 build plan (2026-12-07, for review).* Today the body model has only ever seen bare CT skin, and the elf's hair and
loose cloth enter as body (`elf_body.py`), so it fills them with tissue.

1. **Covers per training scan (CPU).** A cover is extra shell outside the skin whose target stays *outside*; the labels
   never change. It is placed with the scan's own segment frames (B0), so it hangs the same way on every body:
   - hair: scalp cap, long hair down the back, side locks, tails hanging from the head frame;
   - cloth: skirts and dresses from the waist or hips, loose sleeves and trouser legs (a tube with an air gap), capes
     and hanging panels from shoulders or waist, and thin skin-tight layers (one voxel, the swimsuit case: marked as
     cover but with body directly under it);
   - the elf's own cover (`covers/`, P4), laid on mirrored, as one more kind.
   Sizes (thickness, gap, length, flare) come from measuring the loose parts of the characters we have (the elf's mask
   from the figures archive, plus the other generated characters with a loose mask), not set by hand. Nothing is added
   outside the scanner's view. Two covered copies per training scan and one fixed copy per validation scan, stored as
   extra token sets (idx, shell features, a cover-share feature) beside `body_units_v1`. The new cells' codes come from
   the units autoencoder (`t2u_ae/8_set_rk8`), as for every other token.
2. **Input hint.** One new input number per token: the share of the cell's outer surface that is hair or cloth, as in
   `prep_v3.py` (a character gives it from its loose mask). Dropped to zero in half the covered windows, so the model
   also works for a character without a mask. The new input weights start at zero, so fine-tuning starts exactly from
   `t3u_flow/30m`.
3. **Test on an L4 (as C2b):** from `t3u_flow/30m`, 4,000 more steps, half the windows covered. Two arms: covers with
   the hint, covers without it. Control: C2b's plain arm (`c2b_flow/30m_h0`), already trained and scored, so not rerun.
4. **Scoring and gates.**
   - Plain validation scans: unit Dice within 0.01 of the control (the forgetting gate).
   - Covered validation scans: share of cover predicted as tissue under 5%, and unit Dice of the body under the cover
     within 0.01 of the same scans uncovered.
   - The elf: tissue litres inside her hair and loose cloth, before and after, and the viewer page with both models
     (input / output / see-through).
5. **After a pass:** covers stay on (about half the windows) for every later stage, C5's heads included; cloth
   simulation (14.14) replaces the hand-shaped cloth kinds later.

Cost: covers on one HF CPU job (about an hour on 16 cores, about $1) or locally overnight; the test about 1.5 hours on
a Colab L4 (2 arms in parallel plus scoring), a few compute units. Not done here: posed bodies (C4), and arms and legs
under sleeves beyond what the scans hold.

*C3 result (2026-12-07): big gain, gates not passed.* Covers made locally (`cov_v1`: 2,205 copies, median cover 3.6 L,
32 empty); test on a Colab L4. 64 training scans ran without covers: an upload during the encoding rewrote 128 copies
mid-transfer (fixed: no uploads while encoding, a size check after; the 128 intact copies are back on the hub but still
need their codes before covers become the default).

| model | plain Dice (57 val) | covered Dice | cover decoded as tissue | elf: tissue in her 23.4 L hair/cloth |
|---|---|---|---|---|
| control (`c2b_flow/30m_h0`) | 0.471 | 0.434 | 94.7% | 22.5 L |
| covers, no hint (`c3_flow/30m_c50`) | 0.464 | 0.450 | 30.4% | 15.9 L |
| covers with hint (`30m_c50k`) | 0.468 | 0.448 | 33.6% | 15.7 L |
| same, hint zeroed | | 0.448 | 42.3% | 17.0 L |

Autoencoder ceiling: 0.2% of cover decoded as tissue. Gates: forgetting passes (−0.007 and −0.004); cover as tissue
fails (30-34% against under 5%); covered Dice fails narrowly (−0.015 and −0.019 against 0.01; the control is −0.037).
The hint does not help: the arm with it leans on it (42% without) and is no better than the arm without it. On the
elf the gain is much smaller than on the validation covers: two thirds of her hair/cloth is still tissue, about half
of it even more than 32 mm from her body. Her cover is 47% of her body volume, the very top of the drawn range
(uniform up to 47%, median 3.6 L), so she sits in the tail of what was trained.

**C4. Limbs.** Data (details in `body-data-census.md` and `limb-data-research.md`):

| source | coverage | count | licence / access | status |
|---|---|---|---|---|
| TotalSegmentator leg and polytrauma scans | trunk into the legs | ~150 reach the thigh, ~47 legs | CC BY 4.0 | in the data now |
| VSDFullBody | whole body, post-mortem, hands in view | up to ~104 | CC BY-NC-SA | copied privately; use waits on decision D2 (post-mortem CT) |
| Healthy-Total-Body CTs (TCIA) | brain to feet, 30 healthy adults, 3-6 timepoints each | 30 | segmentations CC BY 4.0; CT images under NIH controlled access | needs an access request by you |
| ENHANCE.PET 1.6k | whole/total-body PET/CT, 130 CT-derived regions | 1,683 | terms not yet read | to check |
| NMDID | head to toe | 15,249 (filter out minors) | custom DUA bans derivative works | written question to NMDID first, by you |

Labels on limb scans: TotalSegmentator `appendicular_bones` (licensed; academic key, private jobs) plus `total` and
`tissue_types`. Frames: `body_frames.py` gains forearm, hand, shin and foot segments from those bones. Pose: CT arms
lie along the body or above the head; segment frames carry most of the pose, a T-pose check runs on the elf.

*C4 build plan (2026-12-07, for review).* Today the body model's units stop at the femur and humerus: knee, shin, foot,
elbow, forearm and hand have no segments, no bone or muscle units, and fall into "other soft" or the nearest trunk
segment. C4 uses only data already allowed: the TotalSegmentator CC BY scans. VSD (D2), Healthy-Total-Body and NMDID
join later as partial scans (U2) if you decide on them; nothing here waits for them.

1. **Count first (CPU, local).** Per training scan, which limb parts are in view, from its own labels and body mask:
   thigh, knee, shin, foot; upper arm, elbow, forearm, hand (a part counts when its bone reaches past the joint and the
   body continues beyond it). Output: scans per part and side, and the elf's parts for comparison. Go/no-go per part
   comes from these counts (shown to you), so a part with only a handful of scans is not built yet.
2. **Distal bone labels (Colab L4, private).** TotalSegmentator `appendicular_bones` (academic key, private job) on the
   scans that reach a distal part: tibia, fibula, patella, tarsals, metatarsals, radius, ulna, carpals, metacarpals,
   phalanges. `tissue_types` already gives muscle and fat there. Pseudo-labels, so the weights stay non-commercial
   (fits the project).
3. **Frames.** `body_frames.py` gains knee, ankle, elbow and wrist joints and shin, foot, forearm and hand segments
   from those bones, the same way as femur and humerus (cut bones reported, never guessed). Checked on 10 scans and on
   the elf's T-pose (her arms are out sideways; CT arms are down or above the head, so this is the pose check).
4. **Units.** New leaves and units per new segment and side: bone and muscle (shin, foot, forearm, hand); fat and
   skin stay the shared "fat layer". The existing data-derived units fit decides merges (e.g. hand bones into one unit),
   not by hand. New cache `body_units_v2` (CPU), trunk units unchanged.
5. **Autoencoder.** The units AE gains the new output classes and is fine-tuned on all scans; gate (as T2): every new
   unit's reconstruction Dice reported, old units within 0.01 of `t2u_ae`. Codes re-encoded (`codes_t2u2`, with covers).
6. **Leg stage, then arm stage** (as C2b): from `c3_flow/30m_c50` (covers kept on in half the windows, no hint: big
   gain, no forgetting, even though C3's 5% gate failed), 4,000 steps with windows centred on legs, 50% replay; then
   the same for arms. Gate per stage: no earlier region drops more than 0.01 unit Dice, with several samples per window
   so the gate is above the noise. Arms and legs run as one stage instead if their counts are small.
7. **The elf.** Units of her arms and legs, viewer page (input / output / see-through), litres per new unit against
   the CT median for her size.

*C4 step 1 result (2026-12-07, `limb_count.py`, `E:/interior_data/c4/limb_count.json`).* From each scan's own labels:
the TotalSegmentator scans hold almost no limb past the knee or elbow. Femur in view in ~550 scans per side, median
11 cm; its far end (the knee) in view in 26 / 23 scans; body continuing past it at least 10 cm in 3 / 4 scans, at
least 30 cm in 2 / 3. Humerus in view in ~555 per side, median 5 cm; body past its far end at least 5 cm in 12 / 9
scans, none 10 cm. So shin, foot, forearm and hand cannot be learned from this data: step 2 onwards needs the
whole-body scans (VSD, decision D2; Healthy-Total-Body; ENHANCE.PET once its terms are read).

Cost: steps 1, 3, 4 on CPU (local, a few hours); step 2 about 1-2 h on a Colab L4 (~200 scans); step 5 about 2-3 h;
step 6 about 1.5 h per stage. Each Colab step is small (L4, a few compute units). Not done here: hands and feet beyond
what the CT scans hold (they are rare in view), muscles per name in the limbs (units only), the long real run (C6).

**C5. Heads at MARROW's level inside the body model.**
- Same 14 head compartments (C1), the head-only scans (HaN-Seg, PDDCA) added as partial scans (U2), C3's hair variants.
- Head exposure at least MARROW's: a share of windows centred on the head so the head sees at least as many training
  items as MARROW-1.2 did (684 items × 65k steps worth); the share is set from that count, not by hand.
- **Gate:** on MARROW's 20 test heads, every head compartment within 0.02 of MARROW-1.2's median Dice, with the body
  compartments at C2's level or better.
- Size: start at 300M (G5). If the head gate fails while exposure is met, a head-window scaling check (300M vs 1B,
  short runs) before the long run; costed and asked first.

**C6. Real run.** After C0-C5 pass: one long schedule (G5 showed late gains), costed and asked first.

## Training design: one model, staged by region with replay (decided 2026-12-06)

One shared generator over the whole body; separate region models are ruled out (user: the transition between models
loses whole-body context). Training goes by region instead of one mixed batch:

1. **Trunk** (most data; the current base).
2. **Head**: MARROW's 14 compartments, head-only scans, hair variants, plus trunk replay.
3. **Legs**, then **arms** (C4 data), each with replay of the earlier regions.
4. **Whole bodies**: a short mixed run so neck, shoulders and hips join (windows condition on neighbours by
   diffusion forcing).

Two conditions:
- **Replay against forgetting.** Each stage mixes in a share of earlier regions; the share is set by a forgetting gate
  (no earlier region drops more than 0.01 compartment Dice), not by hand.
- **One label tree, per-region cuts.** Each region's compartments are a cut of the one tree; the autoencoder learns
  their union once (later stages only add output classes), so the codes stay valid across stages.

**C2b. Staging test (Colab L4, ~3-4 h, under 10 units).** 30M, trunk then head: fine-tune without replay vs with
replay, against one mixed run over trunk and head. Measures forgetting before the long run is committed.

**C2b result (2026-12-07, Colab L4).** Stage 1 = C2's units 30M (10k steps, usual window mix). Stage 2 = 4,000 more
steps from it, four ways; `jobs/c2b_job.py`, results in `c2b_flow/`. Unit Dice on all 57 validation scans, sampled
windows per region (13 head windows):

| | head | thorax | lumbar | pelvis | femur |
|---|---|---|---|---|---|
| stage 1 | 0.417 | 0.403 | 0.461 | 0.528 | 0.541 |
| head only, no replay (h100) | **0.517** | 0.334 | 0.266 | 0.320 | 0.326 |
| 75% head, 25% replay (h75) | 0.500 | 0.417 | 0.449 | 0.508 | 0.518 |
| 50% head, 50% replay (h50) | 0.483 | 0.421 | 0.476 | 0.531 | 0.542 |
| usual mix, no head stage (h0, control) | 0.441 | 0.418 | 0.472 | 0.545 | 0.553 |

- Without replay the trunk collapses within 4,000 steps (lumbar -0.21): staging needs replay.
- Against the control, h75 loses 0.02-0.04 on lumbar, pelvis and femur (fails the 0.01 gate); h50 loses 0.014 on
  pelvis and 0.011 on femur (just over the gate, at the noise of one sample per window) and keeps thorax and lumbar.
- Head gain grows with head share: +0.04 (h50) to +0.06 (h75) over the control; per head unit h75 lifts neck muscle
  0.45 -> 0.69, spinal cord 0.39 -> 0.50, skull 0.60 -> 0.66, brain 0.84 -> 0.87.
- So the gate sets replay at about half or a little more; the head gain then has to come from more head steps (and
  C5's head data), not from a bigger head share. Next region stages start at 50% replay and the gate is checked per
  stage, with several samples per window so a 0.01 gate is above the noise.

## Decisions needed

- ~~D2~~ decided 2026-12-07: **yes**, post-mortem CT (VSDFullBody) is used for the limbs (adults only).
- HaN-Seg (CC BY-ND): private training only, or left out.
- Healthy-Total-Body CTs: you request NIH controlled access (I can prepare the text).
- NMDID: whether to write to them about trained models under their DUA (you send it).
