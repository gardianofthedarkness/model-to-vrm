# Interior model: design v8 (shell-conditioned flow matching)

**Status, 2026-11-24.** This amends the generator of v7 ([interior-model-plan-v7.md](interior-model-plan-v7.md), sections 5.3 and 13). Everything else in v7 still applies: the product, the tissue-label target, the label autoencoder, the data, the rig and the infrastructure rules. Nothing in v8 has been trained yet. Its one-shot baseline (section 3) is being run.

**What changed and why.** v7 planned a masked bidirectional transformer that predicts every interior token in one pass, with a generative head added later (milestone 20). Milestones 15 and 16 were run, and the one-shot transformer lost to copying the most similar training person (section 2). It also painted small structures at several times their size and averaged wherever the surface does not decide the interior. v8 makes the generator generative from the start: **the body shell is the reference, placed in the same token sequence as noise tokens that one transformer denoises by flow matching.** This is the conditioning used by current image-editing models (Stable Diffusion 3, FLUX Kontext, Qwen-Image-Edit; the user reports the same design in MiniMax H3), where the reference sits in the sequence and is attended to at every step, so the output follows it closely.

---

## 1. Summary of the design

| Piece | v7 | v8 |
|---|---|---|
| Label autoencoder | 3D convolutional, frozen; 8 numbers per token | unchanged |
| Tokens | part-relative grids: pelvis 12 mm, face 8 mm | unchanged |
| Generator | one pass: surface features in, token codes out | flow matching: noise tokens denoised over several steps |
| How the shell enters | added to each interior token | its own tokens in the same sequence (the reference) |
| Facts about the person | planned | a few tokens in the same sequence |
| Output | the average where unsure | one sharp, plausible interior per draw |
| Nearest training person | input in the v2 baseline | not used in the main design; tested as a second reference (F1b) |

## 2. What milestones 15 and 16 measured

**Milestone 15, Tokens (label autoencoder, done).** Median Dice over structures after compressing and rebuilding the labels (test people; face 15, pelvis 42):

| Part | Token size | Median Dice | Thin structures (0–3 mm) | Tokens per person |
|---|---|---|---|---|
| Face | 4 mm | 0.86 | 0.76 | about 66,000 |
| Face | 8 mm | 0.75 | 0.60 | about 8,300 |
| Face | 12 mm | 0.64 | 0.50 | about 2,500 |
| Pelvis | 12 mm | 0.97 | 0.69 | about 8,600 |

Decision: 8 mm tokens for the face now, 4 mm kept for a later detail pass (the eye lens survives only at 4 mm).

**Milestone 16, Transformer, version 1 (one-shot, done).** 14 M parameters, 20,000 steps on a T4, 417 / 28 / 55 people, about $2.40. Test, median Dice over structures:

| Part | Transformer | Copy of the nearest person | Compression ceiling |
|---|---|---|---|
| Pelvis | 0.38 | 0.56 | 0.97 |
| Face | 0.23 | 0.32 | 0.75 |

Findings:
- **Still learning.** Validation loss fell from 9.1 to 1.8 and its best value was the last step.
- **Over-painting.** Predicted structures were about 1.6 times their true volume; the right eye 5.5 times, the optic nerve 4.7 times. Inside the true eyeballs 92–95% of voxels were right, so the eyes were found and then spread. The likely cause is the loss weight that boosted rare classes.
- **Averaging.** Where the shell does not fix the interior (the bowel), the output is one smooth blob.
- **Label conventions differ between sources.** HaN-Seg never draws the brain, trachea or neck vertebrae; TotalSegmentator never draws 14 others (lips, lacrimal glands and so on). The model was charged for drawing a brain in a HaN-Seg head.
- **Left and right:** 0.34 against 0.29 over 15 paired structures, mostly the over-painted right eye.

## 3. The one-shot baseline (transformer version 2)

Kept as the baseline that v8 must beat, with the same data and inputs. `research/interior_model/transformer_v2.py`:
- predicts a correction on the nearest training person's tokens, so it starts at that baseline;
- cross-entropy without the rare-class boost; each voxel weighs 1 + exp(−distance to skin / token size) + exp(−distance to bone / token size);
- a Dice term over all classes with a one-voxel floor, which charges a class painted where it does not exist or at several times its size;
- classes a person's source never drew are not charged;
- training heads are also used mirrored, with left and right names swapped (face only; the pelvis and torso are not mirrored because organs are one-sided);
- cached preparation, validation 40 times per run, checkpoints uploaded at each validation.

Smoke run passed (8 people per split, 300 steps). The 20,000-step run on an A10G-small is queued behind the preparation job.

## 4. The generator

### 4.1 Sequence

One sequence per person, three kinds of token:

1. **Shell tokens (the reference).** One per token cell that the body surface passes through or lies next to. Content: the signed distance to the skin on that cell's voxels (pooled to 4×4×4), the share of the cell inside the scan, and the part it belongs to. Measured on prepared people: 22–29% of body tokens are cut by the surface and 41–59% lie within one token of it, so the shell block is about half the length of the interior block.
2. **Fact tokens.** Age, sex, and which classes this person's source draws, each with a known/unknown flag. Scanner facts in training only (v7 section 5.1).
3. **Noise tokens.** One per interior token position. They start as Gaussian noise and end as the autoencoder's 8-number code for that position.

Each kind has its own input projection, because the shell is geometry and the interior is anatomy code: they are different spaces and nothing can be copied across. In the first layers each kind may also keep its own weights (as Stable Diffusion 3 does for text and image); whether that is needed is test F2. **All tokens share one 3D position encoding** in the part frame: a shell token and an interior token at the same place carry the same position, and that shared coordinate is the link between the two spaces.

### 4.2 Transformer

Joint bidirectional attention over the whole sequence at every step. Same size as the baseline to begin with (8 layers, width 384, 14 M parameters), so the comparison measures the method, not the size. The time step enters as an embedding added to the noise tokens.

### 4.3 Training: flow matching

For a person with true codes $z_1$ (normalised, section 6), draw noise $z_0 \sim \mathcal N(0, I)$ and a time $t \in [0, 1]$, form $z_t = (1 - t)\, z_0 + t\, z_1$, and train the network to output the velocity:
$$ \mathcal L = \mathbb E \,\big\| v_\theta(z_t, t \mid \text{shell}, \text{facts}) - (z_1 - z_0) \big\|^2 . $$
The transformer never has to jump from geometry to anatomy in one pass. It only learns how to move a noisy interior a little closer to a real one, inside the anatomy space, while reading the shell.

Kept from v7 and the baseline:
- **Partial reveal.** For a random share of people some interior tokens are given clean, with a flag marking them as given. The velocity loss is computed on the other tokens only, and at sampling the given tokens are held fixed at every step. This trains the later uses of v7: extend a region, edit a region, condition on a revealed part. Whether held codes keep the decoded anatomy intact at region borders is checked after decoding.
- **Weighting.** The loss is averaged over the unknown tokens within each person first, then over people; how often each part is sampled is set explicitly.
- **Voxel-level terms.** The one-step estimate $\hat z_1 = z_t + (1 - t)\, v_\theta$ is decoded on a random crop and scored with the baseline's weighted cross-entropy and Dice. Its gradient reaches the velocity scaled by $(1 - t)$, so it vanishes at the very end of the path; it is therefore applied over a broad range of $t$, not only near 1. This keeps the surface-and-bone emphasis and the charge for inhuman sizes. Whether it helps over the plain velocity loss is test F3.
- **Fact dropout.** Facts are hidden at random so the model works without them and guidance strength can be chosen at sampling.
- **Mirrored heads** as in the baseline.

### 4.4 Sampling

Start from noise at every interior position and integrate the velocity field with a fixed-step solver. The number of steps is chosen on validation people by the scores of section 5, not by hand. Each draw is one interior; several draws give the spread.

### 4.5 Unlabelled classes

The target codes carry each source's drawing convention (a HaN-Seg head has "other lean tissue" where the brain is). The codes cannot be masked class by class. So the convention is a fact: the list of classes the person's source draws is given as fact tokens. At inference the full list is asked for. Test F4 checks that a HaN-Seg test head generated with the full list gets a brain where TotalSegmentator heads have one.

## 5. Scoring

A sharp structure in the wrong place scores as badly on Dice as a blur, so Dice alone can hide the gain. Each run reports:

1. **Dice per structure**, per draw and for the per-voxel majority over several draws, against the same baselines as before (nearest person, one-shot version 2, compression ceiling).
2. **Plausibility against real people:** per structure, the volume, the number of connected pieces and the centre position, compared with the training people's ranges. Reported as the share of structures inside the range. This is the measure for "clearly inhuman".
3. **Shell fidelity:** the generated body outline (all non-outside labels) against the input shell.
4. **Spread:** variation between draws per structure, against the variation between real people of similar shell.

## 6. Data preparation

Checked on 2026-11-24.

| Item | State | Work needed |
|---|---|---|
| Label volumes, splits, frames | done (v7) | none |
| Label autoencoders (face 8 mm, pelvis 12 mm) | done, frozen | none |
| Per-person tokens, codes, shell features, loss weights, mirrored heads | job running; stored once as `m16_full/prep_v2_TF8` | none after it lands; shared with the baseline |
| **Code normalisation** | missing | per part and per channel mean and spread over training people. Measured spread differs by part (face about 1.0, pelvis about 0.58; channels 0.28–1.28). Flow matching does not require unit variance; equal scales make the noise level mean the same thing in every channel and part. Minutes of CPU on the cache |
| **Shell token list** | missing | pick the cells at or next to the surface from the cached distance features; no new computation on the scans |
| **Facts: age and sex** | pelvis index has both; TotalSegmentator heads have them in the census table but not in the head index; HaN-Seg: not held | join the census table into the head index; mark HaN-Seg as unknown unless its release carries them (to check) |
| **Facts: drawn-class list** | in the head index (`known`) | pass through as fact tokens; the pelvis set has one convention |
| **Plausibility reference table** | missing | per structure volume, piece count and centre over training people; CPU on the label volumes |
| **Noise tolerance of the codes** | measured | see below; no work unless test F1 shows a problem |
| More heads | 103 labelled heads in total (61 TotalSegmentator, 42 HaN-Seg), all in use | a search for further public head CT with labels; not started |

**Noise tolerance of the codes (3 people, laptop).** Median Dice after adding Gaussian noise to the true codes, as a share of each channel's spread:

| Noise | 0 | 10% | 20% | 30% | 50% | 100% |
|---|---|---|---|---|---|---|
| Pelvis (2 people) | 0.85, 0.80 | 0.84, 0.79 | 0.81, 0.74 | 0.75, 0.67 | 0.70, 0.65 | 0.38, 0.28 |
| Face (1 person) | 0.79 | 0.79 | 0.78 | 0.76 | 0.74 | 0.63 |

The decoder tolerates independent errors of about a tenth of the spread with almost no loss. This measures the decoder's sensitivity only. It does not say a good draw must land within a tenth of the held-out person's code: a draw may be a different, equally plausible interior. If decoded draws look noisy, the fix is to fine-tune the decoder on slightly noisy codes (an hour on a small card), not to change the generator.

## 7. Tests, in order

Each step is a smoke run on a small card first, then a cost table before any full run (v7 section 7).

| # | Test | Passes if | Cost |
|---|---|---|---|
| F0 | One-shot baseline, version 2, 20,000 steps | reference numbers exist | about $2, A10G-small (queued) |
| F1 | Flow matching on the same tokens, shell and fact tokens in the sequence, plain velocity loss, same size and steps | beats F0 on plausibility and is no worse on Dice of the majority over draws | smoke under $1; full about $2–4 plus sampling |
| F1b | Flow matching with a retrieved training person as a second reference beside the shell (pelvis first). The retrieved person's codes enter as their own token block; the flow runs on the difference between the target's codes and the retrieved person's. The target and their mirror are excluded from retrieval in training. Together with a one-shot run without the nearest person (F0b), this completes the two-by-two: one-shot or flow, each with and without a reference person | shows whether a gain comes from flow or from the reference; kept as the generator if it beats F1 on Dice, shell-swap and plausibility | about the same as F1; F0b about $2 |
| F2 | Separate early weights per token kind against shared weights | kept only if it improves F1's scores | same as F1 |
| F3 | Voxel-level terms near the end of the path | kept only if eyes, bone edges and sizes improve | same as F1 |
| F4 | Unlabelled classes as facts | HaN-Seg test heads get a brain when the full class list is asked for | no extra training |
| F5 | Sampling steps and guidance strength | chosen on validation people by section 5 | sampling only |

**Order (user decision, 2026-11-24).** F1b and any other use of a retrieved person are a last backup, not a next step. The current reading is that the limit is the amount of training data and that flow matching has not yet been judged at full training. So: judge F1 at full training on pelvis and face together (every run includes the face), then more data; retrieval only if those fall short.

After F1–F5 the v7 milestones continue with this generator: Context (17), Trunk (18), Seams (19), Rig (21).

## 8. Risks

- **Small data.** The image models this design comes from are pretrained on billions of images. This one trains from scratch on 76 heads (152 with mirrors) and 345 pelvises. It may largely reproduce training people. That is acceptable for plausibility and is measured by the spread score; it limits how far the model adapts to an unusual shell.
- **A weak condition.** A shell says less about the interior than a reference image says about an edit. The model can only be as right as the shell allows; the rest is a plausible draw. Dice will stay well below the compression ceiling for organs the shell does not constrain.
- **Sequence length.** Shell tokens add about half to the sequence, so attention costs about 2.2 times the one-shot model per step, and sampling runs the network once per step. At 8 mm face tokens this still fits the measured limits of v7 section 5.5.
- **Latent quality.** The autoencoder was trained for reconstruction only, with no smoothness constraint on its codes. Section 6's noise test suggests it is usable; F1 decides.

## 9. Changes to the milestone table (v7 section 13)

| # | Name | Change |
|---|---|---|
| 15 | Tokens | done (section 2) |
| 16 | Transformer | version 1 done and failed against the nearest-person baseline; version 2 is the one-shot baseline (F0) |
| 16b | Flow | new: shell-conditioned flow matching (F1–F5); replaces the one-shot model as the generator |
| 20 | Diffusion | merged into 16b |

## 10. External review, 2026-11-24

A reviewer read sections 1–9. Both papers it put forward exist and are the closest published work:
- **Surf2CT** (Yoon et al., 2025, arXiv 2505.22511): flow matching from a body-surface signed distance and demographics to torso CT, coarse at 8 mm then refined by patches; 3,198 training CTs. The nearest precedent for this generator, and for a coarse pass followed by local detail.
- **From Surface to Viscera** (Atici et al., MIDL 2026): one encoder reads the body surface, another a mean-shape point cloud of 20 organs, and the model predicts how that anatomy deforms. It starts from recognisable organs instead of noise.

**Correction of this document.** Section 2 first gave the pelvis as about 300 tokens per person. The right figure is about 8,600 (12 mm tokens on 3 mm labels); a pelvis and a face at 8 mm are about the same length. The reviewer's point that one face outweighs a pelvis 28 times followed from that error. The remedy it proposed is adopted anyway (section 4.3, weighting).

**Adopted** (already written into the sections above or the tests below):
- loss on unknown tokens only and held tokens at sampling for partial reveal; voxel-level terms over a broad range of $t$; per-person averaging; the narrower reading of the noise test; unit variance is a convenience, not a requirement;
- **shell-swap test (F6):** fixed random seed, shells exchanged between held-out people matched for part, coverage and facts. Bone centres, bone widths and skin-to-bone depths must follow the person whose shell was used. A memorised training body passes the plausibility score of section 5 and fails this;
- the single exported draw is scored on its own, beside the majority over draws;
- **hidden-structure test (replaces F4's pass condition):** take a structure that a source really draws, hide it under an artificial convention, keep its mask for scoring, then ask for the full class list. Recovery of the structure and damage to its neighbours are measured, which the original F4 could not do.

**Open, for decision:**
1. **Reference anatomy inside the flow model — decided 2026-11-24: run it.** F0 against F1 changes two things at once: one-shot against flow, and with against without the nearest person. The full two-by-two is run on the pelvis (tests F0, F0b, F1, F1b in section 7). The shell stays the primary reference of the design; F1b tests whether a retrieved person as a second reference adds to it.
2. **Face labels at the source.** A HaN-Seg head has "other lean tissue" where its brain is, and the frozen autoencoder has already turned that into the target code. Telling the generator the convention (section 4.5) does not teach it what a fully labelled head is. Two repairs, both before any face flow run: fill the missing classes in the data (the brain, trachea and neck vertebrae of the HaN-Seg CTs with the licensed TotalSegmentator tasks; the reverse direction needs a model trained on HaN-Seg's classes), and retrain the face autoencoder with a marginal loss so an ambiguous voxel accepts any class compatible with its source (Shi et al., marginal and exclusion loss for partially labelled data). The pelvis has one convention and is unaffected, which is one more reason to run the flow comparison on the pelvis first.

The reviewer's earlier warning on v7, that class-weighted cross-entropy moves boundaries and inflates rare classes, matches what version 1 then did (structures at about 1.6 times their volume).

## 11. Results and decisions, 2026-11-24 (evening)

### 11.1 A fault in test-time decoding, found and fixed

Tokens with no body in them were decoded as zeros. The frozen decoder reads neighbouring tokens, and zeros are not a code it knows, so it painted right parotid, right eye and brainstem over plain tissue next to the body's edge. On one test head the true codes decoded this way gave the right parotid at 10.5 times its volume. Those tokens now carry the autoencoder's codes of the shell-only volume (outside, unknown, one generic tissue inside), which is available at inference. Training was not affected. This was the cause of the apparent left/right gap and of the speckle.

Scores before the fix (sections 2 and 3 of this plan, and the first F0/F1 numbers) are superseded by:

| Part | Flow F1, one draw | Flow F1, majority of 3 | One-shot version 2 | Nearest person |
|---|---|---|---|---|
| Pelvis | 0.583 | 0.636 | 0.528 | 0.544 |
| Face | 0.339 | 0.393 | 0.365 | 0.310 |

Median Dice over classes, 55 test people, both models at 20,000 steps and 14.6 M parameters, pelvis and face trained together. For one flow draw on the pelvis, 99% of structures have a volume, 96% a piece count and 96% a centre inside the range of training people; on the face 80%, 77% and 81%. The majority over draws scores higher on Dice but breaks structures into pieces (67% and 53%), so the single draw is the output for rigging. A model six times larger (86.5 M) gained one Dice point in the smoke run.

### 11.2 First generated character (the elf)

- **Pelvis:** plausible from the full mesh (overlap 0.74 with a real person): hip bones, sacrum, femoral heads, lumbar spine, gluteal muscles, iliopsoas, fat layer, on both sides.
- **Head, first try: failed** (eyes 0.2 and 1.0 ml, jaw 18 ml). Two causes, both in how the input was prepared, not in the model:
  1. **Size.** The head was sized with her hair included, so her hair was sized like a skull and her face came out 19% too small.
  2. **Frame.** Ear and eye keypoints put the midline 9 mm off; her eye keypoints are themselves uneven.
- **Head, corrected** (size from bare skin only, midline from the mesh's symmetry plane): eyes 4–8 ml at ±35 mm, jaw 43–54 ml, teeth and an 635–867 ml brain, all at the places real heads have them. Still wrong: skull 1,025–1,118 ml and brain too small, because her hair counts as head; no eye lenses.
- **Hair:** on three real heads a 10 or 25 mm hair-like cover inflates the skull (about 800 to 1,200 ml) and leaves eyes and jaw intact. Hair is a skull problem, not a face problem.
- Head and pelvis asked for nearly the same size (1,791 and 1,844 mm per mesh unit), so one size for the whole figure is workable for this character.

### 11.3 Decisions (user)

- **Every training run includes the face.** Pelvis-only runs are plumbing checks.
- **A retrieved nearest person (F1b) is a last backup.** First: flow at full training, then more data.
- **No regenerated bald or re-dressed versions of a character** to get the surface under hair or cloth: they shift the face. Wanted: a learned guess of the body under hair and cloth from the covered shell. External tools read and parked as heavier than the need: VoxHammer on TRELLIS (region-preserving 3D editing, 40 GB card) and ETCH (body under clothing as a SMPL fit; weights non-commercial).
- **Production is end to end:** the full body shell goes in, the filled body comes out.

### 11.4 Added tests

| # | Test | Passes if | Cost |
|---|---|---|---|
| P1 | Sensitivity of the head model to size (±10, 20%), shift (5, 10 mm) and turn (5, 10°) on real test heads | gives the precision the input normalisation must reach and the jitter training needs | laptop, running |
| P2 | Input normalisation from the shell alone: upright, midline from the symmetry plane, one size from bare skin; no ear or eye keypoints | same frame on CT people as the anatomy-based one, within P1's tolerance | CPU |
| P3 | Train on shell-derived frames with size, shift and turn jitter | scores hold under the errors P1 measured | one run as F1 |
| P4 | Covers: real people with synthetic hair- and cloth-like covers on the shell, flagged per token; target under the cover is "outside" | covered real heads keep their true skull; the elf's skull falls to a real size | preparation on CPU plus one run as F1 |
| F7 | Continuous decoder: the autoencoder's decoder answers "which structure is at this point" for any point; meshes are extracted from the boundaries between regions (one answer per point, so no overlaps or gaps). The generator and tokens are unchanged | smoother surfaces and thin structures (eye lens, muscle sheets) survive; kept if the rig needs it | autoencoder retraining only |

Direct triangle generation (face-by-face mesh models) is not planned: it gives no guarantee that many nested structures are closed and do not intersect. A fixed template mesh bent to each person is kept in mind for bones only, where a consistent vertex layout helps the rig.

## 12. Fascia and tendons, 2026-11-25

User priority: fascia and tendons matter for the flesh physics; vessels and nerves do not. The model has no fascia or
tendon class. No open CT label set marks them, and on CT they look like muscle. The R3 teacher expects fat and fascia
from this model.

### 12.1 Mini test F8a: fascia as boundaries between predicted regions (local, CPU)

`research/interior_model/fascia_boundaries.py`. On the 42 test pelvises of the F1 run (3 mm voxels, predictions after
the decoding fix), three surfaces are read off the labels: fat | muscle (deep fascia), muscle | another muscle (septa),
muscle | bone (attachments). They are compared with the same surfaces in the true labels. The baseline is another test
person's true labels in the same frame, i.e. a population guess. Medians over people:

| Surface | Model: within 6 mm | Other person: within 6 mm | Model: median distance | Other person: median distance |
|---|---|---|---|---|
| fat \| muscle | 0.60 | 0.33 | 5.2 mm | 9.5 mm |
| muscle \| muscle | 0.53 | 0.51 | 6.0 mm | 6.0 mm |
| muscle \| bone | 0.72 | 0.56 | 4.2 mm | 5.2 mm |

Findings:
- The deep fascia surface carries real information about the person: about half the population guess's error and a
  90th percentile of 12 mm against 26 mm. The model's predicted area is close to the truth (2,546 cm² against 2,618 cm²).
- Septa are no better than the population guess, and the model draws only about two thirds of their true area
  (1,316 cm² against 1,951 cm²). In the truth they are also incomplete, because "muscle_other" lumps many muscles together.
  The shell says little about where one muscle ends and the next begins, so septa need a prior, not the boundary alone.
- Attachments to bone are better than the guess, but a 4 mm median is more than one voxel.
- Distances are in steps of 3 mm voxels. The continuous decoder (F7) is expected to tighten all three; measure it with the same script.

### 12.2 Mini test F8b: where the atlas puts its fascia (Z-Anatomy, CC BY-SA, local)

Distance from each atlas fascia sheet to the atlas's own muscles, skin and bone (median / 90th percentile):

| Sheet | to muscle | to skin | to bone |
|---|---|---|---|
| Fascia lata | 3.2 / 8.2 mm | 14 / 31 mm | 41 mm |
| Iliotibial tract | 4.1 / 11.4 mm | 17 / 31 mm | 21 mm |
| Thoracolumbar fascia, posterior layer | 1.5 / 2.5 mm | 22 / 32 mm | 15 mm |
| Temporal fascia, superficial layer | 0.9 / 1.7 mm | 4.5 / 8.0 mm | 4.6 mm |
| Masseteric fascia | 1.1 / 2.3 mm | 6.7 / 9.2 mm | 4.8 mm |
| Iliopsoas fascia | 9.0 / 28.5 mm | 76 / 91 mm | 17 mm |
| Epicranial aponeurosis | 20 / 55 mm | 5.2 / 8.3 mm | 4.2 mm |

Findings:
- Most sheets wrap muscle within a few millimetres, so their place is the fat | muscle surface the model already gives
  (12.1). The atlas is needed only to say which patch is which sheet (fascia lata, IT tract), and each sheet's thickness
  and stiffness should come from published measurements.
- Two do not follow the muscle: the epicranial aponeurosis (scalp) runs between skin and bone, and the iliopsoas fascia
  needs checking. They need their own placement.
- Tendons: the exported atlas has origin and insertion areas for the hip muscles (gluteus max/med/min, iliopsoas,
  piriformis, obturators, gemelli, quadratus femoris, tensor fasciae latae, sartorius, rectus femoris) and for the
  chewing and some expression muscles (masseter, temporalis, zygomaticus, orbicularis oris and oculi, frontalis). A
  tendon can be placed as the path from the predicted muscle's end to its attachment area on the predicted bone.

### 12.3 Proposed steps (not built)
- F8 fascia: deep fascia = the predicted fat | muscle surface (after F7). Atlas fascia sheets are fitted onto it only to
  name the patches. Thickness and stiffness per sheet come from the literature.
- F9 septa and tendons: from the atlas muscles fitted to the predicted bones and named muscles, the same fit that places
  the expression muscles. Score the septa with 12.1's script against the population guess.

## 13. The v3 face "failure" was a decoding bug, 2026-11-25

The full v3 run (40,000 steps, L40S) scored the face below nearest person: 0.216 against 0.269. Its sinus, teeth and oral
cavity were nearly absent. A chain of checks found the cause:
- The model was as bad on heads it trained on as on test heads. Its stored codes, decoded, reached 0.67. So it was not
  overfitting, and the targets were there.
- **Root cause: decode tile size.** The autoencoders use GroupNorm, which normalises over the whole tile. They were trained
  on 64-voxel crops, but sampling and scoring decoded in 24-token tiles (192 voxels at 8 mm tokens). The same codes for one
  test head give sinus 0.90 in 8-token tiles and 0.26–0.37 in 24-token tiles (`tile_check.py`). F1's autoencoder is less
  sensitive, so F1 looked fine. Its scores were still underestimates.
- Code noise is not the issue: all three autoencoders keep their Dice under added code noise (`code_fragility.py`).
- Fix: decode in tiles the size of the training crop, `transformer_smoke.dec_tile` (face 8 tokens, pelvis 16). Commit 6fa77cc.

A/B on identical v3 face data (face only, 10,000 steps, test heads, one draw / majority of 3; nearest person 0.269):

| Arm | Old decoding | Fixed decoding | Sinus | Oral cavity | Hair cleared |
|---|---|---|---|---|---|
| A: v3 face autoencoder | 0.177 / 0.154 | 0.265 / 0.266 | 0.61 | 0.31 | 49% |
| B: F1 face autoencoder | 0.237 / 0.264 | **0.280 / 0.323** | 0.65 | 0.62 | 96% |
| C: tissue types (new autoencoder) | 0.509 / 0.521 | 0.572 / 0.598 (nearest 0.597) | air 0.47 | — | 81% |

Decisions and notes:
- Keep F1's face autoencoder for named classes for now. It generates better, especially on covered heads.
- Tissue types (user direction, section 14 to come): level with nearest person on clean heads, ahead on covered heads
  (0.515 against 0.422). Eyes (0.63 against 0.73) and lean (0.58 against 0.65) lag. Fat under the skin got worse with the
  fixed tiles (0.47 to 0.36).
- Next autoencoder: make it independent of tile size (no GroupNorm, or a norm with fixed statistics) and encode in
  crop-sized tiles too. The data preparation still encodes in 96-voxel tiles.
- Lesson: an autoencoder's own reconstruction score must use the same encode and decode path as sampling.

Full v3 run (pelvis and face, 40,000 steps) re-scored with the fixed decoding, one draw / majority of 3, test people:

| Part | Old decoding | Fixed decoding | Nearest person |
|---|---|---|---|
| Face | 0.216 / 0.236 | **0.274 / 0.304** | 0.269 |
| Face, covered by hair | 0.224 / 0.248 | 0.285 / 0.323 | 0.111 |
| Pelvis | 0.502 / 0.545 | 0.512 / 0.552 | 0.454 |
| Pelvis, covered | 0.467 / 0.508 | 0.444 / 0.471 | 0.438 |

The face is now above nearest person, sinus 0.63 against 0.69. The covered pelvis got slightly worse with the 16-token
pelvis tiles. F1's scores (old decoding) are not comparable: different test people and frame, and they are also
underestimates.

## 14. Next phase: more heads, then two architectures side by side (user direction, 2026-11-25)

Targets are tissue types (fat, lean, bone, air, eye, organ), with names fitted afterwards from Z-Anatomy. Surfaces come
from the decoded probabilities (50% iso-surface), shown as an interactive 3D page of the elf for each model.

### 14.1 Data first: 400-500 heads with the face in view
Today: 103 heads (42 HaN-Seg, 61 TotalSegmentator). Only open sources, no emailed agreements. Candidates to count before
any download beyond a sample:

| Source | Size | Face in view? | Licence / access | Tissue labels |
|---|---|---|---|---|
| CQ500 (head CT, Qure.ai) | 491 scans | brain-protocol CT: orbits and nose likely, jaw often cut (to be measured) | CC BY-NC-SA 4.0; download page to be checked for a click-through | CT brightness + TotalSegmentator (brain, eyes) |
| TotalSegmentator CT v2.0.1, heads dropped by the strict completeness rule | to count | partial | CC BY 4.0, already held | same |
| IDC whole-body PET/CT with a whole skull | about 7% of scans (3 of 40 in the FDG sample) | yes | CC BY | same |
| IXI MRI | 581 | yes (not defaced; chin near the edge) | CC BY-SA 3.0, already held | fat and lean from MRI brightness; bone and air look alike on MRI, so a separate step |

Voxels outside a scan stay unknown, so a head cut below the nose still teaches what it shows.

### 14.2 Two directions at 30,000 steps each, run at the same time on the same heads
- **D1, current pipeline plus shape terms (plan item F3, revised).** The conv autoencoder (with a channel norm, so no
  tile dependence) and the flow transformer stay. F3's per-voxel terms are replaced by per-tissue shell terms on the
  decoded one-step estimate: position (soft centroid), size (soft volume), shape (surface distance via distance
  transforms) and topology (number of pieces and holes; e.g. clDice or Betti matching). Existing implementations first
  (MONAI losses, published topology losses).
- **D2, transformer VAE.** A VecSet-style shape VAE (3DShape2VecSet; the design behind Hunyuan3D-2's ShapeVAE and
  similar to TRELLIS, which is MIT): a fixed set of latent vectors with a KL term, decoded by cross-attention at any query
  point into tissue probabilities, so meshes come out directly. The flow transformer generates the latent set from the shell.
  Licences: Hunyuan3D-2 is under Tencent's community licence (not valid in the EU, UK and South Korea); 3DShape2VecSet's
  licence still to be checked; TRELLIS is MIT.
- **Comparison.** Test scores per tissue (Dice, surface distance), agreement between draws, the shell-swap test (F6),
  consistency across reruns, and the elf's 3D page. A cost table comes before either 30,000-step run.

### 14.3 Findings from tests 2 and 2.5 (2026-11-25), and the seam test

**Test 2.5, a head model continued on head and pelvis:** arm B's face model, plus 10,000 steps on both parts. Face kept:
0.285 / 0.327 (one draw / majority) against 0.280 / 0.323 before; covered heads 0.257 against 0.242. Pelvis learned from
zero to 0.402 (40,000-step v3: 0.512). No forgetting when the head stays in the training mix.

**Test 2, partial heads (CQ500-like: only the top 148 mm in view, the rest unknown).** Same 30 test heads, face priority
parts (eyes, nose, teeth, mouth, lips, tongue, jaw, masseters, sinus):

| Arm | Priority median | Jaw | Oral cavity | Lips |
|---|---|---|---|---|
| Half the people, full heads | 0.628 | 0.59 | 0.72 | 0.47 |
| Same plus the other half cut | 0.502 | 0.50 | 0.52 | 0.34 |
| All people full (arm B) | 0.587 | 0.59 | 0.62 | 0.45 |

Cut heads fed without telling the model lowered the lower face by 0.09-0.20 and did not help the upper head. Likely reason:
the model sees shells that end at the nose and learns lower faces as uncertain. Fixes to test: a coverage fact per head
(like age and sex), lower loss weight for partial heads. CQ500's upper heads join only after one of these removes the harm.
Note: "half, full" scored above "all, full", so single runs differ by about 0.04; a repeat of arm B measures the spread,
and the architecture comparison uses 2-3 seeds per arm.

**Seam test (added on the user's request).** Part windows end at fixed places in their frames, the same at training and
inference, so they do not cause the harm above. Seams have three other problems: less context near a window edge; two
separately generated parts that disagree (vertebrae, neck muscles, fat thickness); different frames. Test: on whole-body
PET/CT (IDC FDG and PSMA collections, skull base to thigh), a trunk window overlapping the pelvis window by about 5 cm,
generated (a) independently and (b) with the pelvis overlap revealed (partial reveal, section 4.3, resampled between
frames). Score: disagreement in the overlap (bone positions, fat thickness, muscle edges). Needs a trunk part first
(v7 milestones Context 17, Trunk 18, Seams 19). Runs after the current tests.

### 14.4 Head data census results (2026-11-25)

| Source (private copy) | Heads | Jaw whole | Face intact | MRI pair | Use |
|---|---|---|---|---|---|
| CQ500 (cq500-ct, 41 GB, CC BY-NC-SA) | 491 | 0 of 20 sampled; covers about the top 148 mm | yes | no | upper head only, and only after the coverage fact removes the harm of test 2 |
| SynthRAD2025 head-and-neck (synthrad2025, Zenodo record 14918214, centres A, B, C, E, CC BY-NC 4.0; centre D's restricted licence does not apply) | 156 | 20 of 20 sampled; upper teeth 18, skull whole 20; about 250 mm covered | yes (nose median 27 mm ahead, 19 of 20 above 10 mm) | 20 of 20 | full heads (CT) and MRI-CT pairs for test 1 |
| IXI (ixi-t1-t2) | 581 MRI | chin at the edge | yes | MRI only | full faces once MRI-to-tissue works (test 1) |

Test 1, first run (42 HaN-Seg pairs, 5 folds, face and neck region): jaw bone 0.81 (1.5 mm), lean 0.84, air 0.70, all bone
0.69, fat under the skin 0.65, thin fat 0, eyes 0. Rerun v2 with crops centred on eyes and thin fat and class weights.
Noise between identical 10,000-step runs: about 0.01-0.02 on the face medians (arm B repeated).

**Test 1 answer (MRI run v2: a share of crops centred on eyes and thin fat, class weights by rarity; 42 pairs, 5 folds):**
eyes 0.79 (against expert outlines 0.77), jaw bone 0.81, air 0.74, all bone 0.72, lean 0.83, fat under the skin 0.68,
thin fat 0.16; surfaces 1.5-2.1 mm. MRI aligns with CT for every priority part. The model trained on all 42 pairs is
saved as hanseg-ct-mr/mri_tissue_v2/segresnet_all.pt for IXI. IXI comes from other scanners: check a sample first.

**SynthRAD labelled (2026-11-26):** 128 of 156 heads in the head frame (tissue types; synthrad2025/face_v1_headframe,
index_synthrad.json; split 102 train, 13 val, 13 test). Centre A: 85 of 91, complete (18% of the window outside the scan).
Centre C: 43 of 65, top of the skull cut (53% outside the scan; face and jaw present). 28 failed, all for a missing eye or
ear canal at the top edge of the scan (22 from centre C); placing them by the shell fit instead could recover them.
Complete full-face heads: 42 HaN-Seg + 61 TotalSegmentator + 85 SynthRAD = 188; plus 43 top-cut.

**IXI local check (6 heads, MRI tissue model v2):** eyes found as two 6-10 ml pieces in 5 of 6; scalp, face fat, skull ring
and airway read cleanly. Inside the brain the model paints bone and fat patches (IXI's brain-research contrast differs from
the HaN-Seg radiotherapy MRIs). Fixes: brain mask from SynthStrip (FreeSurfer) set to the organ class; test and retrain
the MRI model on SynthRAD's MRI-CT pairs (other scanners).

### 14.5 Precision test: how much boundary accuracy the labelling loses (user idea, 2026-11-26)

`research/interior_model/precision_test.py`, HaN-Seg heads 01, 03, 05 (0.56-0.68 mm in-plane, 2 mm slices), locally.
A. Current CT tissue labels (median filter, hard per-voxel classes, 1 mm nearest) against the exact surface taken from the
raw CT at its own resolution: fat|lean (-30 HU) 0.99-1.10 mm median, 1.73-1.92 mm 90th percentile; bone (150 HU)
0.89-0.98 / 1.57-1.74 mm. Most of it comes from the 2 mm slices and the hard classes, little from the 1 mm resampling.
B. Named regions against the expert outlines: TotalSegmentator eyes 0.84-1.0 mm median (90th 1.0-1.5), mandible 0.63-0.84
(1.0-1.2): about the size of expert disagreement. Snapping to image edges (random walker in a band around the label) made
eyes worse (90th 2.7-3.9 mm, volume 11-13 ml against 8.5: leaks into the eyelids, which have no edge on CT) and shrank the
mandible (spongy bone lost).
Decision: identity from the labelling models; tissue boundaries from the raw CT as continuous fields (signed distance per
tissue at the CT's own resolution, carried into the head frame by interpolation, not by nearest labels). Target: tissue
surfaces under 0.5 mm. Edge snapping only where a real edge exists; not now.
Continuous-field test (`tissue_fields_test.py`, surfaces compared by dense even sampling, 3 heads): current labels
fat|lean 0.47-0.50 mm median, 1.44-2.32 mm 90th percentile; bone 0.41-0.43 / 0.82-0.89. Raw CT brightness interpolated
onto 1 mm, surface at the HU level: fat|lean 0.32-0.35 / 0.57-0.61; bone 0.29-0.31 / 0.50-0.53. At 0.5 mm only slightly
better (0.29-0.32 / 0.51-0.57). The worst 10% improves 2-4 times; 1 mm is enough. 3D jaw from the field is smooth (teeth,
nasal opening visible); from hard labels it is a staircase of 2 mm slices.

### 14.6 Head data correction and the field experiment (2026-11-26)

**SynthRAD is defaced.** Every SynthRAD2025 head-and-neck CT checked (6 of 6 mid-sagittal views, raw archive) has a wedge
over nose, lips, front of the eyes and chin filled with exactly -1024 HU, the scan minimum; its real air is noisy around
-1000. SynthRAD eye volumes were half of HaN-Seg's (median 8.8 against 18.6 ml). The census in 14.4 missed it. Decision:
exact-minimum voxels (opened by 3^3) are unknown, for SynthRAD only (HaN-Seg's scanner clamps real air to the minimum
too, so the rule would wrongly mark its air). SynthRAD stays as partial heads; it never scores the face. Corrected count
of complete faces: HaN-Seg 42 + TotalSegmentator 61 (raw not yet re-fetched), not 188.

**New open sources searched** (no emailed agreements). Kept: **PDDCA** (48 radiotherapy head-and-neck CTs, CC BY 3.0
mirror; all 48 show nose, lips and chin; head frame placed for 48 of 48, eye median 18.9 ml). Rejected: **VSDFullBody**
(Zenodo 8270365, post-mortem CT, copied privately as vsd-fullbody-ct for later trunk work): head series have a 212-272 mm
field of view that clips the face, post-mortem gas and fractures, whole-body series start at the shoulders. Not open:
TCIA head-and-neck collections (NIH controlled access since April 2025), NMDID, HECKTOR, SegRap, OASIS-3. Defaced: open
FDG PET/CT copy, SynthRAD2023, the 120-person head CT-MRI set on Zenodo. Not whole heads: MUG500+ (skull only),
ToothFairy (dental CBCT), HNTS-MRG. Full-face heads now: 90 labelled (HaN-Seg 42 + PDDCA 48).

**Field experiment (suite1, one L40S):** same full-face training heads (HaN-Seg + PDDCA train), same test heads (HaN-Seg
+ PDDCA test), 10,000 flow steps, conv autoencoder with channel norm (12,000 steps) and the flow transformer:
A0 old hard labels; N new continuous field, tissue + eye; NS N + shell loss (soft Dice, size, centroid, soft clDice on
the decoded one-step estimate, weight set each step so the shell part equals the flow loss: no set number); NSP NS + 85
SynthRAD heads with the masked face unknown. Seeds 0 and 1 for N, NS, NSP. NSP ran out of GPU memory beside the other
five (full-size runs peak at 6-9 GB, not the smoke test's 3-4) and runs as a follow-up reusing the same autoencoders
and preparation. Lesson: cap processes per card by measured peak memory (MAXPAR). Results go in 14.10.

### 14.7 What MAGI-1 teaches for D2 (SandAI, "MAGI-1: Autoregressive Video Generation at Scale", 2025; code Apache-2.0)

Read for ideas only (no weights used; weight licence not stated in the README). Their scale (614M VAE, 4.5B/24B
generator, petabytes of video) is far from ours (~15M generator, under 200 heads): we take designs, not sizes.

| MAGI-1 | Our use | Decision |
|---|---|---|
| **Transformer VAE**, not conv: a 3D conv patch embedding (8x8x4, stride = kernel), 24 transformer blocks with QK-norm, LayerNorm + linear to 16 latent channels (mean, log-variance: KL), symmetric decoder ending in pixel shuffle + one 3x3x3 conv. Faster than conv VAEs of similar size on modern GPUs; decode 12 ms per clip | D2 | **D2 becomes a patch transformer VAE first**: 8^3-voxel (8 mm) patches, so its tokens are exactly the flow transformer's tokens and the generator stays unchanged; QK-norm; KL latent; pixel-shuffle head for grids (training, scoring). The VecSet cross-attention point decoder (14.2) is kept as a second head for direct meshes, tested after the grid head works. A whole head is about 2-5k tokens: full attention, no tiling (tiling caused our decode bug) |
| VAE losses L1 + KL + LPIPS + GAN | D2 losses | soft cross-entropy + KL + the shell loss (our analogue of a perceptual loss). No GAN or LPIPS: they are image measures |
| **Chunk-wise generation**: each chunk has its own noise level, earlier chunks less noisy; full attention inside a chunk, causal across chunks; clean earlier chunks cached (KV cache), memory constant per chunk | seams between body parts (14.3) | **The seam test's arm (b) uses MAGI's scheme**: body regions as chunks (head, neck, trunk, pelvis, limbs), each region's tokens with their own timestep, block-causal attention across regions, the finished region cached. This replaces separate part models joined afterwards |
| Clean conditioning chunks get up to 5% noise, no loss on them | partial reveal (4.3) and masked heads | revealed tokens get a little noise during training (against over-trust of given tokens); loss only on tokens being generated. Masked partial heads (SynthRAD) fit the same frame: the measured part is "revealed", the masked face is generated |
| Image-to-video as continuation with only the first frame clean | partial scans | same idea for dental or cut scans: whatever is measured is given, the rest generated; one model for full and partial inputs |
| **Shortcut distillation**: one model trained so one large step equals two half steps; 8-64 steps at inference, guidance distilled in | live runtime (flesh at minimum compute) | after the architecture choice, distil the flow to 1-4 steps for games and VRChat (now 16 Euler steps) |
| Logit-normal timestep sampling (most compute at low noise); QK-norm; sandwich norm; softcapped adaLN scale | flow transformer (D1 and D2) | adopt QK-norm and logit-normal t in the next phase for both directions (cheap, stabilising). Not in suite1, which keeps conditions fixed |
| Guidance on the previous chunk (w_prev) and on text, strength by timestep | shell conditioning | test classifier-free guidance on the shell tokens (drop the shell in some training steps) after D1/D2 |
| MagiAttention for up to 4M tokens | none | not needed: our sequences are thousands of tokens |

### 14.8 MAGI-2-preview (SandAI, blog 2026-08-05; code and weights Apache-2.0; "intermediate research release")

What changed from MAGI-1, and what we take:

| MAGI-2-preview | Our use | Decision |
|---|---|---|
| **Dropped MAGI-1's chunk-wise autoregression**: one single-stream transformer generates the whole clip, audio and video together | seams (14.3, 14.7) | prefer **one stream over the whole body** while the tokens fit (a head is thousands of tokens); keep MAGI-1-style chunks only as the fallback when a whole body does not fit |
| Audio and video tokens in the **same stream** (not one conditioning the other) | shell and interior | test putting shell tokens and interior tokens in one stream (joint attention) instead of the interior cross-attending to the shell; later other channels (MRI brightness, joint positions) as more token types |
| **Two stages**: low-resolution generation, then a refiner to full resolution (100 + 5 steps) | fine boundaries | a **refiner stage**: the 8 mm generator places tissues, a small refiner sharpens boundaries at 1 mm (or 0.5 mm) toward the continuous-field precision (14.5). Fits the thin fat layers |
| Reused an existing VAE (Wan2.2) and **distilled a fast "turbo" decoder** | live runtime | keep the gated transformer VAE as the tokenizer; distil a small fast decoder for games and VRChat, beside step distillation of the generator |
| MoE backbone (114B, 6B active), Head Parallel, fused kernels | none | not at our scale |
| **Muon-type optimizer** (MagiMuon, orthogonalised per head/expert matrix; Adam for small parameters) | training speed | cheap test: Muon vs AdamW on the transformer VAE and the flow, same steps, gate and test scores |
| Deterministic-kernel switch (bit-exact runs) | seed tests | make runs reproducible where cheap (fixed seeds already; deterministic attention optional) |
| Multi-shot identity consistency, reported qualitatively only | none yet | no evidence to use |

### 14.9 What the newest 3D generators teach (survey 2026-11-26)

Sources: Hunyuan3D 2.0/2.1 (arXiv 2501.12202, 2506.15442), LATTICE / Hunyuan3D 3.0 (2512.03052), Hunyuan3D-Omni
(2509.21245), UltraShape 1.0 (2512.21185), TRELLIS.2 (2512.14692), TripoSG (2502.06608), Step1X-3D (2505.07747),
Direct3D-S2 (2505.17412), Seed3D 1.0/2.0 (2510.19944, 2605.13862), SAM 3D Objects (2511.16624), DeepMesh (2503.15265),
online RL for 3D flow models (2610.01233). Loss weights and schedules partly unstated in the sources.

**The paradigm:** a VAE turns shapes into tokens and a flow-matching (rectified-flow) transformer generates them; ours
has the same shape. In 2025 set latents (VecSet: tokens decoded by querying any point) and sparse-voxel latents
competed; by 2026 they merged into set tokens anchored to a coarse voxel grid (LATTICE, UltraShape, Seed3D 2.0), which
our 8 mm patch tokens already are. Nearly all generate coarse first, then refine near surfaces. Standard recipe: token
or resolution curriculum, condition dropout about 10% (guidance), logit-normal timesteps, a last fine-tune on the
cleanest data, guidance and step distillation, and lately reward or preference post-training.

**Decisions, in order of expected value:**
1. **Point-query decoder** for the transformer VAE: any (x, y, z) -> tissue probabilities by cross-attention to nearby
   tokens, trained on points sampled densely near tissue boundaries and jittered inside cells. Smooth surfaces at any
   resolution (the probability-surface view, 14.1), no 8 mm block edges. Replaces the pixel-shuffle head after a gate
   comparison.
2. **Signed distance per tissue** as a target beside the shares (TripoSG: SDF + normal + small eikonal + small KL),
   for sharp fascia and fat boundaries.
3. **Refiner** near boundaries (Seed3D 2.0, UltraShape; 14.8): trained on noised true coarse codes so it tolerates the
   generator's errors.
4. **Cheap changes:** logit-normal timesteps, condition dropout and guidance on the shell, shell as points with normals
   and a type embedding (Hunyuan3D-Omni), token curriculum.
5. **Later, reward post-training** for anatomical plausibility (punishing clearly inhuman predictions, a standing rule)
   once the base model is stable.
Not for us: billion-parameter models, mixture of experts, millions of assets, image conditioning, textures, mesh-token
generation, starting from their weights (large domain gap; Hunyuan's licence excludes the EU, UK and South Korea).

**Speed (user, 2026-11-26):** distillation stays in the plan. An interior is generated once per asset, so generator
speed is not critical; the real-time cost is the physics and motion engine that runs on the generated interior, which
must be fast. Speed work therefore targets the runtime (a compact interior representation, a fast distilled decoder,
the flesh simulation itself); step distillation of the generator stays as an option.

### 14.10 Results of the field experiment (2026-11-26)

**suite1 (conv autoencoders):** the soft autoencoder stalled (validation flat for 10,000 of 12,000 steps) and could not
rebuild eyes or air even from the true input, so N and NS scored 0 on both; A0's hard autoencoder trained. Lesson:
gate every autoencoder on per-tissue reconstruction before training a generator on it (`ae_check.py`).

**Autoencoder gate (4 validation heads, overlap / median surface mm):** the conv autoencoder stalls at random (3 of 5
runs, hard and soft alike). The **patch transformer VAE (D2, 14.7)** trained in 3 of 3 runs and beat the best conv one on
every tissue: eye 0.87-0.89, air 0.79-0.82, thin fat 0.39-0.41 (0.7 mm), fat under the skin 0.78-0.79 (worst 10% 7-9
mm against 14-17), lean 0.95, bone 0.94 (0.3 mm against 0.7). It is now the tokenizer (field_exp/ae_check2/tvae_s1).

**suite2 (transformer VAE; 14 full-face test heads; overlap, two seeds):**

| Tissue | A0 old input (conv) | **N new input** | NS + shell loss | NSP + masked SynthRAD faces |
|---|---|---|---|---|
| Eye | 0.82 | **0.82 / 0.83** | 0.12 / 0.08 | 0.08 / 0.07 |
| Air | 0.05 | **0.69 / 0.69** (0.5 mm) | 0.27 / 0.26 | 0.19 / 0.21 |
| Thin fat | 0.06 (3.4 mm) | **0.28 / 0.28** (1.4 mm) | 0.05 / 0.05 | 0.05 / 0.05 |
| Lean | 0.80 | **0.81 / 0.81** | 0.68 / 0.67 | 0.68 / 0.68 |
| Bone | 0.69 | **0.70 / 0.70** | 0.42 / 0.41 | 0.42 / 0.40 |
| Fat under the skin | **0.58** | 0.56 / 0.56 | 0.28 / 0.27 | 0.29 / 0.26 |

Seeds agree within about 0.01. **Decisions:** (1) the new input (continuous field, tissue + eye) with the transformer
VAE is the base: air and thin fat are many times better, pieces about 40% fewer, eyes equal. (2) The shell loss as
built hurts badly; suspected causes: applied at every noise level (the one-step estimate is blurry early on), and
possibly non-zero even for perfect codes (pulling codes off the decoder's space). Next: apply it only near the end of
the noise schedule and check its value on true codes, as a small test. (3) Masked partial faces changed little next to
NS (air a little worse, plausibly the masked nasal airway); a fair test adds them to N, without the shell loss.

### 14.11 Two goals, two branches (user, 2026-11-27)

**What the views showed.** On a real test head (HaN-Seg case_01, never seen in training) N's generated interior looks
right: skull, orbits and eyes, jaw and airway in place. Faults: the transformer VAE over-calls thin fat about 5.6x (741
against 132 ml; the generator inherits it; likely the rare-class weights in autoencoder training) and eyes and bone
slightly. On the elf the result looked noisy and filled: her shell counts her hair as head (9.0 L against 6.0-7.4 L for
real heads) and her proportions are stylised, a gap in shell types that more CT heads will not close. The earlier F1
elf (named structures) looked more coherent to the user.

**Data bug found and fixed:** a one-voxel band at each scan's field-of-view edge was old-label unknown (255) but not in
the unknown mask, so the continuous field read it as -1000 HU air: about 44 ml of fake air on case_01 (true air 48 ml).
The models learned to draw it, and **N's reported air overlap (0.69) is inflated by it**; air scores must be redone
after retraining with the fix (`field_exp.load_head`: old-label 255 is unknown).

**Decision: two branches.** Medicine needs the detailed interior of one real person; games need the right physics
compartments in plausible places and sizes. Same base (transformer VAE, flow transformer, gate, band fix, continuous
field for fat thickness):
- **Game branch (first).** Coarse only. Targets: about 10 physics compartments taken from the existing named labels
  (as F1 used), boundaries smoothed to about 4 mm: skull, jaw, teeth, eyes, brain, chewing muscles (masseter and
  temporalis, one piece per side), tongue, airway, the fat layer under the skin (as a thickness map), other soft tissue.
  Scored on what physics needs: compartment volumes, centres, one piece per muscle and side, fat-layer thickness, and
  the user's look at the elf; not voxel overlap. Feeds the flesh simulation (rigid bone, muscle volumes with
  attachments, fat thickness, cavities). Shell augmentation (smoothing, scale, proportions) and a hair-free shell for
  stylised characters belong here.
- **Medical branch (later).** The current fine tissue-type model plus the refiner stage (14.8, 14.9), after the decoder
  bias is fixed (volume check in the gate).
No training until the user says so.

**Game branch, whole body (user agreed, 2026-11-27).** The same idea per region, physics compartments only:
head (as above); neck (spine, airway and oesophagus, main neck muscles per side, fat layer); chest (rib cage and spine
rigid, lungs as air that changes volume with breathing, heart and mediastinum as one mass, chest muscles, breasts as a fat
mass); belly (spine, viscera as one soft mass that sloshes and settles, belly-wall muscles, fat layer); pelvis and hips
(pelvis rigid, buttocks as muscle plus fat mass, hip muscles); limbs (each bone rigid, muscle groups per segment: thigh
front and back, calf, upper arm front and back, forearm; fat layer).
- **Skeleton from the character's rig** (VRM): the model gets shell plus skeleton and fills in between bone and skin.
- **One stream, coarse tokens:** a whole adult body is about 70 L, about 140,000 tokens at 8 mm (too many for full
  attention) but about 17,000 at 16 mm (the elf head today). Whole body at 16 mm in one stream (MAGI-2 lesson, 14.8), no
  seams; refiner near joints only if needed.
- **Pose:** generate in the character's rest pose; training bodies are placed per bone segment in that frame.
- **Data:** trunk well covered (TotalSegmentator: bones, main muscles, organs, and its tissue-types task); head and neck
  as now; limbs scarce in CT (scans stop at the trunk, arms often outside) but anatomically simple, so an atlas warped
  to the character fills limbs while the learned model covers head and trunk. Breathing motion from public 4D lung CT.
- **Output for the simulation:** per compartment a small low-poly volume bound to its bones, plus a fat-thickness map
  over the skin: what a fast soft-body solver needs at runtime (minimum compute).

### 14.12 Coarse then fine: a two-stage cascade (user agreed, 2026-11-27)

This week showed one model doing both fails in a specific way: F1 had structure without detail (coherent jaw, muscles,
brain; blocky, no thin fat), N had detail without structure (exact boundaries, but nothing stopped it filling hair with
tissue or breaking the jaw; N at 30,000 steps is better but still less robust than F1 on the jaw and with hair). The
fix, following the coarse-then-refine pattern of current 3D generators (14.9):

| | Stage 1, coarse (game) | Stage 2, fine (medical, optional) |
|---|---|---|
| Predicts | named physics compartments (skull, mandible, teeth, eyes, brain, masseter and temporalis per side, tongue, airway, fat layer, other soft) | the continuous tissue field inside and around them: fat / lean / bone / air boundaries, thin fat, fascia lines, fat inside muscle |
| Detail | 8 mm tokens, boundaries smoothed to about 4 mm | 1 mm (later 0.5 mm), mainly in a band around boundaries |
| Conditioned on | shell with hair and cloth augmentation; for game characters also the rig skeleton | shell + Stage 1's compartments |
| Learns from | the named labels every head already has | the continuous CT fields (head_fields_v1, band fix) |
| Model | transformer VAE + flow transformer | refiner trained on true coarse compartments with noise added (Seed3D 2.0, UltraShape), local attention |
| Judged on | volumes, positions, one piece per bone and muscle side, fat-layer thickness, the user's look at the elf | surface distances, thin fat, volume check |

Detail cannot break structure (Stage 2 refines inside what Stage 1 placed); robustness to hair, cloth and stylised
proportions lives in Stage 1 only (augmentation); each stage has its own gate. Whole body later adds one level: 16 mm
tokens over the whole body in one stream for the big compartments, 8 mm per region, 1 mm where medicine needs it;
games stop after level 1 or 2.

**First test (Stage 1):** G1 compartments without hair augmentation, G1+H with it (extra outer shell volume added at
random on scalp, back of head and neck, up to the measured gap of about 2.5 L, interior targets unchanged); transformer
VAE, 25-30k steps, band fix, gate with a volume check, topology term only (one piece per compartment) instead of the
full shell loss. Scored on test heads and on the elf against F1 and N at 30k. Smoke on a T4 first; cost table before the
L40S run.

### 14.13 Check 0 and the Stage 2 rule: diffusion forcing (2026-11-27)

**Check 0** (`gen_gap.py`, MARROW-S1.0-t16h-k25, 12 validation and 8 training heads). Generated codes lie on the
decoder's code set: nearest training code 0.46 against 0.47 for true codes; round trip 0.40 against 0.37. So S1.1a
(decoder fine-tune) is skipped, and S1.1b is held: it would fit the same training heads harder. The gap is unseen heads.
On training heads the skull scores 0.85 and the mandible 0.84; on validation heads 0.77 and 0.74 (ceiling 0.90). Two draws
agree with each other (0.87) more than with the truth (0.77). Next: more heads (IXI MRI with an MRI-to-compartment
labeller gated per compartment; PDDCA), mirrored heads and regularisation.

**Stage 2 rule (user, 2026-11-27).** A detail model that builds on generated coarse output drifts if it was trained only on
clean coarse truth: at use time it reads Stage 1's own errors, which it never saw. The fix is **diffusion forcing** (Chen
et al. 2024). Every condition token carries its own noise level, drawn independently per token in training and given to
the model as an input, so the detail stage learns Stage 1 at every point of the flow and how far to trust it. Design:
- **Conditioning.** Stage 2 reads Stage 1's codes noised per token, z_c = (1 - tau_i) eps + tau_i z1, with tau_i an input.
  Honest Stage 1 samples can be added: generated for each head by a Stage 1 trained without that head's fold.
- **Joint denoising.** Coarse and fine tokens sit in one sequence with separate noise levels. At use time coarse tokens
  may be held partly noised while the fine tokens denoise, so the detail stage can correct coarse errors.
- **No hand-set level.** The condition noise level at use time is chosen on validation heads.
- **Same rule elsewhere.** Region-by-region whole-body generation (head, neck, trunk; the seam test, 14.3) and the teeth
  stage (teeth placed inside the generated jaw, ToothFairy3 adults, in the mandible's frame) are built the same way.

### 14.14 Clothing augmentation by cloth simulation (user idea, 2026-11-27; saved for the full-body stage)

Hair augmentation (random extra shell whose inside stays outside) made the model leave hair empty. Clothing goes further:
a garment draped by physics carries information about the body under it (a shirt over the bust, trousers over the hips),
and the exposed parts (face, neck, hands) still show the body directly. Planned for the full-body training, not now.
- **One model**, clothing as augmentation, plus a per-voxel cloth mask input given half the time in training (mask
  dropout). Our character pipeline usually knows which shell parts are garments (segmentation, colour), so at use time
  the mask is mostly available; with dropout the same model also works without it.
- **Garments from an existing tool:** GarmentCode (sewing patterns sized from body measurements, draped with NVIDIA Warp)
  first; Blender's cloth solver (headless bpy) as fallback. Garment type, looseness, length, thickness and stiffness drawn
  from the tool's own ranges, not hand-set.
- **Drape on every training body** (HF CPU jobs): skin surface from each CT/MRI body's labels; gravity as standing.
  Output: the cloth volume (outside, interior targets unchanged) and the cloth mask.
- **Garments:** head and neck: collars, turtlenecks, scarves, hoods, hats; body: shirts, jackets, dresses, skirts,
  trousers, swimwear.
- **Facts:** the generator's age and sex inputs (unused so far) filled where known (IXI, TotalSegmentator), with dropout,
  so exposed parts plus age can inform leanness.
- **Gate:** no loss on clean test bodies; held-out bodies with simulated clothes close to their unclothed truth; the elf
  (shell / output / overlay picture).
- **Known gap:** CT and MRI people lie on their backs, so soft tissue under gravity (bust, belly) is shaped lying down.
  Cloth can be draped standing, but the flesh under it is not. Small for the head, large for the trunk; the full-body
  stage needs a pose or gravity input, or standing-scan data.

### 14.15 Rule for the full-body architecture: any partial dataset can be added (user, 2026-11-28)

The full-body stage starts after MARROW-1.2-head. Body data is patchy: the trunk is well covered, limbs are scarce, and
some sets cover one region (a hand CT set) or label only a few structures. **Every architecture choice must let such a
set be added as training data without hurting the rest.** Concretely:
- **Field of view:** outside a scan's coverage is unknown (255), never background, and carries no loss (as the head
  stage already does).
- **Partial label sets:** a set that labels only some compartments gets loss only on those. Its other tissue counts as
  "none of my labelled classes" (a set-valued target), not as a named class it never labelled.
- **Partial shells:** the shell condition works on a body piece; a hand-only scan trains the hand tokens at their place in
  the body frame (placed per bone segment, 14.11), with the rest of the body unknown.
- **Balance:** source and region tokens plus sampling weights, so a small set neither dominates nor vanishes.
- **Gate:** adding a set must not lower scores on the untouched test sets (before/after check on each region).
- **Cleaning per source** as needed (as clean_air did for PDDCA air).

### 14.16 Full-body game stage: plan for review (2026-11-28)

**Goal.** MARROW-body: from a character's closed body shell plus its rig skeleton, generate the physics compartments of
the whole body (game branch, 14.11). Output per compartment: a small low-poly volume bound to its bones, plus a
fat-thickness map over the skin, i.e. what the flesh runtime and the R3 teacher (hip, thigh, lower leg) need. Head and
face stay in every training run (MARROW-1.2's 151 heads are part of the data). Non-commercial open source: NC licences
are fine; no-derivatives sets stay out of public weights.

**1. Compartments (about 35, all from labels we have or can pseudo-label).**
| Group | Compartments | Source labels |
|---|---|---|
| rigid | skull, mandible, teeth (head stage); spine; rib cage (ribs, sternum, costal cartilage); shoulder girdle per side (clavicle, scapula); pelvis (hip bones, sacrum); humerus, forearm bones, hand bones, femur, shank bones, foot bones per side | TotalSegmentator `total`; `appendicular_bones` (licensed, key in the vault) |
| air | lungs per side; airway (trachea, head airway as now) | `total`; clean_air rule |
| organ masses | heart and mediastinum (heart, great vessels, oesophagus); viscera (liver, spleen, stomach, bowel, kidneys, pancreas, bladder, gut gas) | `total` |
| muscles per side | back (autochthon); iliopsoas; gluteal (max, med, min); thigh front, back, inner; calf; deltoid and shoulder; upper arm front, back; forearm; chest and belly wall (skeletal muscle not named above) | `total`; `thigh_shoulder_muscles` and `tissue_types` (licensed) |
| fat | fat layer under the skin; inner (torso) fat; breast | `tissue_types`; `breasts` (open) |
| rest | head compartments as MARROW-1.2; other soft tissue | |
Where a muscle group has no label in a scan, that scan carries only "skeletal muscle" there (partial labels, 14.15).

**2. Body frame from the skeleton (the key design choice).** CT people lie down, often with arms above the head; game
characters stand in rest pose; regional sets (a hand, a foot, a head) come alone. So token positions are not global.
Each token gets the id of its nearest bone segment and its coordinates in that segment's frame (origin and axes from the
segment's joints). The same encoding works for a whole body, a trunk scan with arms up, or a hand-only scan, which is
what makes partial sets addable. Joints for training scans come from their bone labels (joint centre between adjacent
bones); for characters from the VRM rig. Segments outside a scan are absent, not empty.

**3. Model.** The head stage's pieces, scaled: patch-transformer VAE at 16 mm with the larger class list, then the flow
transformer over its codes, conditioned on shell tokens plus the skeleton (segment id, segment-frame coordinates, joint
positions as extra tokens). A whole adult body is about 17,000 tokens at 16 mm; training uses random windows of up to
about 4,000 tokens, and generation covers the body in overlapping windows built by the diffusion-forcing rule (14.13),
so seams are learned, not stitched. Losses only on known voxels and on the compartments each source labels; a source
token and per-source sampling weights; hair and cloth augmentation as now (cloth simulation, 14.14, later).

**4. Data, first version.** TotalSegmentator CT (1,226 adult scans, labels_v1 plus pseudo-labels: `tissue_types` for
the 817 without it, `appendicular_bones`, `thigh_shoulder_muscles`, `breasts`; at TotalSegmentator's 3 mm fast setting,
enough for 16 mm tokens); the 151 heads; VSDFullBody (about 104 whole bodies with hands, pseudo-labelled the same way);
specialised hand and foot sets as partial data (hand-foot-data.md, 2026-11-28): no open labelled hand CT exists; hands from VSDFullBody pseudo-labels plus PIANO hand MRI (50 volumes, bone masks, joints, NIMBLE muscle masks; data terms and ages to confirm) and USC hand MRI (4 adults, 12 poses, CC BY 4.0, unlabelled, for the skin and fat envelope); feet from BoneHub vsd-feet-seg (30 feet, 56 bones, CC BY-NC-SA), Visible Human lower-limb geometry (2 people, 76 muscles, 2 fat layers, CC BY 4.0) and Utah arthrodesis CT (CC BY 3.0). MRI sets need an MRI-to-compartment step. No open standing foot CT exists. Cut sides and cut ends are unknown. Clean-up: table
lines in the body mask; plain air outside lungs and airway (as clean_air). Later: whole-body MRI limbs (needs an MRI
labeller), cloth simulation, prone scans for gravity.

**5. Gravity (known gap).** All CT bodies lie on their backs, so bust and belly are shaped lying down. First version
accepts this and records it (a "lying" flag per source, constant for now). The flesh runtime and the R3 teacher already
simulate soft tissue under gravity, so a standing character's fat can settle there. Prone-plus-supine scans (CT
colonography, same people both ways) can later teach the flag's effect.

**6. Order of work, cheapest first; each step gated.**
- **B0, local CPU:** joints and segment frames from labels on 20 scans of different kinds (trunk, arms up, arms down,
  pelvis only, head); pictures. Gate: frames look right by eye on all 20.
- **B1, local CPU:** compartment maps on 10 scans; pictures. Gate: every compartment in the right place.
- **Done 2026-11-29 (B2 run first, then B0 and B1 on the result).** labels_v2 for all 1,226 scans (private repo, `labels_v2/`):
  body task replaces the old mask (table, pads and blankets out, median 271 ml); dark voxels inside the body = air (missed
  lungs, up to 4.7 L); outside the field of view = unknown 255 (median 2.5 L); tissue_types, appendicular_bones and
  thigh_shoulder_muscles merged per side; where tissue_types is silent the fat keeps labels_v1's split (an earlier rule
  moved a median 1.0 L per scan of fat under the skin into inner fat; caught in the B1 pictures, patched); stray
  fragments to their neighbour; a skull with no C1 is kept only if it holds the brain (11 head-only scans).
  B0 frames on all scans: 13 thin slab scans get none; hip sphere radius median 23.8 mm. B1: `body_compartments.py`, 49
  compartments; gas joins the lung, airway or gut it touches (voxel by voxel to the nearest), room air at the skin edge
  -> outside; muscle with no named group = set-valued `muscle_any`. 10 scans checked by eye: every compartment in place.
  Gaps: breast needs the open `breasts` task (not run); calf, forearm and front-of-upper-arm muscles have no label in
  any TotalSegmentator task; limbs are scarce (hand bones > 5 ml in 47 scans, forearm 63, shank 17, foot 6).
- **B2, Colab GPU:** pseudo-labelling job (4 TotalSegmentator tasks at 3 mm over about 1,330 CTs). Cost table first.
- **B3, small GPU:** smoke run on a few hundred scans: autoencoder gate per compartment, then a short generator.
  Partial-data check: train with and without the pelvis-only scans; the other regions must not drop.
- **B4:** full run, cost table first; scored per region (volumes, centres, one piece per bone and muscle) and on a full
  character: the elf's body (shell / output / overlay picture).

### 14.17 Body model: automatic label hierarchy and a larger model (plan for review, 2026-11-29)

**User direction (2026-11-29):** the full body has too many structures to hand-check, so the label hierarchy matters but
must be derived automatically; the model must be much larger than the head model.

**Why change the targets.** The head model learns 14 hand-picked compartments (game.py maps 64 names into them; "other
soft" is everything unnamed). B1 does the same with 49 for the body. A fixed hand-made list fixes the model to one
engine's needs and makes partial sets awkward. Instead the model learns the finest labels there are (about 190 named
structures plus the tissue classes), and every coarser label (a muscle group, "muscle, group not given", "bone", a
game compartment) is a node of a tree above them. Compartments for a game become a cut through the tree after
generation: changing them needs no retraining.

**A. The tree, derived, not written (no per-label hand decisions).**
1. *Ontology backbone.* TotalSegmentator ships a mapping of its classes to SNOMED-CT codes; UBERON (open, CC BY) carries
   cross-references from SNOMED/FMA and its own is-a and part-of links. Walking those gives each label its ancestors
   (e.g. quadriceps -> thigh muscle -> skeletal muscle -> soft tissue). Labels with no code (our tissue classes, unknown)
   attach at their material node. Licence check on the SNOMED file first; UBERON alone is the fallback.
2. *Data check and split.* Per label, from the 1,226 scans: CT brightness distribution (material), which labels it touches
   (contact graph), how often it co-occurs, side. Where the ontology groups two labels that the data separates (different
   material, never in contact), the tree is split there; this is computed, not judged.
3. *Physics cut, automatic.* Rigid pieces = connected bone material in the contact graph, split at joints (the B0 joint
   finder); soft masses = the ontology's organ and muscle-group nodes; the number of game compartments is a parameter
   the engine asks for (the tree is cut at the level giving that count), not a list.
4. *Gate, automatic plus one picture:* every leaf under exactly one material; each left/right pair are siblings; each
   source's labels map to tree nodes with no leftovers; one picture of the whole tree for the user (not per label).

**B. Training with the tree.** Each source gives, per voxel, a node of the tree (a leaf if named; "skeletal muscle" for
class 6; "bone" for a dense fragment). Loss on the generator's decoded output: minus log of the summed probability of
the leaves under that node (the marginal, set-valued loss of 14.15), plus a tree-weighted term so near misses (wrong
thigh muscle) cost less than far ones (muscle called bone). Not in the autoencoder: there it collapsed plain tissue
(memory 2026-11). The autoencoder reconstructs the given node labels exactly; a cheap test decides how it represents
node labels (as their own classes, or as leaf sets) before any long run.

**C. A larger model, size chosen by a scaling test, not guessed.** Head today: autoencoder about 13M parameters,
generator about 14M (8 layers, width 384), 8 numbers per 16 mm cell, about 1,500 cells per head. Body: about 17,000
cells, about 190 leaves plus tissue fields. So: latent channels 8 -> 32 (tested 16/32/64 by reconstruction per leaf and
per node), and three generator sizes, about 30M, 100M and 300M (widths 512/768/1024, 12/16/24 layers), trained briefly on
the same few hundred scans; validation loss and the per-node scores pick the size (stop growing where the larger one
stops helping on held-out scans; about 1,500 bodies may not feed 300M). Windows of up to 4,000 cells with full
attention, as planned.

**D. Order, each step gated; GPU steps on Colab, cost table before anything beyond a small card.**
- H0, local CPU: the tree from the ontology plus the data statistics; brightness per label needs the raw CT (a CPU job
  over the private CT copies). Gate as in A4.
- H1, small GPU: autoencoder test on about 100 scans: 16/32/64 channels, per-leaf and per-node reconstruction, node-label
  representation test. Gate: every node above a score set from the head model's own per-compartment scores.
- B3, small GPU: scaling smoke, three generator sizes on a few hundred scans; partial-data check (with and without the
  pelvis-only scans, other regions must not drop).
- B4: full run at the chosen size, cost table first.
Breast (open `breasts` task) can join the B2 data before H1.

**H0 done (2026-11-29): `label_tree.py`, `label_stats.py`, `jobs/label_hu_job.py`.** 173 labels. Links: TotalSegmentator's
SNOMED map -> UBERON cross-references, then general name rules (plurals, "X and Y", trailing "structure", dropping leading
words, narrow/related synonyms). Tree: tissue type first (UBERON is_a, walking through its 4,841 region-defined classes,
`intersection_of part_of`), body region (part_of) only to order labels of one type; Wu-Palmer distance, average linkage
(fewest labels left at the root: average 10, weighted 11, complete 12, single 24). Data (CT brightness histograms per
label over all 1,226 scans, CPU Colab job, 13 min; contact areas between labels) only repairs: a term that is a body
region (TotalSegmentator maps `hip` to the SNOMED code of the hip region), a label with no term, a label sharing no type
with any other, a label left alone at the root; such a label takes the deepest tissue type shared by most of the contact
area of its same-material neighbours (brightness apart by less than their two between-people spreads) and by at least two
structures, left and right pooled. Findings: brightness alone cannot set material (contrast in vessels reaches the
brightness of spongy bone, 315-575 against 465+ HU at the 90th percentile); the ontology alone mislinks and has region
classes. Checks: all 173 placed, 45 of 45 left/right pairs siblings, 3 rare labels alone at the root (kidney cysts, left
atrial appendage). Private repo `label_tree_v1/`, `label_hu_v1/`. Next: H1 autoencoder test.

### 14.18 Game muscle set: every main muscle that shapes the outline in motion (plan for review, 2026-11-29)

**User (2026-11-29):** the game model needs all main muscles that influence motion, e.g. the thigh as its separate
strands, so the thigh's contour, shadows and rendering change with each motion. "These muscles are extremely important."
Sources found (docs/individual-muscle-sources.md; key facts checked on the primary pages):
| Source | Gives | Licence |
|---|---|---|
| TotalSegmentator `abdominal_muscles` (running now), `headneck_muscles`, `head_muscles` | pectoralis major, rectus abdominis, obliques, latissimus, psoas major, erector spinae; sternocleidomastoid, scalenes, platysma, levator scapulae; masseter, temporalis, pterygoids | open tasks (checked in its source) |
| **MuscleMap v1.4** whole-body model (Zenodo 21929873, 2026-08-16; class list checked: 113 labels) | thigh: rectus femoris, vastus lateralis/medialis/intermedius, biceps femoris long/short, semitendinosus, semimembranosus, adductor magnus/longus/brevis, gracilis, sartorius; hip: TFL, piriformis, pectineus, obturators, gemelli+quadratus femoris, iliacus, glutei; leg: gastrocnemius medial/lateral, soleus, tibialis anterior/posterior, peroneus longus, FHL, EDL/EHL, FDL, popliteus, plantaris; neck/back: splenius, semispinalis, multifidus, rhomboid, latissimus, quadratus lumborum | MIT (checked). Trained on MRI and CT; 2D slices; no published CT accuracy |
| Visible Human lower-limb labels (Andreassen et al. 2023) | 38 muscles per side, pelvis to ankle, 2 people, with CT | CC BY 4.0 (from the report; to check on download) |
| BodyParts3D / Z-Anatomy atlas | every muscle as a mesh, one body | CC BY 4.0 / CC BY-SA 4.0 |
Still without an open voxel source: biceps brachii, brachialis, forearm muscles, diaphragm, transversus abdominis.

**Plan.**
- **M1 smoke (small GPU, about 20 scans with thighs and legs, plus the Visible Human CT):** run MuscleMap on the CT,
  cut to the labels_v1 crop. Gates, all automatic: (a) each MuscleMap muscle lies inside its TotalSegmentator group
  (vastus and rectus femoris inside `quadriceps_femoris`, hamstrings inside `thigh_posterior_compartment`, adductors and
  gracilis inside `thigh_medial_compartment`, everything inside `tissue_types` muscle) - share of voxels inside; (b)
  Dice per muscle against the Visible Human labels; (c) slice-to-slice jumps (it is a 2D model). Pictures of a few thighs
  and calves for the user.
- **M2 (only if M1 passes; cost table first):** MuscleMap on every scan with pelvis, thigh or leg. Merge: inside a
  TotalSegmentator group, the group is the boundary and MuscleMap splits it; where TotalSegmentator has no group (calf,
  shin) MuscleMap labels the `tissue_types` muscle; disagreements stay "muscle, group not given" (set-valued, 14.15).
- **M3:** label tree rebuilt by H0's code (new names link to UBERON the same way).
- **Later, for the arm and forearm:** atlas fit of BodyParts3D/Z-Anatomy per segment inside the muscle mask, or a
  better source if one appears; until then those regions stay "muscle, group not given".

### 14.19 Labelling and training speed-ups: tested before the full plan (2026-11-29)

**User (2026-11-29):** options 1+2+3 approved (subset labelling, MuscleMap tuned, A100 test); SuperMimic's world-model
idea belongs to the later muscle-physics network, its practical ideas may help here; "quantitatively test all these
ideas until you are confident to propose a full data preparation + training plan".
M1 result (20 thigh/leg scans): MuscleMap sides 100 % correct, no slice gaps, thigh strands 80-99 % inside their
TotalSegmentator group and 94-99 % inside muscle; weak: biceps femoris short head (55 % in group), gluteus
minimus/medius border, and small deep muscles (quadratus lumborum 18 %, obturator internus 37 % inside muscle).
| Test | Question | Measure | Decides |
|---|---|---|---|
| E1 | trunk-muscle teacher: A100 vs L4; CT's own 1.5 mm vs our 3 mm pre-shrink | seconds per scan, units per scan; agreement of the two inputs, share inside muscle | card and input for the trunk teacher |
| E2 | MuscleMap with slice crop + 50 % overlap vs full scan + 75 % | Dice per muscle against the 75 % run, seconds per scan | MuscleMap settings |
| E3 | automatic label filter (SuperMimic's feasibility filter, adapted) | per muscle and scan: wrong side, outside muscle, volume far from its own spread, broken into pieces; how many flagged; pictures of the flagged | filter rules |
| E4 | fast student labeller (a learned stand-in for the slow teachers) | a 3D network trained on teacher labels from 25/50/100/200 scans, scored against the teacher on held-out scans per muscle; seconds per scan | whether the teachers run on a subset and the student labels the rest, and how many teacher scans |
| E5 | hard-example sampling (SuperMimic's return-based resets, adapted) | student trained with uniform vs loss-weighted scan sampling, same steps; held-out score | sampling rule for the generator |
| E6 | does the label filter help | student trained on filtered vs unfiltered teacher labels; held-out score on filter-clean scans | keep the filter or not |
Teacher labels for E4 (about 200 trunk scans, about 200 leg scans) are the subsets of options 1-2.

**E1 and E7 results (2026-11-29).** Judge: share of a label's voxels in muscle brightness (-29..150 HU, the Alberta
body-composition range) or fat (-190..-30 HU), on the CT itself, same scans, 3 mm pre-shrink vs the CT's own 1.5 mm.
- E1 trunk muscles (abdominal_muscles, 15 scans): 1.5 mm better in 21 of 22 muscles (median +1.5 points; latissimus +3-5,
  rectus abdominis +4). Speed: A100 4 at once about 24 s/scan, L4 2 at once about 55 s/scan; same cost per scan.
- E7 base tasks (16 scans): tissue_types skeletal muscle 90.3 -> 94.7 % muscle-brightness (fat inside 9.1 -> 5.1 %);
  subcutaneous fat 91.2 -> 95.2 %; torso fat 88.5 -> 94.5 %; thigh_shoulder_muscles better in 17 of 18 (deltoid
  93.6 -> 97.9, trapezius 89.5 -> 93.1). T4, 4 at once: about 26 s/scan for both tasks.
- Consequence: the 3 mm pre-shrink chosen for B2 (plan 14.16) degraded labels_v2. All TotalSegmentator tasks are rerun
  on the CT's own grid (B2 v2), then the merge, frames, brightness and tree are redone. Quadratus lumborum: both teacher
  models put it where labels_v2 mostly says not muscle, while its brightness is 90 % muscle: a labels_v2 gap expected to
  close with B2 v2.
- E3 first run (MuscleMap, 20 scans, 1,282 muscle labels): 181 flagged (14 %): side 24, outside muscle 93, volume 79,
  pieces 0. All 24 side flags were filter errors (two scans without a usable spine: the midline guess was the image
  centre; MuscleMap and TotalSegmentator agree on sides) - sides are now judged against the base labels' own left/right
  structures. The outside-muscle flags (obturator internus 38, quadratus lumborum 30) are judged against labels_v2, whose
  muscle class is degraded by the 3 mm input (E7): rerun after B2 v2. Volume flags to be inspected on pictures then.
- E3 rerun on native labels_v2 (2026-11-30): 157 flagged (12.2 %): side 2, outside 83, volume 79, pieces 0. Both side
  flags are in s0783 (a single left leg): labels_v2 itself is inconsistent there (gluteus_maximus_right and tibia_right
  inside the left calf), MuscleMap is right. Outside flags are still obturator internus (36, typically 40-50 % inside
  base muscle) and quadratus lumborum (29): deep muscles that tissue_types does not call muscle even at native
  resolution, while their CT brightness is muscle. So "outside" must be judged by CT brightness (share of voxels in
  muscle HU), not by the base labels; the base labels are the weaker side for deep muscles.
- Teachers done (2026-11-30): `abdominal_muscles` on 312 trunk scans, `breasts` on all 928 chest scans, CT's own grid
  (Colab A100 to its time limit, the rest on HF Jobs: long scans need >30 GB RAM for abdominal_muscles, so a100-large).
  `teacher_merge.py` -> labels_v2t (private repo `labels_v2t/`, 1,226 scans, 0 failed; ids 188-207 added). Rule: a teacher
  muscle takes unnamed muscle, lean, or its own parent (erector spinae and transversospinalis inside autochthon, psoas
  major inside iliopsoas), never fat; breast takes fat and lean. Checked on CT (2 scans): where the teacher lies on
  subcutaneous fat the median is -50 HU (fat or the edge of a thin sheet), on muscle +25 HU, so fat stays fat. Share of the
  teacher's mask kept, median (10th percentile): quadratus lumborum 0.94 (0.82, 244 scans), psoas major 0.98 (0.93),
  erector spinae 0.98 (0.94), latissimus 0.72 (0.51: thin sheet over fat), breast 0.98 (0.90). Scans without a teacher
  keep the coarse label; notes.json lists each scan's teachers so training treats the missing names as unknown.
- H0 redone on labels_v2t (2026-11-30). CT brightness per label (HF CPU job, 10 min, 0 failed): every new muscle is
  83-97 % in the muscle window (quadratus lumborum 96 %), breast median -105 HU. Rebuilding the tree found two faults in
  `label_tree.py`: (1) ontology depths were cached lazily with a provisional 0 breaking part_of cycles, so the tree
  followed Python's string hash seed (seeds 0-3: four different trees, one with 19 labels at the root; the H0 tree of
  2026-11-29 was one such draw); depth is now the longest path over the graph with each strongly connected set as one
  node, identical for every seed. (2) uberon-basic.obo has no intersection_of lines, so region classes ("abdomen element")
  passed as tissue types; the full uberon.obo is the input. Linkage re-ranked by fewest labels at the root: complete 4 on
  both label sets (average 5/4, weighted 5/6, single 12/10). Result: 193 labels placed, 55 of 55 pairs siblings, 4 alone
  at the root (brain, kidney cysts, left atrial appendage); all muscles under muscle organ (quadratus lumborum, psoas,
  erector spinae under muscle of vertebral column), glands, bones and conduits grouped. Open: breast sits in an unnamed
  group (UBERON breast is a body region; its neighbours are the fat classes, which the repair skips). Private repo
  `label_tree_v2t/`, `label_hu_v2t/`. Compartments: the trunk teachers join back / iliopsoas / trunk wall, breast is its
  own fat compartment per side (51 compartments).
- E3 with the CT judge (2026-11-30; `label_filter.py`, MUSCLE_HU -29..150, cited): 93 of 1,282 flagged (7.3 %; was 157):
  side 2, outside 18 (was 83), volume 79, pieces 0. Pictures (private gallery `e3_flags/`) show four kinds of flag:
  (a) metal: s1125 has two hip prostheses, its 8 outside flags sit in the streaks - the label is plausible, the CT is
  not (metal streaks are unknown, plan 14.x label precision: exclude streak voxels before judging);
  (b) cut muscles the cut test misses (s1104 psoas: the scan starts at the hip, so 11 mL against a median of 154);
  (c) unusual bodies with a right label (s1251 vastus lateralis 1,110 mL: one thigh with a knee prosthesis, the other
  limb short; the label follows the muscle);
  (d) real teacher errors (s0633 adductor longus right 0 mL in a rotated leg; tiny gastrocnemius/plantaris in s1251).
  The volume rule is weak at 20 scans: with few uncut instances its spread is narrow, so 3-5 % deviations are flagged
  (sartorius 76 against 73 mL). Next for E3: metal-streak voxels out, cut = touches the scan's field of view in the
  muscle's long axis, volume spread from the 200-scan E2 run.
- E2 smoke (2026-11-30; HF t4-small, Colab GPUs refused): MuscleMap with slice crop (lumbar spine to feet) + 50 %
  overlap on 5 M1 scans vs the M1 full-scan 75 % run, scored inside the cropped slices: median Dice 0.984-0.994 per scan,
  worst muscle 0.92-0.97 in 3 of 5; the low ones are muscles of 1-13 mL (plantaris, gemelli, small calf heads) and
  sartorius in s0774 (45 vs 80 mL, also an E3 flag). Seconds per scan 52-194 on a T4 vs 30-225 in M1 (different card,
  not comparable). Decision: crop + 50 % for the 200-scan run. The 200 = the largest E4 arm; chosen as the 200 scans
  (outside M1) with the most quadriceps (smallest 234 mL; 547 scans show a femur, most only its top). Run as 4 x 50 on
  t4-small (job uploads at its end), output `musclemap_e2_200/part0-3`. Done: 200 of 200 ok, 56-58 min per job,
  median 49-60 s per scan on a T4 (about $1.60 in all).
 GPU: small cards for
- E3 on all 220 MuscleMap scans (2026-11-30; `jobs/e3_job.py`, HF CPU, 6-7 min, 0 failed; `e3_v1..v3/` with per-scan
  measures). v1: 417 of 11,177 flagged (3.7 %): outside 175, volume 282, side 4. The volume spread exposed the cut test:
  "uncut" thigh muscles varied 2-3x. v2 (cut = touches the body's first/last slice): 408, no real change - MuscleMap
  stops labelling short of the scan's end (s1009: femur reaches the last slice, sartorius stops 5 cm before it, 4 mL).
  v3 (cut = a bone in the muscle's slices leaves the scan): 304 flagged (2.7 %), volume 144; 39 of 40 muscles keep >= 5
  uncut instances; spreads: trunk and hip muscles 1.2-1.4x, thigh muscles still 2-3x. Remaining cause: the base labels
  also stop a few slices short of the edge (s1234: body from slice 1, femur from slice 4), so an exact touch test misses
  cuts; 54 of the 144 volume flags are two elderly trauma pelvis scans (s1050, s1234) with partly shown trunk muscles.
  Next: measure how far the labellers stop short of the edge from the data and use that as the edge band; then also
  real MuscleMap misses show up alone (s0837: knee in view, sartorius labelled only on the upper half, 24 mL).
- E3 edge band (2026-12-01; `edge_band.py`, `e3_v4/`, `e3_v5/`). Measured on all 1,226 scans how a scan's edge shows
  in the bone labels: a cut bone ends on a full cross-section, a real end tapers (end slice ~7 % of the bone's median
  slice). Equal-error width 0.295 between gap-0 ends and ends > 30 slices from the edge; band = last gap where a wide end
  is more likely cut than real: 3 slices (P 0.93, 0.72, 0.60, then 0.04). Gaps are taken under each bone's own footprint
  (tilted patients). Volume flags 144 (v3) -> 101 (v4, body-edge gaps) -> 90 (v5); total 264 of 11,177 (2.4 %).
  s1050/s1234 drop out; s0837's half-labelled sartorius is now flagged on its own. Left: s0120 (pelvis scan cut at the
  upper thighs, the labeller thins the femur's last slice to a sliver, so the width test still calls it a real end: 17
  flags) and s0062 (metal hip implant, streaks around the left hip: 11 flags) -> next refinement is metal = unknown.
- E4-E6 dropped (2026-12-01, first-principles check asked by the user: "is there a non-training way?"). The usual route
  is to run the teachers on every scan and filter, which is what E3 already does. Measured: MuscleMap $0.008 per scan on
  HF t4-small (200 scans, $1.60); a student would cost about $30 to train (estimate) and about $0.003 per scan to run, so
  it pays off only past about 6,000 scans (15-20k on Colab prices); a student copying its teacher can at best match it.
  Instead: MuscleMap on every remaining scan with lumbar, pelvis or leg slices (906 in all, 220 done, 686 to do; list in
  `musclemap_rest_cases.json`), crop + 50 %, on Colab, output `musclemap_rest/`, then E3 on all. E5's question (hard-
  example sampling) and E6's (does the filter help) move into the generator training, where the answers are used. The
  cache job (`jobs/e4_cache_job.py`) and the student trainer (`jobs/e4_job.py`) are kept, parked: worth it only if tens of
  thousands of new scans need labels or a labeller has to run inside a training loop.
tests; cost table before anything larger. The full data preparation + training plan follows these results.
- E3 v6 (2026-12-01): all 906 MuscleMap scans (smoke + e2_200 + the 686 Colab scans, 0 failed, median 21 s/scan on L4).
  30,005 muscle labels, 1,082 flagged (3.6 %): outside 970, volume 134, side 5, pieces 0. 22 scans have more than half
  their muscles dim (264 of the outside flags): a whole-scan problem (CT/label mismatch or HU scale), to be checked and
  dropped as scans rather than per muscle. Elsewhere each muscle's median muscle-bright share is 0.72-0.9, so the 0.5
  majority rule sits well below normal; latissimus dorsi (14 % dim) is the thin muscle most often flagged.
- E3 v7 (2026-12-01, commit e69ffb0): the 22 dim scans of v6 were not misaligned (no z shift or flip fits better; air
  -1000 / fat -100 HU as usual) but low-dose noisy CT (noise std ~100 HU in muscle vs ~20) or fat-infiltrated muscle
  (muscle median -80..-15 HU). Brightness is now judged against the scan's own base muscle labels (MuscleMap label
  flagged when less than half as muscle-bright as them; "unjudged" when they are themselves mostly outside the window).
  906 scans: 626 of 30,005 labels flagged (2.1 %): outside 468, volume 134, unjudged 32 (s1132, s1165, s1199), side 5.
  s1399 and s1178 keep 40 and 37 outside flags: there MuscleMap's labels are dimmer than the scan's own muscle, i.e. they
  reach into fat. Labels to train on: the 29,379 unflagged; flagged ones count as unknown.

### 14.20 Full data preparation + training plan for MARROW-body (for review, 2026-12-01)

Basis: 14.16-14.19 and the measured tests E1-E3 (E4-E6 dropped on cost). Every step gives its first-principles line
(goal; simplest route; its measured or estimated cost; why this route). GPU steps on Colab Ultra, priced in compute units
(A100 about 5.4 units/h, L4 about 2.3 units/h, measured on our runs; G4 rate read from Colab before use). About 800 units
are left this month (820 after the upgrade, minus today's 4.5 GPU-hours of MuscleMap on L4), 1,000 a month after.
CPU steps on HF CPU jobs (cpu-upgrade, $0.03/h: cents).

**Status of the data (done).** 1,226 TotalSegmentator CTs with labels_v2t (base tasks at native resolution, trunk-muscle
and breast teachers merged, 1,226 of 1,226 ok); MuscleMap on all 906 scans with lumbar, pelvis or leg slices (0 failed);
E3 v7 filter: 29,379 of 30,005 MuscleMap labels clean, 626 to treat as unknown; 151 heads of MARROW-1.2; label tree v2t
(193 labels); body frames (B0) and compartments (B1).

**Part D: data preparation (all CPU, about $1 in all, about half a day of wall time).**
| Step | What | First-principles line | Cost |
|---|---|---|---|
| D1 | merge MuscleMap into labels_v2t -> labels_v3 (rule of 14.18 M2: inside a TotalSegmentator muscle group the group is the boundary and MuscleMap splits it; outside any group MuscleMap labels tissue_types muscle; E3-flagged labels and disagreements -> "muscle, group not given") | the training targets need one label map per scan; the merge rule already exists (teacher_merge.py), so this is a run, not a build | HF CPU, ~20 min |
| D2 | metal streaks -> unknown (metal_artifacts.py from the head stage, applied to every body scan before training targets and the E3 brightness test) | the open E3 fault (s0062, s1125); reuse the head code | HF CPU, ~20 min |
| D3 | rebuild label tree and compartments on labels_v3 (label_tree.py, label_stats.py, body_compartments.py); breast placed by the existing contact-majority repair with fat classes allowed as neighbours (the open item) | ~120 new muscle names must sit in the tree before training; code exists | HF CPU, ~15 min |
| D4 | training cache: per scan CT-free targets (node label per voxel at 16 mm tokens and its fine grid), shell, segment ids and frames, source and region tokens, unknown mask; the 151 heads converted to the same format | one read per training step instead of re-deriving; same pattern as the head stage's prep | HF CPU, ~1 h |
| D5 | held-out sets fixed now: 60 body scans spread over regions (trunk, pelvis-legs, whole) + the 15 release test heads + the elf shell; never trained on | scores must compare across every later run | none |
Not in version 1 (each needs its own labeller or download first, added later under the partial-data rule 14.15): VSDFullBody
(116 GB, post-mortem, pseudo-labels on Colab ~10 units), hand/foot MRI sets, cloth simulation (14.14), prone scans.

**Part T: training, each step gated before the next.**
| Step | What | First-principles line | Card, time | Units |
|---|---|---|---|---|
| T0 | smoke: whole pipeline on 20 scans, 200 steps each stage; profile VRAM, RAM, GPU use to pack later runs | catches bugs for under 1 unit (rule: smoke then big card) | L4, ~30 min | ~1 |
| T1 (H1) | autoencoder test, ~100 scans: latent 16 / 32 / 64 channels, node labels as own classes vs leaf sets; packed as parallel processes | the autoencoder bounds every later score; the head stage showed decoder faults pass straight through (gate-each-stage) | A100, ~2 h | ~11 |
| T2 | full autoencoder on all training scans at T1's choice; gate: per node reconstruction at or above the head model's per-compartment level, volume check, thin fat and eyes/air first | needed once; reused by every generator size | A100, ~5 h | ~27 |
| T3 (B3) | scaling and design arms on ~300 scans, 5k steps each: generator 30M / 100M / 300M; on the 30M only: E3 filter on/off (E6's question), uniform vs loss-weighted scan sampling (E5's), with/without pelvis-only scans (partial-data gate) | size is picked by held-out loss, not guessed; the cheap arms answer the dropped E5/E6 questions where they matter | A100, ~10 h (30M x4 packed ~2 h, 100M ~2 h, 300M ~6 h) | ~55 |
| T4 (B4) | full generator at the chosen size, ~50k steps, 4,000-token windows, diffusion-forcing windows for seams; uploads every stage; resumes | the deliverable; Ultra's 24 h background runs fit it | 100M: A100 ~20 h; 30M ~6 h; 300M ~60 h (3 sessions) | 100M ~110 (30M ~33, 300M ~325) |
| T5 | scoring on held-out bodies per region (volumes, centres, one piece per bone and muscle, fat thickness) against the baselines; the elf's body (shell / output / see-through overlay) | proves it beats the simple routes before any release | L4, ~1 h | ~3 |

Baselines in T5 (the "simple route" each score must beat): nearest training body warped to the shell (14 Baseline,
v7), the surface-fitted atlas, and, where its licence allows research use, HIT (Keller et al. 2024, tissue from an SMPL
body) for lean / fat / bone.

Time estimates scale from MARROW-1.1 (14.6M generator, ~1,500 tokens, 50k steps ~1.1 h of an A100) by parameters x
tokens per step: 100M x 4,000 tokens is ~18x, so ~20 h; uncertain by about 2x until T0 measures it (larger models use the
card better, attention at 4,000 tokens costs more).

**Totals.** With the 100M generator: about 205 units (about $20 equivalent), within this month's ~800. Worst case
(300M chosen, a T4 rerun after a failed gate): about 450 units. CPU data steps: about $1.

**Not in this plan (later, on their own plans):** Stage 2 detail / medical branch (14.12), arm and forearm muscles by
atlas fit (14.18), VSDFullBody and hand/foot sets, cloth-simulation augmentation, gravity flag, the flesh runtime
with ARDY. VolMusCo (arXiv 2611.36883, 9-tet muscles, code not released) is a candidate for the runtime's muscle
representation once its code appears.

### 14.21 Build note for D3-D4 and T0: what has to be written first (2026-12-02, for review)

Correction to 14.20: D1 and D4 are not just runs. MuscleMap adds 76 new muscle names, so label ids pass 255 and labels_v3
is uint16 (old ids kept, 255 still unknown, new names 256-331). The body trainer itself does not exist yet: the head stage
has the patch-transformer autoencoder (tvae.py) and the shell-conditioned flow transformer (flow_f1.py / field_flow.py),
but nothing for whole bodies. What is written, and what reuses what:

**Done for D1-D3 inputs (commit 65e4d4a):** `musclemap_merge.py` (rule of 14.18 M2; each MuscleMap muscle's parent is
measured, not listed: the labels_v2t label holding most of its voxels; an existing name such as erector spinae takes its
parent group only in scans lacking that name, since the trunk teacher ran on 300 scans), `bone_labels.py` (D2: bone =
part of the skeletal system in UBERON, or under "skeletal element" in the tree; 86 labels; metal artifacts keep these,
other labels become unknown), `jobs/d123_job.py` (one CPU pass: merge, metal, label statistics, brightness per label).

**To write (adapted from the head code; about 600-900 lines in all):**
| Piece | What | Reuses |
|---|---|---|
| D3 tree | label_tree.py on labels_v3 plus the 151 heads' names (one tree for head and body); compartments become a cut of the tree, so body_compartments.py (hand groups) is not used for training | label_tree.py as is (uint16-safe); head label stats/brightness from the head repo |
| D4 cache (`body_cache_job.py`, CPU) | per scan on one 2 mm grid (16 mm token = 8^3 voxels, the head's patch shape): node label per voxel, unknown mask, shell (signed distance pooled 4^3 + share known, as field_prep), per token its nearest bone segment and coordinates in that segment's frame (B0), source and region ids; heads resampled 1 -> 2 mm into the same form | field_prep.tokens_feats, body_frames.py |
| autoencoder (`body_ae.py`) | tvae.py with the tree's classes; node labels as own classes vs leaf sets (T1's question); unknown voxels carry no loss; random crops of 16^3 tokens | tvae.py |
| generator (`body_flow.py`) | flow_f1's transformer with windows of up to 4,000 tokens, shell tokens, skeleton tokens (segment embedding + frame coordinates), source token, per-token noise levels (diffusion forcing); velocity loss, marginal tree loss on the decoded output later (F3) | flow_f1.Flow, field_flow |
| Colab runner | one script per stage, uploads every checkpoint and prediction, resumes | colab_runner.ipynb pattern |

T0 then runs this whole chain on 20 scans (L4, ~1 unit). Head resampling to 2 mm costs the head detail below 2 mm (teeth,
eyelids); acceptable for game compartments; the head-only model MARROW-1.2 stays the detail route.

**Results 2026-12-02.**
- **D1 done** (HF CPU, 42 min, commit 65e4d4a): labels_v3 for all 1,226 scans, 0 failed, 906 with MuscleMap merged; 263
  names (76 new, ids 256-331, uint16). Measured parents match anatomy: vasti and rectus femoris -> quadriceps; hamstrings
  -> posterior compartment; adductors, gracilis, pectineus, obturator externus -> medial compartment; iliacus, psoas ->
  iliopsoas; thoracolumbar multifidus -> transversospinalis; TFL, piriformis, gemelli, biceps short head -> no group.
  Private repo `labels_v3/` (+ notes.json, musclemap_parents.json), `label_tree_v3/label_stats.json`, `label_hu_v3/`.
- **D2 failed, not applied**: the head rule (metal = voxels at the scan's saturation ceiling) finds nothing in these body
  CTs: they were resampled, so there is no saturation plateau (scan maxima 978-30,571 HU, median 3,262; s0062 3,399,
  s1125 3,514, both 0 metal voxels). labels_v3 carries no metal mask; D2 can be added later as an unknown overlay
  without redoing D1. Needs its own rule, measured first (e.g. connected volume above the brightest bone of the same
  scan, checked on s0062 / s1125 against clean scans).
- **D3 tree built** (local, uploaded `label_tree_v3/label_tree.json`): 269 labels, 419 nodes, all placed, 93 of 93
  left/right pairs siblings; alone at the root: atrial appendage, kidney cysts, brain. **Fault:** a group label is a
  sibling of its members, not their parent (thigh_medial_compartment sits beside adductor longus; iliopsoas beside
  iliacus), so "muscle of this group, which one not given" cannot be scored as a set. Fix (to do): make each measured
  parent group an internal node over its member muscles, from musclemap_parents.json, not by hand.

### 14.22 D1 v2, tree fix, D2 v2, body trainer and T0 (2026-12-02)

**D1 v2 (HF CPU, 27.5 min, 1,226 scans, 0 failed; commits 3a701f7, 01319cc).** Two faults of the first run fixed:
- *Existing names took wrong groups.* A name already in labels_v2t (trapezius, subscapularis, deltoid ...) took its
  measured parent group in scans lacking the name; those parents were MuscleMap guesses outside the scan's body region
  (right trapezius -> gluteus maximus, subscapularis -> hip / iliopsoas). Now an existing name only fills unnamed muscle.
- *Sides decided apart.* Parents are now measured on both sides pooled (one kind of structure, as in the tree); the
  splenius / semispinalis capitis left-right mismatch is gone.

**D3 tree fix.** `label_tree.group_nodes`: each group label (quadriceps, thigh compartments, iliopsoas, autochthon)
becomes the node over its members, from the measured MuscleMap parents plus the teacher merge's own record
(teacher_merge.PARENT: erector spinae, transversospinalis -> autochthon; psoas major -> iliopsoas), with a leaf
"<group>:other" for what no member covers. Rebuilt on D1 v2 data: 279 labels, all placed, 93 of 93 pairs siblings
(`label_tree_v3/label_tree_groups.json`).

**D2 v2, metal (measured on s0062, s1125 and two other scans first).** These resampled CTs show the scanner ceiling as
its own peak in the brightness histogram, above a valley from bone. Rule: over all scans pooled, the ceiling peak is the
bin rising most over the lowest count before it (3,070 HU), the valley that lowest count (2,730 HU); metal = blocks
above the valley reaching the peak. Metal is found right (prostheses inside the femur labels, kept as bone; an outside
object on s0011). Streaks: the head rule (interpolating across metal slices) marked whole slices over a hip prosthesis's
120-160 slices, so streaks are now voxels outside their label's central 99 % brightness range on slices holding metal.
**Still too wide:** 713 scans hold some ceiling voxels (median 1.8 ml: contrast, small implants); on contrast scans the
brightness test fires over every metal slice, so the unknown volume has median 62 ml but 10 % of scans lose > 1 L
(max 11 L, s0115). It only removes supervision (no wrong labels), so T0 goes ahead on it; before T1 the streak test
should be limited to voxels connected in-plane to the metal (to be measured on s0115, s0654, s0910 first).

**D4 body cache (`body_cache.py`, `jobs/body_cache_job.py`).** Targets: tree nodes, an outside leaf, and partial-label
sets: where MuscleMap (outside mm_z or not run) or the trunk teacher did not run, an unnamed-muscle or lean voxel's
target is exactly {its class + the names that source would have split it into} (the lowest common tree node was near the
root for lean). Breasts are never hidden (the breast teacher ran on every chest scan). 414 targets over 270 leaves. 2 mm
grid, 16 mm tokens, shell 64 + 1 features, nearest B0 segment and segment-frame coordinates per token, skeleton tokens.
T0 cache: 20 scans (16 train, 4 val), 1.2 min, median 4,800 tokens, max 11,400.

**Trainer.** `body_ae.py`: tvae's patch transformer, input = target ids (unknown embedded), output = leaves, loss = -log
P(target's leaf set); the decoder refines in 32 channels before the per-leaf projection (a 3^3 conv over all 270 leaves
cost 0.5 TFLOP per crop). `body_flow.py`: interior (noisy code, own t per token), shell, skeleton and source tokens;
windows of the W nearest tokens; diffusion forcing half the time. `jobs/t0_body_job.py` runs the whole chain; a 30-step
local run (GTX 1650) passed end to end. T0 runs on an HF L4 job (Colab tab did not respond).
- **Streak fix measured (local, 4 scans):** keeping only odd voxels joined in-plane to the metal: s0115 11,129 -> 14.5 ml,
  s0654 9,247 -> 60.5 ml, s0062 202 -> 4 ml, s1125 137 -> 17.5 ml; marks sit at the metal. Neither rule catches the faint
  streak bands across s1125 (known limit). In d123_job.py; D1 rerun (HF CPU, ~30 min) before T1.

**T0 result (HF L4, 18 min, ~$0.25; 16 train / 4 val scans; private repo `t0_body/`: checkpoints, codes, samples, results.json).**
Plumbing, memory and speed check passed; quality numbers are only a baseline (1,500 steps each on 16 scans).
| | autoencoder (crops 8^3 tokens, batch 4) | generator (38.5 M, windows 4,000 tokens, batch 2) |
|---|---|---|
| speed / memory on L4 | 0.33 s/step, 7.5 GB | 0.35 s/step, 4.5 GB |
| last loss | set NLL 0.80 (KL 41) | velocity 0.63 |
| val, voxel in an allowed leaf set | 77-89 % (whole scans) | 35-53 % sampled vs 66-81 % autoencoder ceiling (same window) |
| val, mean leaf Dice | 0.25 | 0.05-0.21 sampled vs 0.21-0.37 ceiling |
Both stages learn and fit easily on one L4 (memory leaves room for 16^3-token crops and larger windows). T1 sizing
follows from these timings; it waits for the D1 rerun (streak fix), the full D4 cache and a cost table.
- **D1 rerun with the connected streak rule done** (HF CPU, 27.5 min, commit 205ab53; 1,226 scans, 0 failed): unknown
  from metal per affected scan now median 2.0 ml, max 163 ml (was 62 ml and 11.2 L). Same valley/ceiling (2,730 /
  3,070 HU). labels_v3, label stats and brightness in the private repo are this version; the tree is to be rebuilt on
  them before the full D4 cache.
- **Tree rebuilt and full D4 cache done** (2026-12-02). Tree on the rerun labels: 279 labels, all placed, 93 of 93 pairs
  siblings, 10 groups (`label_tree_v3/label_tree_groups.json`). `body_cache_v1/` (HF CPU, 17.9 min, commit acf793f):
  1,226 scans, 0 failed, 414 targets over 270 leaves; splits train 1,080 / val 57 / test 89 (TotalSegmentator's own;
  D5 held-out lists still to do); 8.34 M tokens in all, median 6,070 per scan, max 26,800 (windows of 4,000 cover it);
  13 thin slab scans have no bone segment (seg = none).

**T1 result (Colab L4, 268 min, ~10 units; commit 8a0dbaa; 100 train / 20 val scans of body_cache_v1, 10k steps per
arm, two arms at a time; private repo `t1_ae/`: ae.pt, result.json per arm, summary.json).** Whole val scans:
| arm | set acc | leaf acc | mean leaf Dice | leaves with Dice < 0.5 | s/step (2 per L4) |
|---|---|---|---|---|---|
| 16 set | 92.7 % | 94.7 % | 0.758 | | 0.66 |
| 32 set | 93.8 % | 95.5 % | 0.792 | 20 of 209 | 0.66 |
| 64 set | **94.7 %** | **96.0 %** | **0.819** | 14 of 209 (median 0.877) | 0.53 |
| 16 node | 92.1 % | 94.1 % | 0.754 | | 0.39 |
| 32 node | 93.3 % | 95.0 % | 0.788 | | 0.37 |
| 64 node | 93.9 % | 95.5 % | 0.803 | 20 of 209 | 0.37 |
- Latent size: every doubling still pays (+0.034, +0.027 Dice for set); no plateau at 64, so 128 is worth one arm in T2.
- Target form: set beats node at every size (+0.004 / +0.004 / +0.016 Dice), and node gives a group output on 9.9 % of
  voxels (names no single leaf) where set gives none. Node is ~40 % faster per step, which does not outweigh this.
- **Choice for T2: leaf-set loss, 64 channels per 16 mm token** (plus a 128 arm to find the plateau).
- Failures are rare structures: hand bones (carpals, metacarpals, phalanges, right radius: Dice 0.0-0.1), right biceps
  femoris short head 0.0, C2/C4 0.3-0.45. Few of the 100 training scans hold hands; the full 1,080 scans and sampling
  crops by leaf rarity should be checked on these before blaming the latent.

**T1 per-structure check (local GTX 1650, 2.9 h; `t1_eval.py`, `t1_eval_report.py`; private repo `t1_ae/eval/`).**
64:set and 64:node on the 20 val scans and 40 train scans (the 65 train scans holding a leaf of the rarest quarter come
first). For every leaf in every scan: Dice, surface Dice (boundary within one 2 mm step), 95 % surface distance, pieces /
tunnels / cavities (Betti numbers) of truth and reconstruction, thickness (largest inscribed diameter), volume.
- **Spread (64:set, val, 2,091 leaf-scan pairs):** Dice mean 0.855, median 0.914, worst tenth below 0.676, sd 0.185;
  surface Dice mean 0.910 (worst tenth 0.786). Train: median 0.928, worst tenth 0.767. Set beats node again on the spread.
- **Two different failure causes.** Thickness predicts the gradual losses (Spearman 0.73 with val Dice; volume 0.66;
  structures under about 10 mm across sit at 0.4-0.8). The total failures (Dice ~0) are all leaves held by 3-6 training
  scans (hand bones, right radius/ulna, one muscle head), and hand bones fail on training scans too (phalanges 0.00),
  so the crops almost never land on them: a sampling problem, not only a latent problem. Rarity in general barely
  matters (Spearman 0.12) once a leaf is in more than ~15 scans.
- **Topology is broken in a consistent direction:** the reconstruction has more pieces than the truth in 84 % of pairs
  (stray islands; the truth itself has > 1 piece in 20 %), extra tunnels in 43 %, extra cavities in 35 %; fewer of each
  only 6 / 16 / 5 %. Island sizes were not measured yet (speckles vs real splits).
- **For T2:** (1) crops sampled by leaf rarity; (2) a topology term aimed at extra pieces and holes, compared to each
  scan's own truth (no blanket "no holes": vertebrae have a canal, FOV cuts split ribs); measure island sizes first to
  choose between a cheap connectivity term and clDice / skeleton recall; (3) thin structures (< 16 mm token) go to the
  finer detail stage (Stage 2) rather than a bigger code everywhere. The label tree stays: it decides what a voxel may
  be named when a source labels coarsely; topology only judges shape within a label.
- **What the extra pieces and holes are** (`t1_islands.py`, 64:set, 6 val scans, 609 named-structure pairs, 18 min local):
  - *Stray islands* (touch no true voxel of their label): in 89 % of pairs, 10,650 in all, but specks: median 2 voxels,
    90 % <= 8 voxels (2x2x2), none as large as one token; 0.5 % of predicted volume. They sit far from their structure
    (median 9 cm, 90th pct 33 cm): scattered wrong labels inside other tissue, not ragged edges. Without them the
    piece count is wrong in 24 % of pairs instead of 84 %.
  - *Real splits* (one true piece broken into >= 2): 15 % of named pairs, 107 in all, mostly in sheets and long thin
    structures (latissimus dorsi, psoas, obliques, serratus, pectoralis, costal cartilages, portal vein). The diffuse
    classes (gas, fat, unnamed lean) split far more, but their truth is fragmented itself.
  - *Extra cavities*: pinholes, median 1 voxel, max 17.
- **Choice of topology terms for T2:** (1) splits -> Skeleton Recall loss (Kirchhoff et al. 2024, open code in nnU-Net,
  cheap: a precomputed skeleton of the truth, recall on it), only on labels whose truth is one piece in that scan, so
  FOV cuts and naturally fragmented classes are left out; clDice if that is not enough. (2) islands and pinholes are too
  small to move Dice and need no loss term: nnU-Net-style post-processing (keep the pieces connected to the main
  structure, fill cavities the label does not have), with the choice to apply it per label made on validation data as
  nnU-Net does. Betti-matching loss is not needed.

**D5 done and T1b prepared (2026-12-03).**
- **D5 held-out list** (`d5_heldout.py` -> `research/interior_model/data/heldout_body_v1.json`, also in the private
  repo): 60 body scans, 20 per region from the skeleton tokens (trunk 591 scans in all, pelvis-legs 114, whole 446),
  TotalSegmentator test split first, then val, then train (pelvis-legs: 10 test + 4 val + 6 train), women and men
  alternating, spread over age. Heads keep the head model's test split; the elf shell is not training data. Every body
  job drops these scans from training (none were in T1's 100).
- **Skeleton maps** (`body_skel.py` -> `body_skel_v1/`, local CPU, ~7 s per scan): per voxel the leaf whose tubed
  skeleton (skimage 3D thinning, tubed by one voxel as in Kirchhoff et al.) passes there, only for leaves that are one
  piece in that scan's truth; skeletons stay inside their leaf, so one uint16 map per scan holds them all.
- **Trainer** (`body_ae.py`, `jobs/t1_ae_job.py`): arm flags r = leaf-balanced crops (a leaf drawn uniformly, then a
  token holding it), s = Skeleton Recall loss (weight 1 as in the paper; set form only); SPLIT reuses an earlier run's
  scans. Local smoke (3 arms x 30 steps, GTX 1650) passed end to end.
- **Eval** (`t1_eval.py`): cc3d / edt instead of scipy, plus the Dice after each clean-up candidate (largest piece,
  filled cavities, both) so the clean-up is chosen per leaf on validation data.
- **T1b arms** (T1's 100/20 scans, 10k steps; T1's 64:set is the baseline): 64:set:r, 64:set:rs, 128:set:rs.
