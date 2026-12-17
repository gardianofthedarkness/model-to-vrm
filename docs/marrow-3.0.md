# MARROW 3.0: the body as sections along its middle lines

Status: architecture of record, opened 2026-12-16. Nothing is trained yet. This document replaces the generator
part of `interior-model-plan-v9.md` for the body; v9 stays as the record of the 3D token line and its results.

Who said what is marked throughout: **[user]** is a decision or idea of the user, **[proposal]** is Claude's
suggestion not yet confirmed, **[measured]** is something we looked at, **[literature]** is from papers found by
search (one search each, abstracts only, full texts not read).

## 1. Why we change course

**[user, 2026-12-16]** The head model (MARROW 1.x) works because a head is, overall, one convex ball. A body is
not: it is branching, donut-like tubes, and the limbs move. Filling such a shape as one 3D block of tokens asks the
model to solve shape, posture and content at once, and it failed where the shape is least ball-like: every 3D run,
up to the 300M models, was weakest on the arms.

**[user]** The Atlas paper shows the other way. It does not decide a smooth 3D scene, because a scene is complex
and not convex. It fixes a camera trace, generates 2D views densely along it, each view seeing the earlier ones
like a chat history, and only afterwards lifts the views to 3D with depth. We missed this at the start.

**[user]** A second, independent reason: 2D image generation with flow matching reaches almost the detail of the
original picture natively. We no longer need a coarse stage and a detail stage, and we no longer need the
compartment preprocessing that loses fidelity. The model learns from full brightness.

Our own evidence agrees on the first point: the elf's arm failure was her pose (CT has no T-pose), the fix that
worked was making direction part of the data, and the head works in one fixed frame.

## 2. The idea in one paragraph

Draw a middle line through every near-cylindrical part of the body (each limb segment, the torso, the neck). Cut
grey-value CT sections square to that line. Each section is then a simple, nearly convex contour with a filling
that looks much the same in every person and every posture. Train a 2D flow-matching image generator that draws
these sections one after another along the line, each seeing the ones already drawn. The line is not what drives
the generation; it is the alignment that makes all the data comparable **[user: "more of a data alignment
precondition"]**. Stacked sections at known places on a known line are already a 3D volume in straightened
coordinates, and are bent back to the person's pose by a fixed warp.

## 3. Parts of the architecture

### 3.1 The trace (middle lines)

- **[user]** A "convexity middle line" built from the shell, covering limb and torso contours, so each cylindrical
  contour gives an unconfusing fill.
- **[proposal]** In training data the line comes from the bones (ENHANCE.PET gives every limb bone; we measured
  centre, axis and length per bone in `enhance_prep/bones.json`). For a character there are no bones yet, so the
  line comes from her fitted rig and shell. The two must agree; that agreement is a gate to check before training.
- **[proposal]** Each section is re-centred on the limb's own outline, so the line runs through the middle of the
  flesh, not through the bone.
- **[proposal]** In-plane rotation: forearm and lower leg carry their own frame (the second bone fixes it). Upper
  arm, thigh and torso need a frame from the neighbouring segment. Open.

### 3.2 Sections

- Grey values (Hounsfield units), at the scan's in-plane sharpness (about 0.8 to 1 mm), not labels.
- **[user]** Partial scans are fine: a scan with only a forearm is a full set of forearm sections.
- **[user]** Much derived data from few scans: every place along every limb, and every tilt at a joint, is a sample.
- **[proposal]** Each section carries its plane as a condition: which segment, how far along it, and its tilt
  against the two bones it lies between. Without this the model cannot know which cut it draws.
- **[proposal]** The limb must be cut free of its neighbours (see 6).

### 3.3 Joints

- **[user]** At each joint, jitter the section normal inside a small ball; the angle range is set by the joint's
  possible range of motion.
- **[proposal]** This also settles reassembly at joints: at generation the cutting plane sweeps smoothly from one
  bone's direction to the next, like a fan round the joint, and every plane of the fan is a tilt the model has seen.
- **Known limit:** a tilted cut through a straight joint is not a bent joint, where the flesh has moved. Bent
  joints come only from scans that hold them. ENHANCE.PET has arms up and arms down (shoulder); elbows and knees
  are mostly straight.
- **[proposal]** Treat each joint as its own ball-like block, as the head is, overlapping the tubes on both sides.

### 3.4 The generator

- **[user]** A 2D, trace-aware, autoregressive flow-matching image model in the manner of Atlas.
- **[proposal]** Conditions per section: the shell's outline in that plane, the plane description (3.2), and the
  sections already drawn.
- **[proposal]** Order as Atlas does it (our reading of its appendix, plan v9 section 4b): a few key sections
  spread far apart first, then the stretches between them, each tied to the same key sections. Atlas measured that
  walking order drifts badly on long traces and key-first does not.
- **[proposal]** Start from an existing pretrained image autoencoder and flow model if one fits, before training
  anything from scratch. Not chosen yet.

### 3.5 Judging

- **[user]** No more 3D Dice as the measure. Pick the most telling key sections of the body and measure CT picture
  losses, for which papers and literature exist.
- **[user, 2026-12-16]** Bones breaking between sections is not a separate problem to engineer around: the
  generator is autoregressive and trained with forcing (each section in the context carries its own noise level,
  as decided for stage 2), and Atlas shows that this family of techniques stays consistent over long traces. No
  second model and no extra loss for continuity.
- Bone continuity along the limb is still counted when we look at results, as a reading only, never as a training
  term. It tells us early if the consistency claim does not transfer to sections.

### 3.6 Back to 3D, and the interpolation question

**[user, open question]** Atlas uses depth to get from pictures to 3D. What is our analogy, and must we generate
at pixel fineness along the limb to avoid interpolation, which may be neither efficient nor necessary?

**Answer.**

1. *Depth has no counterpart for us, and needs none.* Atlas needs depth because a photo does not say how far away
   each pixel is. Our sections are cuts at places we chose: every pixel's 3D position is known. What Atlas
   estimates, we are given.
2. *Our counterpart to Atlas's second pass is filling between key sections.* By our notes Atlas generates the
   in-between views with the same model, each tied to its keyframes; it does not interpolate them. We do the same:
   the model draws the in-between sections given the key sections on both sides.
3. *Pixel fineness along the limb is not needed.* Three reasons.
   - The data does not have it. Most scans are sharp within a slice and 2.5 to 3 mm between slices. Sections every
     2.5 mm along the limb already match the best the data offers.
   - The use does not need it. The flesh runtime works on 5 mm cubes.
   - The limb's long direction is the smooth one. Muscles and bones run along it, so neighbouring sections differ
     little. After straightening, this is the easiest direction in the body to fill in.
4. *Rough size.* At 2.5 mm, two arms (about 0.6 m each) and two legs (about 0.85 m each) are about 1,200 sections;
   a torso and neck add about 300. That is the length of a one-minute video, a size video models handle. Key
   sections every 2 cm or so would be about 150 for the limbs. These are estimates, not measurements.

**[literature]** Existing work on exactly this. Found by search; abstracts only.

| Work | What it does | What it means for us |
|---|---|---|
| [TRACE](https://arxiv.org/html/2507.00802v1) | 3D CT as a sequence of 2D slices treated like video frames, overlapping frames for any length | Closest in spirit; conditioned on anatomy |
| [CTFlow](https://arxiv.org/html/2508.12900v1) | Latent flow matching, long-range autoregressive along the volume | Flow matching for CT slices exists and works in latent space |
| [PIVM](https://arxiv.org/pdf/2603.22626), [GuideGen](https://arxiv.org/html/2403.07247v1) | Each slice from the previous generated slice plus a mask | Simple previous-slice conditioning; reported smooth |
| [MedGen3D](https://arxiv.org/html/2304.04106v2) | Slice sequences with slice index as a condition | Position along the stack as a condition, as in 3.2 |
| [PHASOR](https://arxiv.org/pdf/2604.01053) | Argues slice-wise methods break long thin structures such as vessels | The risk our bone-continuity check is for |
| [TPDM](https://www.arxiv.org/abs/2303.08440), [Score-Fusion](https://arxiv.org/html/2501.07430v2) | Two 2D models on perpendicular planes combined give 3D consistency without a 3D model | A known cure if sections do not join up: a second model on lengthwise cuts |
| [Inter-slice consistent noise](https://arxiv.org/html/2602.04162) | Shares the sampling noise across slices instead of adding a model | A cheaper cure for the same problem |
| SAINT and a [2026 head-CT follow-up](https://arxiv.org/pdf/2606.09953), [SR4ZCT](https://arxiv.org/pdf/2405.02515.pdf) | Learned filling between CT slices; SR4ZCT trains on the sharp in-plane direction and applies it to the coarse one | Filling between sections is a studied problem; also a way to sharpen our tilted cuts |

The perpendicular-model and shared-noise cures are listed for the record only; they are not part of the plan
(see 3.5: consistency comes from forcing and the autoregressive context).

One point to settle when the generator is specified: by our notes (plan v9, A3 and section 4b) Atlas itself keeps
its context clean and gets its long-range consistency from the key-first order; per-section noise is our own
stage-2 decision. The two fit together, but which sections are noised in training has to be written down.

None of these straightens limbs or handles posture; they all work on scanner slices of the trunk or head. The
alignment along middle lines is the part that is ours.

## 4. What carries over from earlier work

- **Hair and cloth.** The covered-copy idea (the shell read as cover where it is hair or cloth) carries over as a
  condition on the section's outline. **[user, 2026-12-15]** wanted the arm fix and hair masking kept.
- **Names.** Generate plain grey values first, names and tissue types later, as in the plain-CT direction. The user
  preferred the old named-unit model's look; how names are read off the grey sections is open.
- **The trunk.** The old named-unit 300M model does the trunk acceptably. **[proposal]** limbs first; the torso
  follows as one more tube once limbs work.
- **The head.** MARROW 1.x stays as it is.
- **Data rules.** Adults only; no scan, render or single-person face shape leaves private storage.

## 5. First evidence

**[measured, 2026-12-16]** `enhance_prep/sections_first.png` (private): sections square to the bone, re-centred on
the limb outline, from four people (two arms up, two arms down).

- Forearm and lower leg line up across people and postures; the two bones sit at the same places.
- The thigh shows the same muscle pattern in the three people who have it.
- The upper arm does not line up yet: in a scanner it lies against the chest or the head, so its section holds
  ribs or skull.
- A 5 mm scan shows streaks in cuts not parallel to its slices; a 1 mm total-body scan is sharp.

Four scans, judged by eye. Not a measurement.

**[measured, 2026-12-16, later]** Fly-through of 14 people (`enhance_prep/fly_lowerleg.mp4`, `fly_forearm.mp4`;
64 sections per segment, `stacks.py`). Lower leg: 14 of 14 line up from knee to ankle, tibia and fibula at the same
places in every tile. Forearm: 7 of 14 clean; in 5 the other arm, the hand or the head lies in the section (arms
up), and in 2 the forearm rests on the thigh (arms down), the outline merges with the body and the re-centring
walks off into the trunk. So the lower leg is ready as a first training segment, and open problem 1 (cutting a
limb free of its neighbours) decides the arms. Counted by eye on one frame at the halfway point.

## 6. Open problems

1. **Cutting a limb free of its neighbours** (upper arm against chest or head; thighs against each other).
2. **The in-plane frame** of single-bone segments and the torso.
3. **Line from the shell versus line from the bones**: must agree closely enough.
4. **Bent joints** in the data are few.
5. **Coarse scans** blur tilted cuts.
6. **Names and tissue types** from grey sections.
7. **Which picture losses** on which key sections.
8. **Which pretrained image model**, if any.
9. **Branching**: shoulder, hip, and the torso where four tubes meet it.

## 7. Data

ENHANCE.PET 1.6k (mirror `enhance-pet-1.6k`, CC BY 4.0), adults: 1,674 scans. Whole arm in 203, whole leg in 219,
either in 332, at least one whole upper-arm bone in 1,363. About 85% of whole upper arms are held up, 15% down
(all 81 UC Davis total-body scans). Single scans are fetched from the split archive by range reads
(`enhance_prep/scripts/fetch_ct.py`), so no bulk download is needed. The earlier conversion of ENHANCE.PET to 2 mm
labelled volumes is cancelled; sections are cut from the original scans. The TotalSegmentator set stays available
for torso sections later.

## 8. Build order (to be approved step by step)

1. **Section maker** (PC): lines, frames, joint tilt jitter, neighbours cut away, plane description saved.
2. **Gate:** forearm and lower-leg sections from many scans line up, shown as a fly-through, and the line from a
   shell matches the line from the bones.
3. **First data set:** forearm and lower-leg sections of the 332 limb scans (Colab T4).
4. **Choice of image model and autoencoder**, with a cost table, before any training.
5. **Small generator** on forearm and lower leg; judged by picture losses and the bone-continuity check.
6. **Her forearm and lower leg**: sections stacked and bent back to her pose, shown as a moving picture.
7. Then upper arm and thigh, joints, torso.

## 9. Survey of both data sets (2026-12-16)

Data in hand: TotalSegmentator CT v2.01, 1,228 scans (mostly partial trunk, 1.5 mm, 117 labels each), and
ENHANCE.PET, 1,674 adult scans (head base to thigh mostly, 81 total-body; bones of every limb labelled).

**[measured] Joint angles over all 1,674 ENHANCE.PET scans** (`enhance_prep/joint_angles.csv`; angle between the
overall directions of the two bones, so rough, likely 10 to 15 degrees high at knee and hip):

| Joint | Limbs measured | What the data holds |
|---|---|---|
| Elbow | 1,012 | spread from about 25 to 120 degrees, half near a right angle |
| Shoulder | 3,288 | two clusters: arm down (10 to 20) and arm up (110 to 150); 2% between 30 and 90 |
| Knee | 488 | near straight only (15 to 50) |
| Hip | 3,301 | near straight only |

**[measured, by eye] Joint ball sheets** (`survey_knee.png`, `survey_hip.png`, `survey_shoulder.png`,
`survey_elbow.png`; rows people, columns tilt of the cut through the joint centre from -30 to +30 degrees):

- Knee, 6 people: the same picture in every row (condyles, kneecap, the same places), changing smoothly with tilt.
- Hip, 4 people: the same.
- Shoulder, 6 people: alike within the four arms-up people and smooth with tilt; the two arms-down people look
  different from the arms-up ones. The section always holds part of the chest wall.
- Elbow: fine in the two near-straight arms. In the four bent, arms-up elbows the section is cut by a straight
  edge: the elbow lies at or beyond the scanner's field of view. How many elbows are whole is not counted yet.

**[user, 2026-12-16]** The gap between the shoulder clusters is accepted: by design, scanning the ball of tilts
should make the model able to reason about any angle in between. It is to be tested (hold out a band of angles),
not engineered around.

**[measured, by eye] Body sheet** (`survey_body.png`, 5 ENHANCE.PET and 4 TotalSegmentator scans): neck, chest and
belly sections line up across people and across both data sets; thigh, lower leg and forearm as in section 5; the
upper arm has the chest in its section. The head and pelvis columns of that sheet are wrong (cutting bugs: head
point outside the head, pelvis plane from a bad direction), and the four TotalSegmentator scans picked were
hip-implant cases. To be redone inside the section maker.

## 10. Training plan (draft for the user's go; all costs are estimates, nothing timed yet)

One model for the whole body, trained on every segment at once, each section told what it is.

**Segments.** Tubes: neck, chest, belly, pelvis, upper arm, forearm, thigh, lower leg. Balls: shoulder, elbow, hip,
knee, each as a fan of tilted cuts. Head: stays with MARROW 1.x for now; hands and feet later.

**Sections.** Every 2.5 mm along each tube; limbs 256 x 256 at 0.8 mm, trunk 448 x 448 at 1 mm; grey values.
Rough count: 550 thousand trunk sections (both sets), 600 thousand limb sections (partial bones included), joint
fans drawn fresh each time. Neighbouring body parts are blanked by giving each bit of flesh to its nearest bone.

**Conditions per section.** Segment name, place along it, tilt against the two bones, the joint's own angle, the
section's outline (the shell), and whether the outline is skin or cover (hair, cloth).

**Stages.**

| Stage | What | Where | Estimated cost |
|---|---|---|---|
| S0 | Section maker over all 2,902 scans; sections stored as compressed latents | Colab CPU, about 20 to 30 h | about 3 units |
| S1 | Image autoencoder: search for a pretrained one, gate it on real sections (bone edges, muscle septa), fine-tune only if the gate fails | T4 or L4 | 0 to 10 units |
| S2 | Small model (about 30M) on the leg: thigh, knee, lower leg, hip. Her leg generated and bent back to her pose | T4 or L4, a few hours | 2 to 4 units |
| S3 | Full model (about 300M) on all segments, key sections first then fill, forcing as in 3.5 | G4, about 6 to 7 h | 70 to 80 units |
| S4 | Her whole body: sections stacked, bent back, shown with input shell, output, see-through overlay | L4 | about 2 units |

Balance on 2026-12-15: 122.7 units. S0 to S2 run on small cards and CPU; S3 is the one big run and is asked for
separately with a measured cost table from S2.

**Gates.** After S0: fly-throughs of every segment and the line from her shell against the line from bones. After
S1: reconstruction per tissue. After S2: picture losses on held-out key sections, bone continuity as a reading, a
held-out band of joint angles, and her leg by eye.

## 11. Scanning by degrees of freedom, not by a ball at each joint (2026-12-16)

**[user]** A ball of tilts at a joint is not enough. The forearm has two bones, and the radius turns about the
ulna along the whole forearm; hands will make this far worse. We need a mathematical model that scans along
defined axes and degrees of freedom over the entire forearm and hand.

**[proposal]** Use the skeleton as a chain of joints, each with its true degrees of freedom, and let that chain
define both where sections are cut and what each section is told.

- *Hinge* (elbow bend, knee, finger joints): one axis. The cut sweeps an arc about that axis, not a ball.
- *Ball* (shoulder, hip): three turns. The cut sweeps a cone, plus twist.
- *Twist along a segment* (forearm turn, upper-arm and thigh twist): the turn is spread along the length. At the
  fraction s along the segment the frame is turned by s times the twist angle, about the line from the radius head
  at the elbow to the ulna head at the wrist. For a section cut square to that line, a twist is only a rotation of
  the picture in its own plane, so it costs nothing to scan: the frame follows the ulna, and the section is told
  the twist angle, which says where the radius sits around it.
- *Two-axis joints* (wrist, ankle, finger knuckles): two arcs.

Every section is then described by: segment, fraction along it, and the values of the degrees of freedom next to
it. Sampling for training sweeps each degree of freedom over its range. This replaces "jitter the normal in a
ball" with "jitter each degree of freedom the joint really has", which is the same idea made exact.

To read before building (existing work, not yet read here): the ISB joint coordinate system recommendations for
the upper and lower limb, which define these axes from bone landmarks, and the MANO hand model for the hand's
degrees of freedom. Our own true-DOF joint chain (2026-12-06) and her SOMA rig give the same chain on her side.

**Data limits.** ENHANCE.PET labels the hand only as three groups per side (carpal, metacarpal, fingers), not bone
by bone, so finger angles cannot be read from the labels as they are; 191 scans hold a whole arm with hand. Forearm
twist can be measured from the labelled radius and ulna; not measured yet. Bent elbows in arms-up scans are often
outside the field of view (section 9), which is a separate problem from the one above.

## 12. First build (2026-12-16): leg chain, pixel model, section poses

Code: `research/marrow3/`. Everything below is for the leg chain (hip, thigh, knee, lower leg) only.

### 12.1 Section maker [measured]

- `leg_chain.py`. From the bone labels: hip centre (sphere on the femur points nearest the pelvis), knee centre and
  hinge axis (widest direction of the femur's far end), ankle (tibia's far end). Flesh is given to the bone it
  reaches first through the body (watershed from the bones on a 4 mm grid), so the other leg and the trunk are
  blanked. Frames use lateral and front on both sides, so a right leg comes out as the mirror image of a left one.
- Output per leg: thigh stack (1.0 mm pixels) and lower-leg stack (0.8 mm), a section every 2.5 mm, 256×256; a
  160³ cube round the knee and a 192³ cube round the hip (1.25 mm) from which tilted joint sections are cut.
- Check sheet on five people (`E:/interior_data/enhance/legs_check.png`): hip centre inside the femur head, condyles
  level in the knee's front view, kneecap in front in the side view. By eye only; no numbers.
- Colab CPU job `m3_legs_job.py` over the 1,651 adults with a femur, whole legs (219 scans) first, about 1.5 scans a
  minute on 8 cores, results in the private store under `m3_legs_v1/`. CPU high-memory runtime: 0.26 units an hour.

### 12.2 Model [built; first results early]

- No autoencoder. A transformer on raw 16×16 pixel patches of each section (JiT), the outline as a second input
  channel, eight sections per window, attention inside a section and then across sections at the same patch, a
  noise level per section. A leg is one ordered list of sections from pelvis to ankle; at a joint the plane turns
  from the upper bone's direction to the lower one's (the fan). Generation: eight key sections spread over the leg,
  then the ones between, repeated until every 2.5 mm section exists.
- First version (run `s2_leg`, 6,400 steps on 96 scans): bone in about the right place, but blocky pictures and
  broken bones. It differed from the published JiT code in several ways (found by reading the code on 2026-12-16):
  position added once at the input instead of rotated into every layer, no bottleneck patch embedding, plain
  normalisation, noise levels centred instead of leaning to the noisy end. Stopped.
- Second version follows the JiT code (bottleneck embedding 128, RMS norm, normalised queries and keys, SwiGLU,
  zero-started adaptive norm, noise levels from sigmoid(N(−0.8, 0.8)), clamp 0.05) with rotary position in every
  layer: row and column inside a section, place along the leg across sections. 45M parameters.
- Speed [measured]: L4, batch 16 windows of 8 sections, 1.7 steps a second, 10 GB; about 2.7 units an hour. T4:
  1.4 steps a second at batch 4, about 2.2 units an hour. 8-pixel patches at batch 4 do not fit a T4.

### 12.3 What Atlas says about position, and what we take [literature, read 2026-12-16]

Atlas (arXiv 2612.12474) generates in the latents of a frozen FLUX.2 autoencoder; it gives no reason and never
tests pixels. Its reasons for rotary encoding: position, time and camera enter only as relations between two
tokens, so one network runs at any resolution; and position fed as an input (ray maps) makes the model learn the
geometry from data and breaks outside the training range. Its relative camera encoding wins its ablation (0.391
against 0.463–0.470 for ray maps). On forcing it reports: joint denoising 0.280, clean context 0.311, per-frame
noise where noisy frames see each other 0.319.

**[user, 2026-12-16]** asked whether rotary is enough for us, since ours is not a camera trace but the middle line
of the body plus the scans at arm and shoulder joints. **[proposal, accepted by the user]** It is not: one number
along a line cannot express a tilt at a joint, a twist in the forearm, or a branch at the shoulder or hand. Each
section is a plane with a pose (centre and orientation). The pose of one section seen from another carries all
of these, and is the degrees-of-freedom scan of section 11 written as an encoding.

**Built (`m3_model.pose_mix`).** In the across-section attention, 24 of the 64 channels of each head are six groups
of four; keys are multiplied by the section's 4×4 pose and queries by its inverse transpose, so their product
holds only the relative pose. Distances are divided by 2, 1 and ½ picture widths (two groups each). The other 40
channels keep the rotary place along the leg. Poses are taken relative to the window's first section before use.
Checks: a rigid move of the whole window changes the output by 7e-7; a 20° knee reads as a 22° tilt across its
fan; left and right legs give proper (not mirrored) relative poses.

**Open.** How Atlas scales distance against angle was not read closely; our units are tied to the picture size.
Rows and columns are counted in pixels although thigh and lower-leg sections have different pixel sizes.

**Test running.** Same scans, 6,000 steps each, with and without the pose groups (`s2_ab_plain`, `s2_ab_pose`),
judged by held-out loss per kind of section (hip, thigh, knee, lower leg) and by pictures.

### 12.4 Her legs [built]

`her_prep.py` fills her closed skin as a volume, takes her fitted bone segments as labels and runs the same section
maker; `m3_her_job.py` generates; `her_back.py` carries the sections back to her standing pose. Her knees are
straight (−1° to −3°) where the scans have 11–44°. First result from the 6,400-step model: a bone column from hip
to ankle inside her outline, blocky, not yet anatomy.

## 13. Lengthwise cuts first, and the blur question (2026-12-16/17)

### 13.1 View model [built, measured]

The plain-against-pose test of 12.3 was stopped unfinished: the design below replaced it.

Cross-sections and seven lengthwise guide cuts per leg (thigh front/side, lower leg front/side, knee front/side,
hip front) are the same object: a picture, a 4×4 pose and two pixel sizes. Each block attends within a view
(2D rotary) and then across all patches of all views (3D rotary on patch centres in millimetres, plus the relative
pose groups). 45.1M parameters. Generation: the guides jointly first, then key cross-sections with the guides as
clean context, then the sections between. Code: `m3v_data.py`, `m3v_model.py`, `m3v_gen.py`, `m3v_train_job.py`.

Run `v_leg`: 554 scans, 1,044 training legs, 56 held-out legs, batch 16, 0.65 steps/s on an L4 (19.3 GB).

| step | hip cross / along | thigh | knee | lower leg | thigh bone pieces (real 1) |
|---|---|---|---|---|---|
| 2,000 | .0191 / .0280 | .0132 / .0166 | .0053 / .0111 | .0081 / .0114 | 2 |
| 6,000 | .0139 / .0232 | .0101 / .0126 | .0037 / .0081 | .0060 / .0082 | 2 |
| 9,000 | .0130 / .0224 | .0095 / .0122 | .0034 / .0078 | .0056 / .0081 | 1 |
| 12,000 | .0125 / .0235 | .0091 / .0133 | .0032 / .0084 | .0054 / .0088 | 1 |

Cross-sections still improve at 12,000; the lengthwise cuts get slightly worse after 9,000, the first sign of
memorising 1,044 legs. Pictures: lengthwise cuts of a held-out leg are close to the real ones (femur, tibia,
fibula, knee, hip socket); cross-sections follow them. Lines between muscles are absent at 6,000 and start to
appear at 12,000. Her legs at 6,000: bones continuous from hip to ankle on both sides, with jitter from section to
section; the knee fan is not carried back to her pose yet.

Known weak points: the 3D rotary depends on which view is the reference; the sheet's first held-out person (0002)
is a partial scan ending mid-thigh.

### 13.2 Why it is blurry [literature and own checks]

- Source resolution is not the limit: scan headers give 0.86–0.98 mm in plane and 2.5 mm slices. More picture
  pixels add nothing. The limit is the model's 16 mm patch and the amount of training.
- Training amount: 6,000 steps × 16 is about 96k samples; the shortest JiT schedule is about 256M. Flow models
  learn coarse shape first and fine lines last.
- PixelGen (2602.02493) calls JiT blurry at 200k steps and adds a perceptual loss; DeCo (2511.19365) adds a
  frequency-weighted loss and a small per-pixel decoder; PixelDiT (2511.20645) uses pixel-level blocks.
- Our EMA has a warm-up and our tone map keeps soft-tissue contrast, so neither explains the blur.

### 13.3 Per-pixel detail head and border loss [tested, dropped]

`Detail` in `m3v_model.py`: three per-pixel blocks (width 32) on the noisy picture, modulated by the trunk's patch
features, added to the patch prediction (+0.2M parameters). Border loss: the same loss on the differences of the
error between neighbouring pixels. Run `v_detail`, both together, batch 8 (batch 16 and 12 ran out of memory),
12,000 steps, 0.79 steps/s: 1.6 times slower per picture than the plain model.

Result at equal pictures seen (detail 12,000 × 8 against plain 6,000 × 16), same held-out person: the detail model
is muddier, with no lines between muscles; at half-way it was blotchy and the bone ring ragged. The plain model
trained twice as long is the sharpest of the three. The two changes were not separated and the batch size differs,
so this does not say which one hurts; it says the pair is not a short cut. Decision: keep the plain model; spend
the compute on more training and more scans (1,588 are cut and stored, 554 are used).

Note: the `v_detail` folder in storage also holds pictures copied from `v_leg` (steps 2,000, 4,000, 9,000 and
12,000 uploaded in the commit "v_detail step 1472", the last later overwritten by its own); its own files are those of steps 6,000 and 12,000, `last.pt` and `log.json`.
