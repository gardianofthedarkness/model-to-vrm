# model-to-vrm

Turn rough AI-generated 3D models of one character into a **fully parted, rigged, physics-driven figure** (VRM and
baked motion), with agents doing the judging that hand rules cannot.

## Latest research: MARROW 3.0 leg CT view model

Instead of filling the whole body as one 3D token grid (the [v9 3D-token line](docs/interior-model-plan-v9.md)), **MARROW 3.0** treats CT generation like Atlas-style view synthesis along the body's middle lines: it cuts grey-value 2D views relative to bone frames and generates **7 lengthwise guide cuts first**, then **cross-sections conditioned on those guides**, using a pixel-space JiT flow-matching transformer (`45.1M` params) with 3D RoPE patch centers and relative 4×4 `pose_mix` encoding.

![MARROW 3.0 leg view model output on the fictional elf character](docs/img/marrow3_elf_leg.png)

*Generated from our fictional elf character's closed shell outline alone (no real CT scan or patient render is included in this repository). Source output: `m3_runs/v_leg/gen_012000/her_elf0_left.npz` (`v_leg`, 12,000 steps; display window `[-160, +240]` HU). Notice the continuous femur, patella, knee condyles, tibia/fibula, and hip socket across both the lengthwise guides and the cross-sections.*

- **Design notes & results:** [docs/marrow-3.0.md](docs/marrow-3.0.md)
- **Code (`research/marrow3/`):**
  - [leg_chain.py](research/marrow3/leg_chain.py) — bone-frame landmarks, 4 mm watershed isolation, thigh/lower-leg stacks (`2.5 mm` step) and hip/knee cubes
  - [m3v_data.py](research/marrow3/m3v_data.py) — unified `View` format (cross-sections + 7 lengthwise guides, joint tilt jitter, relative poses)
  - [m3v_model.py](research/marrow3/m3v_model.py) — view model (`3D RoPE` + relative 4×4 `pose_mix` from [m3_model.py](research/marrow3/m3_model.py)), plus optional `Detail`/`edge` experiments
  - [m3v_gen.py](research/marrow3/m3v_gen.py) — guides-first, then recursive key-first cross-section generation
  - [m3v_train_job.py](research/marrow3/m3v_train_job.py), [m3v_her_job.py](research/marrow3/m3v_her_job.py), [m3v_show.py](research/marrow3/m3v_show.py) — training, inference, and sheet rendering
  - [her_prep.py](research/marrow3/her_prep.py), [her_back.py](research/marrow3/her_back.py) — character shell preparation and warping generated stacks back to standing pose
- **Leg experiment (`v_leg`, 554 ENHANCE.PET scans / 1,044 train legs / 56 held-out legs, batch 16 on L4):**

  | Step | Hip (cross / along) | Thigh | Knee | Lower leg | Thigh bone pieces (real = 1) |
  |---|---|---|---|---|---|
  | 2,000 | .0191 / .0280 | .0132 / .0166 | .0053 / .0111 | .0081 / .0114 | 2 |
  | 4,000 | .0154 / .0246 | .0110 / .0137 | .0041 / .0087 | .0065 / .0090 | 2 |
  | 6,000 | .0139 / .0232 | .0101 / .0126 | .0037 / .0081 | .0060 / .0082 | 2 |
  | 9,000 | .0130 / .0224 | .0095 / .0122 | .0034 / .0078 | .0056 / .0081 | 1 |
  | 12,000 | .0125 / .0235 | .0091 / .0133 | .0032 / .0084 | .0054 / .0088 | 1 |

- **Weights & outputs (private):** stored on Hugging Face at `gardianofthedarkness/totalsegmentator-ct-v201` under `m3_runs/v_leg/` (`last.pt`, 688.7 MB, `gen_006000/`, `gen_012000/`, `log.json`). Real CT validation sheets stay in private storage only.
- **Current limits:** legs only so far (no arms/torso/hands/feet); `v_leg` used 554 of 1,588 stored leg scans; the `pose_mix` ablation (`s2_ab_plain`/`s2_ab_pose`) was stopped early; the `v_detail` per-pixel detail + edge-loss run was dropped as muddier and slower; `her_back.py` carries back thigh and lower-leg stacks only (not the hip/knee fans yet).

## Current state: bones and muscles inside a generated figure

**Demo:** https://gardianofthedarkness.github.io/model-to-vrm/ (a recording and an interactive 3D viewer).

The part of the plan that works today fits an anatomy atlas inside one textured 3D model: a full skeleton, about 680
muscle and tendon pieces and the nose's cartilages, inside the figure's own surface.

    python model_to_vrm/pipeline.py <model.glb> <out dir> --anatomy

runs every step from the input model to `anatomy_dense/muscle_repair.npz` and `anatomy_dense/result.jpg`, skipping
steps whose outputs exist. It needs one-time atlas data that is not in this repository (the exported Z-Anatomy atlas,
its slice planes, the atlas head, CT tissue-depth statistics; see `docs/anatomy-sources.md`), a local GPU for SAM 3,
and keys for the outside services it calls (a vision LLM for labels, the Jev decision API for boxes, Hugging Face Jobs
for the slice fit). Keys are read from the system credential store, never from files.

What to know before trusting it:

- Only one figure has been run end to end.
- The pipeline still contains numbers set by hand. `docs/hardcoded-numbers.md` lists every one found in an audit, what
  it does and what should replace it.
- Known faults of the current result are listed on the demo page.
- `docs/interior-model-handout.md` is a proposal (not built) for a learned model that predicts the interior on 2D
  slices to guide the optimiser.

## Input

One character, given as one or more 3D models of **the same person in the same clothes**:

- models with a rough texture (for example Tripo / Hunyuan3D output: colours roughly right, blurry, edges smeared);
- models with parts (Tripo's segmented pieces, which often mix things: face skin and hair in one piece);
- a T-pose "twin" (clear structure, sometimes off in proportion) and a model in the original pose (loyal proportions);
- a **description per model**: what it is, and where exactly it is off ("texture smeared at the left cuff",
  "hair and face share one piece", "eyes blurry").
- optionally the original drawing (the truth for colours and parts).

See `examples/rikka/manifest.yaml` for the format.

## Output

- every part independent: skin, hair locks, each garment, buttons, stripes, eyes (eye white, iris, pupil, lashes),
  brows, mouth, each with its own flat colour and material;
- a parts tree (entity matching: all skin one entity, one garment one entity, details hung under what they sit on);
- a skeleton with body, hand, face and eye bones (VRM humanoid plus extra bones);
- physics: tetrahedral flesh, cloth, hair chains, baked offline;
- export to VRM / glTF, and baked motion from text (NVIDIA ARDY).

## Pipeline

| stage | what | how | code |
|---|---|---|---|
| 1 | read the models | parts, texture colours, normals onto one point set | `model_to_vrm/parts/glb_parts.py`, `part_colours.py`, `part_normals.py` |
| 2 | big parts | colour differencing on the zoomed-out model: Lab smoothing over the surface graph, GMM (count by BIC), connected pieces, Otsu size merge | `parts/carve_full.py`, `carve_show.py` |
| 3 | detail parts | SAM 3 text prompts on close-up renders (head, eyes, torso) from several directions; raw masks saved once; votes on the full-detail points; Otsu splits | `parts/views_crops.py`, `eye_crops.py`, `sam3_masks.py`, `masks_vote.py` |
| 4 | combined part list | colour regions for big parts, SAM 3 for every detail part | `parts/merge_full.py` |
| 5 | parts tree | an agent (Pi on DeepSeek, with memory) builds the tree with entity matching and checks it on renders | `agents/parts_tree/` |
| 6 | flat colours, materials | the agent gives each entity one flat colour from measured candidates, material and stiffness | `agents/flat_colours/`, `parts/flat_colours.py` |
| 7 | rig | shape-only fit of the T-pose twin to the posed model; weights carried; hands from range-of-motion data; face and iris bones | `rig/`, `face/` |
| 8 | style correction | non-rigid ICP of the twin onto the original, texture carried back | `style/` |
| 9 | motion | ARDY text-to-motion on the SOMA skeleton, retargeted | `motion/` |
| 10 | physics | fTetWild tets + Newton VBD flesh; cloth and hair chains (to do) | `flesh/` |
| 11 | export | VRM 1.0 / glTF (to do as one step) | |

The longer design notes are in `docs/bottom-up-plan.md`.

## Rules

- No hand-tuned numbers: every split comes from the data (Otsu, BIC, connected pieces) or from an agent's judgement on
  renders.
- Use existing tools first (SAM 3, fTetWild, Newton, ARDY, FLAME...), write our own only for the glue.
- Keys live in Windows Credential Manager (`model_to_vrm/common/vault.py`) and are only passed to child processes.

## Status

Built and tested on one character (Rikka). The scripts still carry that run's absolute paths (`E:\figures\...`); the
next step is a per-character config so every stage reads its paths from the manifest.

## Environments (this machine)

- `E:\splat\.venv` - torch (CUDA), transformers (SAM 3), numpy/scipy/opencv
- `E:\splat\.venv-sim` - NVIDIA Newton (flesh)
- `E:\splat\.venv-ardy` - ARDY
- Blender 5.3 (headless renders), Node + `@mariozechner/pi-coding-agent` (agents)
