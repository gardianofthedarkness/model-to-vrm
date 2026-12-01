---
license: cc-by-nc-4.0
library_name: pytorch
tags:
  - 3d
  - anatomy
  - game-assets
  - physics
  - flow-matching
  - generative
pipeline_tag: other
---

# MARROW-1.1-head

**MARROW-1.1-head generates what is inside a head from the head's outer surface alone.** Given a character's closed head shell, it draws 14 coarse **physics compartments**, such as the skull, jaw, teeth, eyes, brain, chewing muscles, tongue and airway. Each compartment is meant to be one material with one set of attachments in a game or simulation. For example: a rigid skull, a jaw that hinges, soft fat that jiggles, and eyes that stay put.

It is the coarse "game" stage of MARROW, a shell-to-interior model in the [model-to-vrm](https://github.com/gardianofthedarkness/model-to-vrm) project. The finer medical stage comes later.

**What changed since [MARROW-1.0-head](https://huggingface.co/gardianofthedarkness/MARROW-1.0-head):**
- **More data:** 151 CT heads instead of 103, after adding 48 PDDCA heads.
- **Fixed tongue labels:** most HaN-Seg heads had no tongue label before.
- **Left/right mirrored copies:** every training head is also used mirrored, with left and right swapped.
- **Twice the generator training:** 50k steps instead of 25k.

Same architecture and the same inference code, so 1.1 is a drop-in replacement for 1.0.

![Input shell, generated compartments, and the shell half-transparent over them](example/elf_input_vs_output.png)

*Left: the only input, the closed head shell of our elf character, hair and pointed ears included. Middle: what MARROW-1.1-head generates inside it (the skull drawn at 35% so the brain shows). Right: the shell at 28% opacity over the output.*

## Compartments

`outside, fat_layer, skull, mandible, teeth, eyes, brain, chew_left, chew_right, tongue, airway, spine, other_bone, other_soft`

- **chew_*:** masseter, temporalis and both pterygoids on each side.
- **airway:** sinuses, nasal cavity, pharynx, trachea, ear canals and other air.
- **other_bone:** hyoid and small pieces.
- **other_soft:** everything else that is soft tissue.

## How it works

1. **Shell tokens.** The head is cut into 16 mm cells. Each cell that holds body becomes a token. Its features are the signed distance to the skin (pooled 4×4×4) and the share of the cell that has data.
2. **Generator.** A flow-matching transformer (8 layers, width 384) puts the shell tokens and noise tokens in one sequence. It denoises the noise tokens into 8-number codes in 16 Euler steps.
3. **Decoder.** A patch-transformer VAE (16 mm patches, 8 latent channels) decodes the codes into per-voxel compartment probabilities at 1 mm.
4. **Meshes.** Optionally, one smooth surface per compartment is cut where that compartment's probability overtakes all the others. The surfaces are written as a coloured GLB.

**Hair and cloth.** During training the shell was randomly thickened with fake hair or cloth (up to 2.5 L) while the interior stayed the same. The model therefore learned to leave volume outside the skull empty instead of filling it with fat. On the elf, the fat layer is 273 ml (1.0: 406 ml; a model trained without this augmentation: 1976 ml).

The generator is stochastic: different `--seed` values give different, equally plausible interiors.

## Model size

About 57 million parameters in all, 227 MB of float32 weights. The weights are stored in float32 and run in bfloat16 or float16 on a GPU. The same architecture is used in MARROW-1.0, 1.1 and 1.2, so all three are the same size.

| Part | Parameters | File | Used when generating |
|---|---|---|---|
| Generator: flow-matching transformer, 8 layers, width 384 | 14.6 M | `generator.safetensors` (58 MB) | yes, 16 steps |
| VAE patch embedding: 16 mm patch of 14 compartments to width 256 | 14.7 M | `vae.safetensors` (168 MB) | once, for the code of plain shell cells |
| VAE encoder: transformer, 8 layers, width 256 | 6.3 M | `vae.safetensors` | once, as above |
| VAE decoder: transformer, 8 layers, width 256 | 6.3 M | `vae.safetensors` | yes |
| VAE output projection: width 256 to 14 compartments × 16³ voxels, plus a 3³ refining convolution | 14.7 M | `vae.safetensors` | yes |
| **Total** | **56.7 M** | **227 MB** | |

Half of the VAE's weights sit in the two patch projections, which only map a 16 mm patch to or from one token. The transformers themselves hold about 27 M parameters. A whole head runs on a 4 GB GPU (see Quick start).

## Quick start

```bash
pip install torch numpy scipy scikit-image safetensors trimesh fast-simplification
python marrow_head.py example/elf_shell.npz out --glb --max-faces 20000
```

The command writes three files:
- `out/compartments.npz`: `labels` (uint8 compartment ids), `probs` (float16, 14 × X × Y × Z) and `names`.
- `out/volumes.json`: the volume of each compartment in ml.
- `out/compartments.glb`: one named, coloured mesh per compartment in metres, in glTF axes (+Y up, face towards +Z). It also has a `skin_input` node, the input shell at 35% opacity, so input and output can be viewed together in any glTF viewer or engine.

The elf takes about 5 minutes on a GTX 1650 (4 GB) and about 4 minutes on a T4. It also runs on CPU with `--cpu`, more slowly.

## Input format

The input is an `.npz` with `labels`: a uint8 volume at **1 mm** in MARROW's **head frame**.
- **Frame:** the origin is the midpoint of the ears. +x points from the left ear to the right ear, +y towards the midpoint of the eyes, and +z up.
- **Volume:** the example is 228 × 324 × 324 voxels.
- **Values:** `0` = outside the body; `255` = unknown (for example below the neck, where training heads had no data); any other value = inside the body.

The mesh has no real-world scale, so the head must be sized to real millimetres. [`elf_shell.py`](https://github.com/gardianofthedarkness/model-to-vrm/blob/main/research/interior_model/elf_shell.py) builds this volume from a character mesh and body keypoints. It voxelises the mesh with a winding number, places the frame from the ears and eyes, and scales the head to real training heads.

## Example: the elf

`example/` holds our own generated character, an anime-style elf:
- `elf_shell.npz`: the input.
- `elf_out/`: the output, as `compartments.npz`, `volumes.json`, the full-resolution `compartments.glb` and the 20k-face-per-part `compartments_game.glb`.
- `elf_slices.png`: three slices through the eyes.
- `elf_input_vs_output.png`: the picture above, rendered from `compartments_game.glb` with [`render_demo.py`](render_demo.py) in Blender.

Drop `compartments_game.glb` into any glTF viewer (for example https://gltf-viewer.donmccurdy.com) to turn it around. The half-transparent `skin_input` node shows the shell over the compartments.

![Elf slices](example/elf_slices.png)

## Scores

The scores are on 20 held-out real CT heads: the 15 test heads of MARROW-1.0 plus 5 PDDCA test heads. Overlap is the median Dice score, where 1.0 is perfect. The volume ratio is the predicted volume divided by the true volume. MARROW-1.0's overlap on the same 20 heads is in the last column.

| Compartment | Overlap | Volume ratio | MARROW-1.0 overlap |
|---|---|---|---|
| brain | 0.95 | 1.00 | 0.94 |
| eyes | 0.84 | 1.22 | 0.79 |
| tongue | 0.83 | 1.10 | 0.77* |
| skull | 0.78 | 1.05 | 0.75 |
| chew_left / chew_right | 0.77 / 0.74 | 1.18 / 1.28 | 0.75 / 0.73 |
| mandible | 0.76 | 1.18 | 0.74 |
| other_soft | 0.68 | 0.86 | 0.66 |
| spine | 0.66 | 1.36 | 0.62 |
| airway | 0.62 | 1.40 | 0.62 |
| fat_layer | 0.61 | 1.11 | 0.58 |
| teeth | 0.53 | 1.61 | 0.49 |
| other_bone | 0.16 | 0.89 | 0.12 |

\* MARROW-1.0's tongue is scored against the old, incomplete tongue labels.

How the gains split between the two sets of test heads:
- **The 15 MARROW-1.0 test heads:** about a tie with 1.0. Skull, teeth, eyes and spine are better. Airway is worse (0.59 vs 0.62), and so is chew_right (0.74 vs 0.77).
- **The 5 PDDCA heads (radiotherapy scans, neck extended):** much better than 1.0. Mandible 0.70 (1.0: 0.60, at 1.27× instead of 1.68× the true volume), airway 0.76 (0.38), other_bone 0.35 (0.09), fat layer 0.64 (0.47).

**Jaw (mandible):**
- **Surface error:** median 1.3 mm; 90% of the surface is within 3.3 mm. The centre is off by 2.8 mm on average.
- **Shape:** one piece in 19 of 20 heads.

## Limits

- **Stray air near the surface.** The training labels counted all plain air as airway, including the tops of the lungs (in scans that reach the shoulders) and the air in the folds of the outer ear. 1.1 learned some of it. On the elf, about 25–40 ml of small `airway` pieces appear beside the ears and in the hair, where 1.0 had almost none. [MARROW-1.2-head](https://huggingface.co/gardianofthedarkness/MARROW-1.2-head) is retrained with that air removed. With 1.1, drop small `airway` pieces that do not touch the main airway if they matter for your use.
- **Coarse by design.** Expect about 1–3 mm median surface error, and more for thin parts. Teeth come out about 1.6× their true volume, and `other_bone` is unreliable.
- **Left/right imbalance.** chew_right scores about 0.03 below chew_left even with mirrored training copies.
- **Head and upper neck only.**
- **Training range.** Trained on 151 adult CT heads (and their mirror images), mostly from clinical scanning and radiotherapy. Unusual anatomy, children and extreme stylisation (very large eyes, tiny jaws) are outside the training range. On stylised characters the result is a plausible human interior fitted to the shell, not a medical prediction.
- **Not a medical device.** Do not use it for diagnosis or treatment.

## Training data and licence

The weights are released under **CC BY-NC 4.0, for non-commercial use only**, because of the terms of the training data:

- **[TotalSegmentator CT dataset v2.0.1](https://zenodo.org/records/10047292)** (CC BY 4.0): 61 heads. Their head labels (craniofacial structures, head muscles, head glands and cavities) were produced with TotalSegmentator's licensed head models, whose outputs are for non-commercial use.
- **[HaN-Seg](https://zenodo.org/records/7442914)** (CC BY-ND 4.0): 42 heads. Its licence forbids distributing adapted material, and whether trained weights count as adapted material is legally unsettled. If you need certainty, do not use these weights.
- **PDDCA** ([Public Domain Database for Computational Anatomy](https://www.imagenglab.com/newsite/pddca/) v1.4.1, from the TCIA Head-Neck Cetuximab collection; CC BY 3.0): 48 heads. Its own expert organ masks, plus TotalSegmentator head labels as above. Citation: Raudaschl et al., *Evaluation of segmentation methods on head and neck CT: Auto-segmentation challenge 2015*, Medical Physics 44(5), 2017.

No scan, label volume or render of any real person is included in this repository. The only example is our own fictional character.

## Citation

```
@misc{marrow2026head,
  title  = {MARROW-1.1-head: shell-conditioned generation of head physics compartments},
  author = {gardianofthedarkness},
  year   = {2026},
  url    = {https://huggingface.co/gardianofthedarkness/MARROW-1.1-head}
}
```

Internal registry code: `MARROW-S1.1-t16h-k50` (VAE 12k steps, generator 50k steps).
