# Plan: one body model that includes MARROW-1.2's heads (2026-12-05, for review)

**Goal.** The real body generator trains once, on codes that already contain the head at MARROW-1.2's level: eyes,
teeth, chewing muscles, tongue, the cleaned airway, mandible, skull, brain. After this, the body model replaces
MARROW-1.2 for game compartments. MARROW-1.2 is still the comparison for the head.

**Why before the real generator.** The generator learns the autoencoder's codes. The full body autoencoder (T2) has no
eye label and none of the head compartments' finer labels. Adding them later means a new autoencoder, which means new
codes, so any generator trained on T2's codes would have to be trained again.

**What is not affected.** The generator scaling test (G3) finishes as it is. It chooses model size and steps, and 151
heads on top of 1,074 body scans should not move that choice much.

## What we have (checked 2026-12-05)

| | Body data (`body_cache_v1`) | MARROW-1.2 heads |
|---|---|---|
| Scans | 1,226 TotalSegmentator CTs (train 1,080 / val 57 / test 89); 60 held out as D5 | 151: TotalSegmentator 61, HaN-Seg 42, PDDCA 48 |
| Head labels | brain, skull, cervical vertebrae, trachea where the scan reaches the head; **no eyes**, no teeth, chewing muscles or tongue as MARROW has them | 14 compartments from named labels (TotalSegmentator head tasks + HaN-Seg/PDDCA masks), airway cleaned (`game.clean_air`) |
| Grid | 2 mm voxels; tokens of 8 mm codes | 1 mm head frame, 16 mm tokens |
| Skeleton frame | 11 bone segments, `head` and `neck` included | own head frame |
| Licence | CC BY 4.0 | TotalSegmentator CC BY 4.0, PDDCA CC BY 3.0, **HaN-Seg CC BY-ND (private only)** |

Plan v8 (D3) already meant the label tree to hold "labels_v3 plus the 151 heads' names (one tree for head and body)";
the tree that was built (`label_tree_v3`, 279 labels) used the body labels only. This plan does what D3 said.

## Steps

**U1. Split check (no GPU, minutes).** The 61 TotalSegmentator heads are body scans too. List which of MARROW's test
heads (the 15 release heads + 5 PDDCA) are body scans, and where they sit in the body splits. Any that are in body
training are moved to D5 (`heldout_body_v2.json`) so the head scores stay comparable with MARROW-1.2. Report how many
T2 / G3 trained on (they are then slightly optimistic on those heads; noted, not re-run).

**U2. Head labels into the body labels (HF CPU, ~30-60 min).**
- *The 61 TotalSegmentator heads:* no new scan. Their head-task labels (eyes, teeth, chewing muscles, tongue, glands
  and cavities) are added to their `labels_v3` maps under the existing merge rule: a finer name inside a body label
  splits it; a conflict becomes unknown. This becomes `labels_v4`.
- *HaN-Seg 42 and PDDCA 48:* new head-only scans, resampled 1 → 2 mm onto the body grid, with their named labels. Outside
  the scan is unknown (as for every partial scan). Their bone segments (head, neck) come from the same frame code as the
  body (`body_frames.py`) on their skull and cervical vertebrae; source id = their dataset.
- `game.clean_air` applied to every scan's airway (body scans too, since lung tops and ear folds are the same issue).
- Mirroring: the head stage used mirrored copies of every train head. Here mirroring is done only for head-only scans,
  only if U4 shows a left/right gap (the body has asymmetric organs; no blanket flipping).

**U3. One label tree and cache v2 (HF CPU, ~30 min).** `label_tree.py` on `labels_v4` plus the head scans' names
(it places every name by data, as before), then `body_cache_job.py` → `body_cache_v2`. The 14 MARROW compartments and
the body compartments are both cuts of this one tree, so the head is scored in MARROW's own terms.

**U4. Autoencoder T2h (Colab).** Two routes; the cheaper is tried first:
- *a. Fine-tune T2* with the new classes added to its output (old classes keep their weights), on all body + head
  scans, about 10k steps (~1-1.5 h A100, ~8-10 units).
- *b. From scratch*, T2's recipe, 50k steps (~4.7 h A100, ~25-35 units), only if a fails the gate.

**Gate (both must hold):**
- each head compartment at least at MARROW's autoencoder scores (MARROW-VAE-S1.1-t16 on the same test heads: brain
  0.99, tongue 0.93, skull 0.89, mandible 0.89, eyes 0.88, airway 0.69, fat layer 0.69, other bone 0.41; teeth checked
  by Dice and volume ratio, since the 2 mm grid loses detail below 2 mm);
- no body structure lower than T2 on the 57 validation scans (T2: Dice 0.945, thin 0.874), checked per structure.

**U5. Generator, real run.** Codes of all scans with T2h; the generator at the size and step count G3/G4 pick. Its
evaluation gains a `head` region (scored per head compartment against MARROW-1.2 on the same 20 test heads) next to
thorax, lumbar, pelvis, femur. Cost table before launch (rule: ask before big jobs).

## Open decisions for you

1. **HaN-Seg in public weights.** Its licence is no-derivatives. The rule so far keeps ND data out of public weights.
   The run can carry the source id, so a public variant without HaN-Seg costs one more generator run, or we keep HaN-Seg
   out of the body model from the start (losing 42 of 151 heads; PDDCA and TotalSegmentator remain).
2. **2 mm head detail.** Teeth and eyelids are finer than 2 mm. Fine for game compartments (as plan v8 said); a head
   detail stage at 1 mm stays possible later.

## Cost and time

| Step | Where | Time | Cost |
|---|---|---|---|
| U1 split check | local | minutes | none |
| U2 labels | HF CPU | ~30-60 min | under $1 |
| U3 tree + cache v2 | HF CPU | ~30 min | under $1 |
| U4a autoencoder fine-tune | Colab A100 (L4 fine) | ~1-1.5 h | ~8-10 units |
| U4b scratch, only if a fails | Colab A100 | ~4.7 h | ~25-35 units |
| U5 generator | after G4 | set by G4 | own cost table |

Code to write: the label addition for U2 (reuses `musclemap_merge.py`'s rule and the head repo's label loaders),
head-only scans in `body_cache_job.py`, the class-extension load in `body_ae.py`, a head region in the generator's
evaluation. About 300-400 lines.
