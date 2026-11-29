# Individual muscle sources for CT training data

Research date: 2026-11-29. Goal: get individual muscles (not TotalSegmentator groups) into our ~1,226 adult whole-body CTs at 1.5 mm.

Legend: **[V]** = checked on the primary page or API in this session. **[S]** = from a search snippet or secondary source only. **[?]** = could not confirm.

## Key finding

**MuscleMap whole-body model v1.4** (Stanford / MuscleMap consortium) segments **113 muscles and bones** including every thigh and calf muscle we listed, and is described as working on **MRI and CT**. The weights are on Zenodo under the **MIT licence** (record 21929873, published 2026-08-16) **[V]**. It is the only open model found that splits the thigh and calf into individual muscles and claims CT support. Caveat: it is a **2D** MONAI U-Net (axial slices, 1 mm in-plane, roi 256x256) **[V from the model JSON]**, and **no CT accuracy figures are published** that we could find **[?]**.

## 1. Datasets with labels of individual muscles

| Dataset | Modality | Subjects | Individual muscles | Voxel / format | Licence | Access |
|---|---|---|---|---|---|---|
| **VHP lower-extremity geometry** (Andreassen et al., Sci Data 2023, DOI 10.56902/COB.vh.2022.2) | Visible Human cryosection, with **aligned CT** in the Slicer package | 2 (VH male + female) | 38 per side, pelvis to ankle: add. brevis/longus/magnus, biceps femoris long/short, EDL, EHL, FDL, FHL, gastroc lat/med, glut max/med/min, gracilis, iliacus, gemelli, obturators, pectineus, peroneus longus, piriformis, plantaris, popliteus, psoas major, quadratus femoris, rectus femoris, sartorius, semimembranosus, semitendinosus, soleus, TFL, tib. ant/post, vastus int/lat/med **[V]** | Label maps (MHD/TIFF/.mat), Slicer NRRD + aligned scans, STL. Label voxel size not on the page **[?]** | **CC BY 4.0** **[V]** | Open download, digitalcommons.du.edu/visiblehuman/2 (~3-4 GB zips) |
| **Sheffield older women** (Montefiori et al., PLoS ONE 2020), figshare 9934055 | MRI (lower limb) | 11 | Lower-limb muscles as **STL** (the paper's set; the companion record lists 37 names) **[V]** | STL meshes + centrelines, not voxel masks | **CC BY-NC 4.0** **[V]** | Open, figshare/ORDA (488 MB muscles) |
| **Sheffield augmented** (Henson et al.), figshare 20440203 | Synthetic (registration-augmented) MRI labels | 15+ augmented volumes | 37 lower-limb muscles, same list as VHP plus peroneus brevis; 23 are "repeatably segmentable" **[V]** | DICOM seg | **CC0** **[V]** | Open |
| **MyoSegmenTUM thigh** (Schlaeger 2018) | Dixon MRI | 15 healthy + 4 NMD | **Groups only**: quadriceps, sartorius, gracilis, hamstrings **[S]** | 3.2x2x4 mm | Paper CC BY; data licence not shown **[?]** | OSF osf.io/svwa7 (view-only link) |
| **Osaka THA set** (Hiasa/Otake/Sato) | CT, hip and thigh | 20 full + 18 partial (TCIA) | 19 hip/thigh muscles + pelvis, femur, sacrum **[S]** | ? | **[?]**: the TIB record (DOI 10.57702/t19nr0qf) returned 404; no public release found | Ask the authors |
| **Mendeley "Individual Thigh Muscle Segmentation"** (ycc22ktys6, 2025) | not stated | not stated | not stated | ? | CC BY 4.0 **[V]** | Open, but the page gives no content details, so it needs checking by hand |
| **Ni et al. 2019 (35 lower-limb muscles)** / **Springbok 71-muscle whole body** (Riem et al., bioRxiv 2025) | MRI | 64 / 48 | 35 / 71 | — | **Proprietary** (Springbok Analytics); bioRxiv "no reuse" **[V]** | Not available |
| **Kemnitz OAI thigh** | MRI, single mid-thigh slice | 113-250 thighs | quadriceps heads, hamstrings, adductors, sartorius **[S]** | 2D | No release found **[?]** | — |
| VOXEL-MAN segmented VH torso (Zenodo 15882019) | VH male | 1 | Muscles mostly one "unclassified muscle" label; a few abdominal muscles **[S]** | 1 mm | CC BY 4.0 on Zenodo **[S]** | Open |
| CADS (22,022 CTs, 167 structures) | CT | 22k | Only the gluteals, deep back, iliopsoas, psoas, rectus abdominis **[V labelmap]** | — | Per-source licences, gated HF | No new limb muscles |
| VIBESegmentator / TotalVibeSegmentator | MRI (also runs on CT) | NAKO/UKBB | gluteals, autochthon, iliopsoas + generic "muscle" **[V]** | 1.41 mm | Code Apache-2.0 | No new limb muscles |
| MRSegmentator, SAROS, AbdomenAtlas | CT/MRI | — | None beyond what we have (from prior knowledge, not re-checked this session) | — | — | Not useful |

Upper limb: **no open dataset with biceps / brachialis / individual forearm muscles found.** The MuscleMap forearm model only labels flexor and extensor **compartments** **[V]**. The forearm papers found (Fundaun et al. 2025, TU Delft thesis, a cadaveric 7T forearm) had no confirmed label release.

## 2. Pretrained open models

| Model | Individual muscles | Modality | Licence | Notes |
|---|---|---|---|---|
| **MuscleMap whole-body v1.4** (Zenodo 21929873, `mm_segment`) | Neck: levator scapulae, semispinalis cerv.+multifidus, semispinalis capitis, splenius capitis, SCM, longus colli, trapezius. Shoulder: supraspinatus, subscapularis, infraspinatus, deltoid. Thorax: rhomboid. Abdomen/back: multifidus, erector spinae, psoas major, quadratus lumborum, latissimus dorsi. Hip: glut min/med/max, **TFL**, iliacus, piriformis, pectineus, obturator int/ext, gemelli+quadratus femoris. **Thigh: vastus lat/int/med, rectus femoris, sartorius, gracilis, semimembranosus, semitendinosus, biceps femoris long/short, adductor magnus/longus/brevis.** **Leg: tib. ant, tib. post, peroneus longus, soleus, gastroc med/lat, FHL, EDL, FDL, popliteus, plantaris.** Plus bones. **[V]** | Trained on T1w, T2w, Dixon, STIR, DWI, T2*, SPIR **and CT** **[V]** | Code MIT **[V]**; weights **MIT** **[V]** | 2D UNet, 1 mm in-plane. Arm, forearm, abdominal wall, pelvic floor are "being added" **[V]**. CT accuracy not published **[?]** |
| MuscleMap regional legacy models (thigh, leg, pelvis, abdomen, forearm) | earlier subsets; forearm = compartments | MRI + CT | thigh/abdomen/forearm MIT; **leg and pelvis CC BY 4.0** **[V]** | Superseded by whole-body |
| TotalSegmentator `thigh_shoulder_muscles` (what we have) | groups | CT / MR | non-commercial licence | No calf or forearm task exists **[V]** |
| bartbols/nnUNet_MRI_leg_muscles | 16 calf labels: gastroc lat/med, soleus, plantaris, tib. ant/post, EDL+EHL+peroneus tertius, peroneus brevis/longus, popliteus, FDL/FHL + bones **[V]** | mDixon MRI, **children** (197 TD + 78 CP) | **CC BY-NC 4.0** **[V]** | MRI-only and paediatric, so a poor fit for adult CT |
| Dafne (dafne.network) | 12 thigh + leg muscles (MRI) **[S]** | MRI | Software GPL-3.0 **[V]**; model terms unclear **[?]** | Client-server federated; weights not shipped as files |
| Soufi/Otake Bayesian U-Net, 19 hip/thigh muscles, CT | 19 | CT | No public weights found **[S]** | — |
| LegSegNet (Duke, 2026) | **none** (one skeletal-muscle class) **[V]** | CT | not stated | Not useful |

## 3. Splitting group masks into individual muscles with an atlas

Published accuracy:
- **Hierarchical multi-atlas on CT** (Yokota et al., IJCARS 2018; 19 hip/thigh muscles, 20 CTs): bones and body first, then muscle tissue, then individual muscles. Mean Dice ~**0.845 ± 0.031**, ASD 1.56 mm, as cited by the same group's later Bayesian U-Net paper (arXiv 1907.08915) **[S]**. Their CNN beat it. No code found.
- **Single/multi-atlas deformable registration on MRI** (Henson, Mazzà, Dall'Ara, PLoS ONE 2023; 23 lower-limb muscles): mean Dice **0.72** (single) / **0.73** (multi-atlas), using ShIRT **[S]**. Their atlas data is the Sheffield figshare above.
- Multi-atlas thigh **groups** on Dixon MRI: Dice ~0.80 **[S]**.

Code: no ready-made "group-mask-constrained atlas subdivision" tool found. Practical building blocks (standard, open): ANTs SyN / `greedy` / `deedsBCV` multi-channel registration, where the channels are TotalSegmentator group masks and bone distance maps plus CT intensity, then majority-vote or STAPLE label fusion inside each group mask. This matches the existing-solutions-first rule: only the glue code is new.

Atlas sources:
- **VHP lower extremity** (CC BY 4.0, 2 subjects, aligned CT): best atlas for pelvis to ankle, because it comes with CT.
- **Sheffield 11 women** (CC BY-NC, MRI STL): adds variability, but the meshes must be voxelised.
- **BodyParts3D**: current licence is **CC BY 4.0** (DBCLS page updated 2025-02-27) **[V]**. Older releases and OBJ headers say CC BY-SA 2.1 JP. It is a single "standard" body with individual muscles everywhere, including arm, forearm and trunk.
- **Z-Anatomy** (derived from BodyParts3D, with more editing): **CC BY-SA 4.0** **[S, repo README]**. ShareAlike may apply to labels derived from it, so prefer the BodyParts3D originals where possible.
- Zygote: commercial licence, not open. OpenSim: muscles are line-of-action paths with bone meshes only, so it has no volumes (from prior knowledge).

## 4. Ranking for us (adult whole-body CT, 1.5 mm, Colab L4/A100)

1. **Run MuscleMap v1.4 on all 1,226 CTs, then check and clip it with TotalSegmentator groups.** Resample to 1 mm axial, run `mm_segment` (2D, so it runs fast on an L4). Reassign each voxel only inside the matching TS group mask, and use per-case agreement (e.g. union of the MuscleMap quadriceps heads vs TS quadriceps_femoris Dice) as a quality gate. Covers thigh, calf, hip and neck/shoulder/back. Licence: MIT. **Main risk:** CT accuracy is unpublished, and a 2D model may give slice-to-slice jitter and wrong head boundaries (vastus intermedius/medialis, adductor brevis). Before scaling, gate it on the VHP CT, which has ground truth.
2. **Multi-atlas transfer inside group masks** for the same lower-limb muscles, used as a second opinion and fallback. Atlases: VHP male/female (CC BY 4.0) plus the Sheffield subjects (CC BY-NC). Expected Dice ~0.75-0.85, based on the published 0.73 (MRI) and 0.845 (CT hierarchical) **[S]**. **Main risk:** few atlases (2 with CT) and no visible fascia between heads in CT, so boundaries follow the atlas, not the subject. Registration of 1,226 cases is CPU-heavy (hours per case for multi-atlas SyN) unless a learned registration (e.g. VoxelMorph-style, trained on our cases) is used.
3. **BodyParts3D atlas for regions with no data:** biceps brachii, brachialis, forearm flexors/extensors, transversus abdominis, diaphragm. Voxelise the meshes and register them with TS bone and group masks as constraints (humerus, radius/ulna, triceps, deltoid, abdominal_muscles). Licence: CC BY 4.0 (current). **Main risk:** one stylised subject in one pose, so accuracy is unknown and probably low. Arms in whole-body CT are often at the sides or cropped, and forearm compartments are small at 1.5 mm.
4. **Distil into our own 3D nnU-Net** trained on the fused pseudo-labels from 1+2 (+3), with a group-consistency loss against the TS masks. This fixes the 2D jitter and gives one CT-native model. **Main risk:** it copies the teachers' systematic errors, so it needs the VHP ground truth and a few hand-checked cases for evaluation.
5. **Ask for closed data:** the Osaka 19-muscle hip/thigh CT set (Otake/Sato) or Springbok's 71-muscle MRI. These would give real CT ground truth. **Main risk:** a data agreement is needed or it may be refused. Springbok is commercial.

Licence summary for what we would ship: MuscleMap weights MIT; VHP CC BY 4.0; BodyParts3D CC BY 4.0; Sheffield CC BY-NC 4.0 (fine for a non-commercial project); Z-Anatomy CC BY-SA 4.0 (ShareAlike, so avoid if possible); TotalSegmentator thigh_shoulder licence non-commercial; Bols calf model CC BY-NC 4.0.

## Sources
- MuscleMap repo (README, label list, MIT): https://github.com/MuscleMap/MuscleMap
- MuscleMap whole-body weights v1.4 (MIT): https://zenodo.org/records/21929873 ; forearm https://zenodo.org/records/19633115 ; leg (CC BY) https://zenodo.org/records/19633057
- MuscleMap docs: https://musclemap.github.io/MuscleMap/muscle-segmentation ; consortium paper https://doi.org/10.3390/jimaging10110262 ; Slicer post https://discourse.slicer.org/t/new-extension-musclemap-automated-whole-body-muscle-segmentation/47364
- VHP lower extremity: https://digitalcommons.du.edu/visiblehuman/2 (paper doi 10.1038/s41597-022-01905-2)
- Sheffield: https://orda.shef.ac.uk/articles/dataset/Data_for_paper_MRI-based_anatomical_characterisation_of_lower-limb_muscles_in_older_women_/9934055/5 ; https://orda.shef.ac.uk/articles/dataset/Augmented_images_associated_segmentations/20440203 ; Henson 2023 https://doi.org/10.1371/journal.pone.0273446
- MyoSegmenTUM: https://osf.io/svwa7/ ; https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5991744/
- Osaka: https://arxiv.org/abs/1907.08915 ; Yokota 2018 https://doi.org/10.1007/s11548-018-1758-y ; https://arxiv.org/abs/2409.02770
- Mendeley thigh set: https://data.mendeley.com/datasets/ycc22ktys6/1
- TotalSegmentator: https://github.com/wasserth/TotalSegmentator ; VIBESeg: https://github.com/robert-graf/TotalVibeSegmentator ; CADS labelmap: https://github.com/murong-xu/CADS
- Bols calf nnU-Net: https://github.com/bartbols/nnUNet_MRI_leg_muscles ; Dafne: https://github.com/dafne-imaging/dafne
- Springbok 71 muscles: https://www.biorxiv.org/content/10.1101/2025.04.01.646599v1 ; Ni 2019 doi 10.1117/1.JMI.6.4.044009
- LegSegNet: https://arxiv.org/abs/2605.30829
- BodyParts3D licence: https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html ; Z-Anatomy: https://github.com/Z-Anatomy/The-blend
- VOXEL-MAN VH torso: https://zenodo.org/records/15882019
