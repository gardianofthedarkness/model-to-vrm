# Full-body training data census for MARROW (checked 2026-11-28)

Purpose: training data for the MARROW full-body stage (neck, chest, belly, pelvis/hips, limbs). The model predicts coarse physics compartments from the outer skin shell.
Target compartments: rigid bone per segment, lungs/air, heart and mediastinum mass, viscera mass, major muscle groups per side, breast fat, subcutaneous fat layer, other soft tissue.
Hard requirement: intact skin in the field of view (FOV). Partial or regional sets are welcome, because the design rule says they must all be addable.

This note extends and corrects `docs/limb-data-research.md` (2026-11-23). Entries already covered there (NMDID, Visible Human, Visible Korean, ICRP 110, XCAT, UK Biobank, NAKO, SimTK carpal) are not repeated unless something new was found.
Read-only research: nothing was downloaded, no account was registered, and no terms were accepted. The only file fetched was the open arXiv PDF of the TotalSegmentator paper, which was read for its figures.
**[UNVERIFIED]** marks a claim I could not confirm from a primary source.

---

## 0. Corrections and resolutions to `limb-data-research.md`

| Earlier item | Status now |
|---|---|
| VSDFullBody subject count [UNVERIFIED] | **Partly resolved.** The Zenodo record has 109 archives: 001–042, Phantom001 and z001–z066. Four of them (024, z014, z052, z059) are about 143 bytes, so they are empty. That leaves at most about 104 real CTs before duplicates, and the uploader warns that duplicates exist. The exact unique count is still **[UNVERIFIED]** (see `VSD_Comments.xlsx`). |
| VSDFullBody arms and hands in FOV [UNVERIFIED] | **Partly resolved.** Fischer et al. (Sci Data 2023) flag individual subjects with "Right phalanges are cut off" (z061) and "Metacarpals are cut off and phalanges are missing" (z066). Cut-off hands are logged as exceptions, which implies the hands are normally in the FOV, with arms along the body as is usual for post-mortem CT. Arm position per scan is **[UNVERIFIED]**. |
| VSD ages | The 20 complete subjects in the derived set are aged 19–95 (mean 52 ± 21). No minors appear in that subset. The full VSD age range is **[UNVERIFIED]**. |
| SAROS licence per collection (the TCIA page returned 404) | **Resolved** from the TCIA analysis-result page (§2.2). |
| SAROS ages [UNVERIFIED] | Still not reported in the paper. Only sex is given: 438 of the 882 patients are female. |
| TotalSegmentator MRI structures | 616 images with the 50 "total" structures only. The Zenodo record says it "does not contain the structures of other TotalSegmentator MRI subtasks", so it has **no tissue_types (fat/muscle) labels**. The earlier v1 record (298 images) states explicitly that subcutaneous_fat, torso_fat and skeletal_muscle are not part of the dataset. Lower-leg coverage is still **[UNVERIFIED]**. |
| `appendicular_bones` training data public? | Not found anywhere. Treat it as **not public**: the model weights exist under the TotalSegmentator non-commercial licence, but the data does not. |
| AMOS (not checked earlier) | Abdomen only, organs only (§2.4). |
| CT-ORG licence | Confirmed **CC BY 3.0** on the current TCIA page. 140 subjects, 16.9 GB. |

---

## 1. Core trunk sets (CT with skin in the FOV)

### 1.1 TotalSegmentator CT v2.0.1 (Zenodo 10047292 / 6802613)
- **Modality and size:** Clinical CT from University Hospital Basel; 1,228 images; one zip of 23.6 GB. **CC BY 4.0.** Open download, no gating.
- **Labels: 117 structures from the "total" task.** These map to our compartments as follows:
  - Bones per segment: humerus, scapula, clavicle, femur, hip, sacrum, every vertebra, ribs 1–12 on each side, sternum, costal cartilages.
  - Lung lobes and trachea.
  - Heart, aorta and great vessels.
  - All abdominal organs, which give the viscera mass.
  - Muscles: gluteus maximus, medius and minimus, autochthon (erector) and iliopsoas, each left and right.
- **What the dataset does not contain:** no skin or body-outline label and no subcutaneous fat or muscle tissue label. No source states that the `body` or `tissue_types` outputs ship in the zip, so assume they do not **[UNVERIFIED]**. Those classes come from separate models (§1.2).
- **meta.csv:** semicolon-separated. Its columns are `image_id; age; gender; institute; study_type; split; manufacturer; scanner_model; kvp; pathology; pathology_location`, confirmed from the loader code in a third-party tutorial; check the header once on download. **There is no body-region column.** `study_type` is the region proxy.
- **Coverage by study type.** The counts below are read off Fig. 2 of the v1 paper (1,204 scans), so each is ±3. The 24 scans added in v2 are not broken down.

  | Group | study_type values (≈ n) | ≈ n | Share |
  |---|---|---|---|
  | Thorax + abdomen + pelvis (full trunk) | thorax-abdomen-pelvis 140; neck-thorax-abdomen-pelvis 113; thorax-abdomen 54; angio thorax-abdomen-pelvis 17; whole body 6 | ~330 | **~27%** |
  | Trunk continuing into the legs | angio neck-thx-abd-pelvis-leg 50; polytrauma 47 (extent varies) | ~97 | ~8% |
  | Abdomen/pelvis only | abdomen-pelvis 82; abdomen 60; pelvis 55; angio abdomen-pelvis 14 | ~210 | ~17% |
  | Thorax/neck only | thorax-neck 79; thorax-chest 39; thorax 14; angio thorax 14; chest 5; heart/aorta/valve/left atrium/coronary ~130 | ~280 | ~23% |
  | Head/neck | angio head 65; neck 65; angio neck 6; head 4; orbita 4; polytrauma head 3 | ~150 | ~12% |
  | Legs | angio pelvis-leg 17; angio abdomen-pelvis-leg 13; upper leg left 11; hip right 4; lower limb left 2 | ~47 | ~4% |
  | Arms (dedicated) | upper limb both 1 | ~1 | <0.1% |
  | Other | spine 41; intervention 40; operation 12 | ~93 | ~8% |

  - In total, about 150 scans (≈12%) reach at least the thigh: all scans with "leg" in the type, plus polytrauma and whole body.
  - Arms appear incidentally. Polytrauma and whole-body scans usually keep the arms in the FOV, while chest/abdomen protocols usually raise the arms above the head, which puts them out of the FOV. The actual distribution is **[UNVERIFIED]**; detect it per scan with the `body_extremities` output.
- **Ages:** The histogram runs from about 10–15 to about 95 years, with most patients between 50 and 85. Each recorded age has ±2 years of random noise added for anonymisation. There is a small bin below 20, so **minors may be present** and must be filtered with `age < 18` in meta.csv. Sex split from the v1 figure: about 500 female and 700 male. Faces are blurred.
- **Pseudo-label outputs of the TotalSegmentator tool** (from the GitHub README):
  - **Open (Apache-2.0):**
    - `body`: body, body_trunc, body_extremities, skin. This gives the shell and a per-scan arms-in-FOV check.
    - `breasts`.
    - `abdominal_muscles`: smaller training set.
    - `trunk_cavities`.
    - The `body_mr` variant covers MRI.
  - **Licence required (free for non-commercial use; commercial use by contacting the author):**
    - `tissue_types`: subcutaneous_fat, torso_fat, skeletal_muscle.
    - `tissue_4_types`: adds intermuscular_fat.
    - `tissue_types_mr`.
    - `thigh_shoulder_muscles` (+_mr): quadriceps, medial and posterior thigh compartments, sartorius, deltoid, supraspinatus, infraspinatus, subscapularis, triceps brachii, and more.
    - `appendicular_bones` (+_mr): patella through hand phalanges. The MR version has no hand bones.
    - `face` and `heartchambers_highres`.
  - **Exception:** `brain_aneurysm` is CC BY-NC 4.0 with no commercial licence available.

### 1.2 SAROS (TCIA analysis result, Koitka et al., Sci Data 2024)
- **Data:** 900 CT series from 882 patients, drawn from 28 TCIA collections in three groups of 300: abdomen, thorax and "whole-body".
  - The whole-body scans are "mostly truncated at the upper legs".
  - Labels are sparse: every 5th axial slice is annotated and the rest is set to ignore.
- **Labels:**
  - **13 body regions:** subcutaneous tissue (skin/cutis included), muscle, abdominal cavity, thoracic cavity, bones, parotid glands, pericardium, breast implant, mediastinum, brain, spinal cord, thyroid glands, submandibular glands.
  - **6 body parts:** torso, head, right leg, left leg, right arm, left arm.
  - This is the only open **human-checked** label set for subcutaneous tissue and muscle covering the whole trunk. Muscle is a single class, with no groups.
- **Licence:** labels and spreadsheet are **CC BY 4.0**, 87 MB. Source images are licensed per group (TCIA page):

  | Source group | Subjects | Size | Licence | Access |
  |---|---|---|---|---|
  | ACRIN-FLT-Breast, ACRIN-NSCLC-FDG-PET, Anti-PD-1_Lung, C4KC-KiTS, CPTAC-*, LIDC-IDRI, NSCLC Radiogenomics, Pancreas-CT, Soft-tissue-Sarcoma, TCGA-LIHC/LUAD/LUSC/STAD/UCEC | 614 | 66.9 GB | CC BY 3.0 | Open |
  | NSCLC-Radiomics, NSCLC-Radiomics-Genomics | 76 | 4.6 GB | **CC BY-NC 3.0** | Open |
  | COVID-19-NY-SBU, Lung-PET-CT-Dx | 18 | 1.4 GB | CC BY 4.0 | Open |
  | ACRIN-HNSCC-FDG-PET/CT, Anti-PD-1_MELANOMA, HNSCC, Head-Neck Cetuximab, QIN-HEADNECK, TCGA-HNSC | 174 | 29.8 GB | No licence listed | **NIH Controlled Data Access** (faces reconstructable) |

  Images total about 102.7 GB. The assignment of the last TCGA collections to the CC BY 3.0 group is inferred, because the page text was truncated.
- **Ages:** not reported. These are adult cancer and COVID collections, but **minors are not explicitly excluded [UNVERIFIED]**.
- **Use for MARROW:** CC BY 3.0 + 4.0 gives 632 scans of clean, open data. Fill in the 4 slices out of 5 left unannotated with TotalSegmentator `tissue_types` or `body` predictions, and use the SAROS slices as the check.

### 1.3 CADS (Hugging Face mrmrx/CADS-dataset; arXiv 2507.22953)
- **Data:** 22,022 CTs from 40 sources, head to knee, 167 structures. Most labels are **pseudo-labels** with automated quality control. 1.92 TB.
  - Gated: you must accept the terms on Hugging Face.
  - Code is Apache-2.0. The data is under the licence of each source dataset.
- **Labelmap entries relevant to us:**
  - Model 554: gluteus maximus, medius and minimus; "deep muscle of back"; iliopsoas; humerus; femur; scapula; clavicle; hip.
  - Model 555: ribs 1–12 on each side.
  - Model 556: psoas major, **rectus abdominis**, **mammary gland** L/R.
  - Model 559, a SAROS-style region model: **subcutaneous tissue**, **muscle (general)**, abdominopelvic and thoracic cavity, pericardium, mediastinum, breast implant.
  - There is no skin or body class.
- **Licence flags inside CADS:**
  - LNDb (294) and HaN-Seg (42) are **CC BY-NC-ND 4.0**.
  - KiTS21, LiTS, CHAOS, CT-RATE and CT-TRI are CC BY-NC-SA 4.0.
  - RibFrac (660) and STOIC2021 (2,000) are CC BY-NC 4.0.
  - VISCERAL, EXACT'09, LOLA11, SLIVER07 and EMPIRE10 have custom licences.
  - The open majority: NLST 7,172 (CC BY 4.0), LIDC-IDRI 997, AbdomenCT-1K 1,062, TotalSegmentator 1,203, AMOS 200, SAROS 900.
- **Use for MARROW:** a large pool of torso shells. NLST and LIDC are chest only, with arms usually raised. Filter to sources with CC BY / CC BY-SA licences. Pseudo-labels are only as good as TotalSegmentator and SAROS-style models, so in practice it adds scale more than new label types.

### 1.4 AbdomenAtlas (1.0 / 1.1 / 3.0)
- **Versions:**
  - 1.0/1.1 Mini: gated on Hugging Face (contact-info agreement). **CC BY-NC-SA 4.0**.
  - 3.0 Mini: **CC BY-NC-SA 4.0**, 586 GB, built on 9,262 CTs plus reports.
- **Classes:** 18 organs (including femur L/R and lungs), vessels, liver and pancreas sub-segments, and tumours. **No fat, muscle, skin or body labels.**
- **Coverage:** abdomen, mostly organs. Low value for body composition; at most a viscera-mass helper. The NC-SA licence propagates to derivatives.

### 1.5 AMOS, FLARE, BTCV, CT-ORG, LiTS (organ benchmarks)

| Set | Licence | N | Size | Relevance |
|---|---|---|---|---|
| AMOS22 | **CC BY 4.0** (Zenodo 7262581) | 500 CT + 100 MRI labelled, plus unlabelled CT | 24.2 GB | 15 abdominal organs only. Abdominal FOV, skin usually in view. Useful only as extra viscera shells. |
| FLARE22/23 | Research use. Inherits the licences of its sources (TCIA, LiTS, MSD, KiTS, autoPET, TotalSegmentator, AbdomenCT-1K); exact licence **[UNVERIFIED]** | 4,000 training CTs (2,200 partially labelled) | – | Organs and tumours only. Duplicates other sources. |
| BTCV (BCV Abdomen) | CC BY 4.0 according to the CADS table; Synapse login required **[UNVERIFIED]** | 50 | small | 13 organs. |
| CT-ORG | **CC BY 3.0** | 140 (abdominal plus some whole-body) | 16.9 GB | Lungs, bones, liver, kidneys, bladder, brain. The whole-body subset gives cheap shell + bone + lung labels. |
| LiTS | CC BY-NC-SA 4.0 (CADS table) | 201 | – | Liver only. Skip. |

None of these gives subcutaneous fat or muscle labels. All of them can be pseudo-labelled.

---

## 2. Whole-body and lower-limb CT

| Set | Modality | Coverage and skin | N | Ages | Labels | Licence | Access | Size | Flags |
|---|---|---|---|---|---|---|---|---|---|
| **VSDFullBody** | Post-mortem CT | Whole body. Hands normally in the FOV (cut-offs logged as exceptions). Arms most likely along the body | ≤ ~104 non-empty archives, including duplicates | 20 checked subjects aged 19–95 | None (bone masks in derived sets) | CC BY-NC-SA 3.0 CH | Open Zenodo | 116.3 GB | **Deceased**, forensic. Post-mortem changes (lividity, gas, no muscle tone) |
| VSDFullBodyBoneReconstruction | CT + bone masks | Pelvis to feet | 20 (10 M, 10 F); 10 more flagged incomplete | 19–95 | Lower-body bones | CC BY-NC-SA | Open Zenodo 8302449 | 30.9 GB | Deceased |
| **FDG-PET-CT-Lesions (autoPET)** | PET/CT | CT "mainly from skull base to mid-thigh". Defaced version blacks out everything from the neck base up. Arm position **[UNVERIFIED]**; oncologic PET/CT often has arms raised | 900 patients, 1,014 studies | Adults (ages in the clinical CSV) **[UNVERIFIED]** | Tumour lesions only | **CC BY 4.0** (defaced); NIH controlled access (non-defaced) | TCIA Data Retriever / IDC | 419 GB per version | Cancer patients. Good neck-to-thigh shells for pseudo-labelling |
| CT-ORG whole-body subset | CT | Some full-body | part of 140 | – | Bones, lungs, organs | CC BY 3.0 | TCIA | 16.9 GB total | – |
| TotalSegmentator leg/polytrauma scans | CT | Trunk into the legs | ~150 | Adults (filter minors) | Total + pseudo-labels | CC BY 4.0 | Zenodo | in 23.6 GB | – |

No open living-subject whole-body CT with dense fat and muscle labels was found. The best open route is pseudo-labelling:
1. Take the CC BY shells from TotalSegmentator (~150 trunk + leg scans), autoPET (900 patients, neck to thigh), CT-ORG and VSD.
2. Label them with TotalSegmentator `total`, `body`, `tissue_types`, `appendicular_bones` and `thigh_shoulder_muscles`, which need the non-commercial licence.
3. Check the result against SAROS slices.

---

## 3. Specialised regional sets (addable partial data)

### 3.1 Hand / wrist
- **SimTK carpal database:** 90 adults, 120 wrists. Provides surfaces only (carpals, radius, ulna). See the earlier note.
- **OpenHands** (GitHub, abel-research): finger bones from CT, **CC BY-SA 4.0** per the search snippet **[UNVERIFIED]**. Bones only.
- **USC Hand MRI dataset:** 4 subjects × 12 poses = 48 MRIs, **CC BY 4.0**, released as PNG slices. No muscle labels were confirmed **[UNVERIFIED]**.
- **Pilsen hand muscle data** (Zenodo 3953592, 3954024, 4485931): cadaver MRI used for muscle attachment and cross-section geometry. Whether masks or meshes are included is **[UNVERIFIED]**.
- No open hand CT with voxel labels for metacarpals and phalanges was found.
- **Practical route:** TotalSegmentator `appendicular_bones` pseudo-labels on VSD hands (skin intact, deceased).

### 3.2 Knee / thigh / calf MRI
- **OAI-ZIB / OAIZIB-CM** (Hugging Face YongchengYAO/OAIZIB-CM):
  - 507 knee MRIs (404 train, 103 test); femur, tibia and cartilages; **CC BY-NC 4.0**; 12.7 GB.
  - Images come from OAI, ages 45–79.
  - The FOV is the knee joint only and the skin is mostly in view. There are no muscle or fat labels.
- **SKM-TEA** (Stanford AIMI):
  - 155 scans; 6 tissues (cartilages, meniscus); 16 pathology boxes.
  - Downloaded through Redivis under the Stanford AIMI research use agreement. The exact licence wording and the commercial and derivative terms are **[UNVERIFIED]**; AIMI has a separate commercial-use page.
  - No fat or muscle labels.
- **fastMRI knee:** NYU DUA, raw k-space. The fastMRI+ annotations are bounding boxes only, so not useful for compartments **[UNVERIFIED for licence wording]**.
- **MyoSegmenTUM thigh** (OSF svwa7):
  - Water–fat MRI of both thighs: 15 healthy subjects + 4 neuromuscular patients.
  - **4 muscle groups:** quadriceps, sartorius, gracilis, hamstrings. This matches our thigh front/back split.
  - The paper is CC BY; the OSF licence field is **[UNVERIFIED]**.
- **Individual Thigh Muscle Segmentation** (Mendeley ycc22ktys6): **CC BY 4.0**. Modality, N and muscles are not stated on the page **[UNVERIFIED]**.
- **Calf:** no open MRI with per-muscle labels was found.
  - Leg-3D-US (TUM) has 44 volunteers with soleus and gastrocnemius labels, but it is **3D ultrasound** under a **GPL** licence. It has no skin shell, so it is weak for MARROW.
  - Calf muscle groups therefore have to come from pseudo-labels or the Visible Human.

### 3.3 Foot / ankle
- **BoneHub vsd-feet-seg:** 30 CTs with 56 bones; data CC BY-NC-SA 4.0 (from VSD). See the earlier note.
- No open weight-bearing CT dataset was found.

### 3.4 Shoulder
- No open labelled shoulder CT was found.
  - armcortnet (Apache-2.0 code) and CEL-UNet (571 CTs) do not release data **[UNVERIFIED]**.
  - Roboshoulder (Zenodo) is cadaver kinematics data.
- **Route:** TotalSegmentator `thigh_shoulder_muscles` (deltoid, rotator cuff, triceps) on trunk CTs that include the arms.

### 3.5 Breast
- **Duke-Breast-Cancer-MRI + "3D Breast and FGT MRI Segmentation Supplemental Data"** (TCIA, DOI 10.7937/TCIA.e3sv-re93):
  - 100 cases with breast, fibroglandular tissue (FGT) and vessel masks; the remaining breast volume minus FGT gives breast fat.
  - These are **prone** scans, where the breasts hang, which makes them a gravity variant.
  - Collection licence is **[UNVERIFIED]**; it was shown blank in the fetched text, and I believe it is CC BY-NC 4.0.
  - FOV: breasts and axillae; the skin of the chest is in view.
- **TotalSegmentator `breasts`** (open, Apache) and **CADS mammary gland**: supine CT pseudo-labels.

### 3.6 Abdominal fat (VAT/SAT)
- **AATTCT-IDS** (Figshare 23807256):
  - 300 subjects; 13,732 CT slices; 3,213 slices with SAT and VAT labels.
  - Licence is only "free for non-commercial purpose", with **no named licence [UNVERIFIED]**. 1.42 GB.
  - The data is 2D slices, so it is useful only as a check for the subcutaneous layer.
- **Duke muscle/fat model** (MELBA 2025, arXiv 2502.09779): public code and weights for muscle, SAT and VAT on chest/abdomen/pelvis CT. The training data (813 CTs) is not public.
- SAROS subcutaneous tissue (§1.2) remains the best open 3D source.

### 3.7 Spine, ribs, pelvis
- **VerSe 19+20** (OSF / GitHub anjany/verse):
  - 374 CTs from 355 patients; FOV ranges from cervical-only to whole-body; vertebra masks.
  - **CC BY-SA 4.0**, but the 30 `gl*` scans are reported as **CC BY-NC-ND** and must be excluded.
- **RibSeg v2:** 660 CTs from RibFrac (chest–abdomen), 24 rib labels. RibFrac is **CC BY-NC 4.0** according to the CADS table. The RibSeg repository has moved to HINTLab/RibSeg; its own licence is **[UNVERIFIED]**.
- **CTPelvic1K** (Zenodo 4588403):
  - Zenodo record: **CC BY 4.0**, 17 GB.
  - The paper says the CLINIC and CLINIC-metal parts are CC BY-NC-SA 4.0, a conflict to resolve before use.
  - Masks for sources 1–5 must be paired with the source datasets' own images (MSD, KiTS19, CERVIX, ABDOMEN, COLONOG), which carry their own licences.
  - Pelvis FOV.

### 3.8 Breathing / 4D lung CT
- **4D-Lung (TCIA):** 20 NSCLC patients; 4D fan-beam and cone-beam CT with 10 phases; RTSTRUCT organ contours; **CC BY 3.0**; 183 GB.
  - Gives chest-wall and belly shell motion together with lung motion, which suits a later dynamic stage.
- **DIR-Lab:** 10 thoracic 4DCTs; 300 landmarks at the inhale/exhale extremes and 75 on the other phases. Images through a request form at Emory; no explicit licence found **[UNVERIFIED]**.

---

## 4. Gravity gap (standing or other non-supine data)
- **No public upright CT or upright MRI dataset was found.**
  - The Keio/Canon 320-row upright CT studies (Investigative Radiology 2019; Radiology 2026, 50 healthy adults) use private cohorts.
  - Their data-availability statements were not checked **[UNVERIFIED]**; the authors would have to be asked.
  - Open-configuration upright MRI exists only in papers.
- **Usable proxies for gravity direction:**
  1. **CT COLONOGRAPHY (ACRIN 6664, TCIA):**
     - 825 subjects aged 50+. **Prone and supine** CT of the abdomen and pelvis of the same person on the same day; both positions are confirmed for at least the 347 cases in the polyp spreadsheets.
     - Images are **CC BY 3.0**; 497 GB.
     - This is the only open paired data on how belly and buttock soft tissue shift under a different gravity direction. The body usually fills the FOV, but arms are out.
  2. **Prone breast MRI** (Duke, §3.5) against supine CT breasts: unpaired subjects, but it shows how breasts hang.
  3. **4D-Lung:** motion from breathing, not from gravity.
- **Conclusion:** standing posture has to be modelled through physics or simulation, for example the soft-body solver applied to supine data. The prone/supine colonography pairs can then serve as the check.

---

## 5. Ranked shortlist

### (a) Core trunk set
1. **TotalSegmentator CT v2.0.1:** CC BY 4.0, 1,228 CTs, 117 dense labels including bones and gluteal/erector/iliopsoas muscles.
   - About 27% are full trunk (thorax to pelvis) and about 12% reach the thigh. Filter by `study_type`, and drop `age < 18`.
   - Add subcutaneous fat, skeletal muscle, skin, breasts and thigh/shoulder muscles as pseudo-labels. Note that `tissue_types` and the muscle models need the free non-commercial TotalSegmentator licence.
2. **SAROS, using the open CC BY 3.0 / 4.0 sources (632 scans):** human-checked subcutaneous tissue, muscle, cavities and arm/leg/torso parts on every 5th slice. This is the reference for the subcutaneous layer and the muscle envelope.
3. **autoPET FDG (defaced, CC BY 4.0, 900 patients):** large set of neck-to-thigh trunk shells. Pseudo-label it. Arm coverage per scan has to be checked with `body_extremities`.
4. **CADS, filtered to CC BY / CC BY-SA sources:** scale for pseudo-labels on torso shells (including rectus abdominis and mammary gland).
5. **CT-ORG (CC BY 3.0, 140):** a few whole-body shells with human-labelled bones and lungs.

### (b) Best additions per limb region
- **Thigh:**
  - TotalSegmentator leg scans with the `thigh_shoulder_muscles` pseudo-labels.
  - MyoSegmenTUM: 4 muscle groups, water–fat MRI, 19 subjects.
  - OAIZIB-CM: knee bones, CC BY-NC.
- **Calf/foot:**
  - VSDFullBody + VSDFullBodyBoneReconstruction + vsd-feet-seg (deceased, NC-SA).
  - Calf muscle groups only from pseudo-labels or the Visible Human.
- **Upper arm/shoulder:** TotalSegmentator `thigh_shoulder_muscles` on CTs that include the arms (polytrauma / whole-body). No open dataset.
- **Forearm/hand:**
  - VSD hands with `appendicular_bones` pseudo-labels.
  - SimTK carpal surfaces and OpenHands finger bones as shape checks.
  - The USC hand MRI (CC BY, 4 subjects × 12 poses) gives hand soft-tissue envelopes.
- **Spine/ribs/pelvis:** VerSe (CC BY-SA, drop the gl* scans), CTPelvic1K (resolve the licence conflict), RibSeg (NC).

### (c) Gravity and upright options
1. CT Colonography prone/supine pairs (CC BY 3.0, 825 subjects): belly and buttock shift.
2. Prone breast MRI (Duke): hanging breasts.
3. 4D-Lung (CC BY 3.0): breathing motion.
4. Upright CT exists only in private Keio/Canon cohorts. Ask the authors; this is the only true standing source.

### (d) Licence red flags
- **No derivatives (ND):**
  - **NMDID DUA** bans derivative works; a trained model may count as one.
  - CADS subsets LNDb and HaN-Seg are CC BY-NC-ND.
  - The VerSe `gl*` scans are CC BY-NC-ND.
- **Non-commercial** (a problem if the game/VRC runtime is ever sold):
  - TotalSegmentator licensed tasks: `tissue_types`, `thigh_shoulder_muscles`, `appendicular_bones`, `face`. Their **predictions** are derivative pseudo-labels, so treat any MARROW weights trained on them as non-commercial unless a commercial licence is obtained.
  - TotalSegmentator MRI data (CC BY-NC-SA 2.0).
  - AbdomenAtlas (CC BY-NC-SA 4.0).
  - SAROS NSCLC-Radiomics sources (CC BY-NC 3.0).
  - RibFrac/RibSeg (CC BY-NC).
  - OAIZIB-CM (CC BY-NC 4.0).
  - All VSD sets (CC BY-NC-SA, share-alike).
  - KiTS, LiTS, CHAOS (NC-SA).
  - AATTCT-IDS: non-commercial with no formal licence.
  - Leg-3D-US: GPL copyleft.
- **Controlled access:**
  - SAROS head-and-neck sources (174 patients) and non-defaced autoPET are under NIH controlled access.
  - UK Biobank and NAKO require an application and fee.
- **Deceased / no consent:** VSD (forensic, ethics-approved, CC licence) and NMDID (decedents; its ethics Q&A treats them as non-human subjects). The Visible Human is a donor; the Visible Korean are cadavers.
- **Minors:**
  - **NMDID** includes about 1,170 people under 18; exclude them.
  - **TotalSegmentator** ages may include under-18s; filter on meta.csv. Ages carry ±2 years of noise, so use a margin (for example `age >= 20`).
  - SAROS, CT-ORG and CADS do not report an age floor **[UNVERIFIED]**.
  - Per the anatomy-subject policy, keep adults only.

---

## Sources
- TotalSegmentator CT v2.0.1: https://zenodo.org/records/10047292 , https://zenodo.org/records/6802613
- TotalSegmentator paper (Fig. 2: age, sex, site, study-type distribution): https://arxiv.org/abs/2208.05868
- TotalSegmentator tool, task list and licences: https://github.com/wasserth/TotalSegmentator
- meta.csv columns: https://voxel51.com/blog/segment-anything-in-a-ct-scan-with-nvidia-vista-3d
- TotalSegmentator MRI: https://zenodo.org/records/14710732 , https://zenodo.org/records/11367005
- SAROS: https://www.cancerimagingarchive.net/analysis-result/saros/ ; paper full text via Europe PMC PMC11087485
- CADS: https://huggingface.co/datasets/mrmrx/CADS-dataset ; labelmap https://raw.githubusercontent.com/murong-xu/CADS/main/resources/info/labelmap.md
- AbdomenAtlas 3.0 Mini: https://huggingface.co/datasets/AbdomenAtlas/AbdomenAtlas3.0Mini
- AMOS: https://zenodo.org/records/7262581
- FLARE23: https://arxiv.org/abs/2408.12534
- CT-ORG: https://www.cancerimagingarchive.net/collection/ct-org/
- autoPET FDG: https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/
- VSDFullBody: https://zenodo.org/records/8270365
- Fischer et al. 2023 (VSD lower body; ages; hand cut-off notes): Europe PMC PMC10624917, https://zenodo.org/records/8302449
- OAIZIB-CM: https://huggingface.co/datasets/YongchengYAO/OAIZIB-CM
- SKM-TEA: https://aimi.stanford.edu/datasets/skm-tea-knee-mri
- MyoSegmenTUM: https://osf.io/svwa7/ (paper PMC5991744)
- Individual Thigh Muscle Segmentation: https://data.mendeley.com/datasets/ycc22ktys6/1
- Leg-3D-US: https://www.cs.cit.tum.de/camp/publications/leg-3d-us-dataset
- USC hand MRI: https://viterbi-web.usc.edu/~jbarbic/hand-mri-dataset/index.html
- OpenHands: https://github.com/abel-research/OpenHands
- Duke breast FGT: https://wiki.cancerimagingarchive.net/x/IQNdC ; Sci Rep 2024 s41598-024-54048-2
- AATTCT-IDS: https://figshare.com/articles/dataset/AATTCT-IDS/23807256 ; arXiv 2308.08172
- Duke muscle/fat model: arXiv 2502.09779
- VerSe: https://osf.io/t98fz/wiki , https://huggingface.co/datasets/YongchengYAO/VerSe-Lite
- RibSeg: https://github.com/M3DV/RibSeg (moved to HINTLab/RibSeg)
- CTPelvic1K: https://zenodo.org/records/4588403
- 4D-Lung: https://www.cancerimagingarchive.net/collection/4d-lung/
- DIR-Lab: https://med.emory.edu/dir-lab
- CT Colonography: https://www.cancerimagingarchive.net/collection/ct-colonography/
- Upright CT: PMC6948833 ; https://pubs.rsna.org/doi/10.1148/radiol.260576

## What we already hold (measured 2026-11-28, `E:/interior_data/census/cover.py`, private copies on HF)

**TotalSegmentator CT v2.0.1, `labels_v1`** (1,226 scans, all aged 18+ in meta.csv; 715 men, 509 women; median age 65).
117 structures (organs, every vertebra and rib, femur, humerus, hip bones, gluteals, iliopsoas, back muscles) over 5
brightness classes (subcutaneous fat, other fat, other lean, gas, dense), 1.5 mm, cropped to the body, RAS order.
`tissue_v1` adds TotalSegmentator's licensed `tissue_types` (subcutaneous fat, torso fat, skeletal muscle, intermuscular
fat) for 409 of them. Region coverage (age 20+; "whole" = the region's bones or organs not cut by the scan's ends):

| Region (marker) | Scans with it | Whole | Sides intact (cut <= 5% of slices) |
|---|---|---|---|
| chest (lungs) | 1,050 | 811 | 302 |
| full trunk (chest whole, belly, pelvis whole) | 347 | 347 | 130 |
| pelvis (hip bones) | 641 | 443 | 171 |
| neck (C1-C7) | 733 | 683 | 188 |
| upper arm (humerus) | 631 | 598 | 152 |
| thigh (femur) | 566 | 50 | 217 |
| head to pelvis in one scan | 161 | | |

"Sides intact" is the share of axial slices where the body runs flat along the scan's left, right or front edge for more
than 2 cm (the back on the table excluded); checked by eye on 12 scans across the range. About half the trunk scans are
cut at the sides (arms or flanks outside the field of view). Under the partial-data rule (plan v8 14.15) these are not
lost: the cut part of the shell and interior is unknown. Arms are often raised above the head, so arm pose varies a lot.
Some scans carry thin table lines inside the body mask (needs a clean-up step, as clean_air did for the head).

**TotalSegmentator MRI v3.0.0** (1,296 cases, CC BY 4.0, includes minors: filter). Whole-body MRI: 82 adults reach the
ankle, 233 the wrist; 50 structures, no fat or muscle tissue labels (would need an MRI-to-compartment labeller, as was
built for IXI heads).

**VSDFullBody** (raw CTs only, no labels; about 104 real whole-body post-mortem CTs, hands usually in view; CC BY-NC-SA).
Needs pseudo-labels (TotalSegmentator `total`, `tissue_types`, `appendicular_bones`, `thigh_shoulder_muscles`).
