# Hand / wrist and foot / ankle interior data (CT first, then MRI / CBCT / micro-CT)

Date: 2026-11-28. Web research only: nothing was downloaded, no account was made, no terms were accepted.
This note extends `limb-data-research.md` and `body-data-census.md` §3.1 / §3.3. Entries already there are only
repeated when something was verified or corrected. **[UNVERIFIED]** = not confirmed on the source page.

## 0. Bottom line

- **No open hand CT with voxel labels exists** (confirmed again: every wrist/hand CT segmentation paper found uses
  private data). The best *labelled* hand volumes are **MRI**: PIANO / NIMBLE (bone masks + joint points + **muscle
  masks**), released openly on GitHub/Google Drive.
- **No open weight-bearing (standing) foot CT or CBCT was found.** Several WBCT papers exist (FootSeg 31 bones,
  Van den Borre 45 WBCT, Utah SSM work), but none has a working public data link. Gravity in the foot has to come
  from priors or physics, not from data.
- **Foot soft tissue labels:** only the Visible Human lower-extremity geometry (2 subjects; muscles, fat and
  dermis layers, cartilage, bones down to the feet; CC BY 4.0). Everything else is bones only.
- New open foot/ankle CT found: **Utah Hive tibiotalar arthrodesis set** (CT .nii + tibia/talus/calcaneus
  surfaces, CC BY 3.0, 8.7 GB). Patients with an ankle fusion, so pathological on one side.

## 1. Hands / wrists

| Dataset | Modality | N | Ages / minors | FOV, skin | Labels | Resolution | Licence (exact as found) | Access | Size | Link |
|---|---|---|---|---|---|---|---|---|---|---|
| **PIANO MRI data + NIMBLE muscle extension** | 3T MRI | Paper: 200 scans, 35 subjects, up to 50 poses. **Released: "Part 1 (50 vols)"** | Not stated **[UNVERIFIED]**; assume adults (volunteer study) | Whole hand + distal forearm in a hand coil; skin in view (from paper figures) **[UNVERIFIED]** | Bone mask volume, 3D joint points (physical space), **muscle mask volume (NIMBLE)**; `mask2mesh.py` makes per-bone OBJ | Not stated on repo **[UNVERIFIED]** | GitHub repo marked **Apache-2.0**; README itself states no data terms, only "cite PIANO and NIMBLE" | Open Google Drive links in README, no form | Not stated | https://github.com/reyuwei/PIANO_mri_data |
| NIMBLE hand model | Parametric model learnt from the MRI above | 1 model | – | Skin mesh with textures | 20 bones (tri meshes), **7 muscle groups** (from 24 muscles, tet meshes), skin | – | Repo lists **MIT license** (LICENSE.md, text not read) | Google Drive link in README | – | https://github.com/reyuwei/NIMBLE_model |
| USC Hand MRI dataset (verified) | 3T MRI, PD CUBE | 4 subjects × 12 poses = 48 | 26–48 (M28, F48, M45, F26); adults | 25.6 cm FOV, whole hand, skin in view | **None** | 0.5 mm isotropic (resampled) | "Attribution 4.0 International (CC BY 4.0)" | Direct links, no form | Not stated | https://viterbi-web.usc.edu/~jbarbic/hand-mri-dataset/ |
| Hand anatomy segmentation of the USC scans (arXiv 2411.18630; Barbic lab) | MRI | USC subjects | adults | – | Bones, muscles, tendons, ligaments, subcutaneous fat (per abstract) | – | Paper CC BY 4.0; **masks not released [UNVERIFIED]** | Ask authors | – | https://arxiv.org/abs/2411.18630 |
| Dynamic MRI of the Wrist (Mendeley 9kx5xp7h6d) | Static + 4D dynamic MRI | 55 (20 symptomatic, 35 asymptomatic) | Not stated | Wrist (flex coil, prone) | None stated | Not stated | CC BY 4.0 | Mendeley (file list was empty in fetch) **[UNVERIFIED]** | ? | https://data.mendeley.com/datasets/9kx5xp7h6d |
| SimTK / Brown carpal database (re-checked) | CT → surfaces | 90 volunteers (43 M, 47 F), 120 wrists, **1,215 wrist positions** | Not on page | Bones only; no soft tissue, no cartilage | Carpals, radius, ulna surfaces + kinematics | – | Licence named "BrownUniversity Carpal Dataset", tooltip "MIT Use Agreement" | SimTK file release (login may be needed) **[UNVERIFIED]** | ? | https://simtk.org/projects/carpal-database |
| OpenHands (now verified) | CT (0.3 mm) → SSM | 10 right hands (5 F, 5 M), 27–37 yrs | adults | Bones only | Finger bones (4 fingers), mean shape STL | – | "Creative Commons Attribution Share Alike 4.0 International" (CC BY-SA 4.0) | GitHub | small | https://github.com/abel-research/OpenHands |
| Zenodo "Hand bones" (v1 20206461, v2 21244925) | CT-derived mesh | 1 | ? | Skeleton only | none | – | CC BY-NC-SA 4.0 | Open Zenodo | small | https://zenodo.org/records/21244925 |
| Pilsen hand muscle attachments (Zenodo 3953592; also 3954024, 4485931) | Cadaver dissection + MRI | 16 cadaveric preparations | deceased adults | – | **Muscle/ligament paths** (not masks), MATLAB code, tables | – | CC BY 4.0 | Open Zenodo | 5 MB | https://zenodo.org/records/3953592 |
| HandCT (Zenodo 6473101 / TIB) | **Synthetic** CT from a meshed hand + pose script | generator | – | – | – | – | ? | Southampton record has no files | – | https://arxiv.org/pdf/2304.14412 |
| Southampton whole-hand μCT (cadaver) | micro-CT | 1 hand | deceased | whole hand incl. skin (fingerprints reconstructed) | none | μm | – | **No public record found** | – | https://eprints.soton.ac.uk/491904 |
| VSDFullBody hands (existing) | Post-mortem CT | ~100 | 19–95 | Hands normally in FOV, skin | none (pseudo-label with TotalSegmentator `appendicular_bones`) | ~1 mm | CC BY-NC-SA 3.0 CH | Zenodo | 116 GB | https://zenodo.org/records/8270365 |

Not found / closed: Nottingham wrist CT (22 subjects, 8 carpals + radius/ulna masks), Salford hand clinic CT (22 subjects),
Erasmus MC 4D-CT wrist (20 volunteers), Crisco thumb CMC CT (44 subjects), Schneider CMC SSM (50 bones): no public data seen.
Visible Korean: KOGL Type 4 (≈ CC BY-NC-ND), by request; no hand-specific segmentation release found.

**X-ray only (notes, not usable as 3D interior):** MURA (40,561 upper-limb radiographs incl. hand/wrist/finger, Stanford
research-use agreement **[UNVERIFIED wording]**); RAM-W600/W1K (wrist radiographs with per-bone masks, HF
`TokyoTechMagicYang/RAM-W600`, CC BY 4.0 per arXiv HTML); RAM-H1200 (hand radiographs); RSNA Bone Age and
GRAZPEDWRI-DX are **children (minors)**: exclude; FracAtlas (CC BY 4.0, hand/leg) **[UNVERIFIED]**.

## 2. Feet / ankles

| Dataset | Modality | N | Ages / minors | FOV, skin | Labels | Resolution | Licence | Access | Size | Link |
|---|---|---|---|---|---|---|---|---|---|---|
| BoneHub vsd-feet-seg (verified) | Post-mortem CT (from VSD) | 30 (cases 026, 030 partly unlabelled) | adults, deceased | **Cropped to the foot bones + 100-voxel margin**, so most soft tissue/skin is inside the crop **[UNVERIFIED by eye]** | 56 bones L/R: distal tibia, fibula, tarsals, metatarsals, phalanges | not stated | CC BY-NC-SA 4.0 | Open HF, no gate mentioned | **1.3 GB** | https://huggingface.co/datasets/BoneHub/vsd-feet-seg |
| VSDFullBodyBoneReconstruction (existing) | Post-mortem CT + bone masks | 20 (+10 incomplete) | 19–95 | Whole lower body, skin | Lower-body bones incl. foot | ~1 mm | CC BY-NC-SA | Zenodo 8302449 | 30.9 GB | https://zenodo.org/records/8302449 |
| **Utah Hive: Dual fluoroscopy of subtalar kinematics after tibiotalar arthrodesis** (new) | Clinical CT (.nii) + surfaces | Not stated on page; each subject has fused (AD) + untreated (NonAD) limb | adults (2015–19 clinical study) **[UNVERIFIED]** | Foot and ankle CT; supine clinical CT (not WB) **[UNVERIFIED]** | Surfaces (.stl/.k) of distal tibia, talus, calcaneus, fused construct; landmarks; rigid transforms | not stated | **CC BY 3.0 Unported** | Open, single zip | 8.7 GB | https://hive.utah.edu/records/fmfxm-02c03 (DOI 10.7278/S5d-1nqg-0fqd) |
| **Visible Human lower-extremity geometry** (Andreassen et al., Sci Data 2023) | Cryosection (+ aligned CT, MRI) | 2 (VHM 39 M, VHF 59 F) | adults, deceased | Pelvis **through the feet**, skin included | 76 muscles (iliacus → flexor digitorum), 28 bones, 16 cartilages, 8 ligaments, **2 fat layers (intermuscular fat + fascia; outer fat + dermis + epidermis)**; masks as NRRD + STL | cryosection 0.33 mm in-plane | Female page: "Creative Commons Attribution 4.0 International License"; male page not checked | Open, SimTK + Digital Commons @ DU | not stated | https://simtk.org/projects/3d-vh-geometry |
| Foot bone SSM (Zenodo 3464747) | MRI → STL | ~24 (A01–A20, M01–M14 file prefixes) | not stated | bones only | Talus, calcaneus, 1st metatarsal, midfoot block (MT2–5, cuneiforms, cuboid, navicular) | – | CC BY 4.0 | Open Zenodo | 352 MB | https://zenodo.org/records/3464747 |
| TotalSegmentator MRI v3.0.0 (existing) | whole-body MRI | 82 adults reach the ankle | includes minors: filter | – | 50 structures, no foot-specific | – | CC BY 4.0 | Zenodo | – | see census |
| Cadaver feet under axial load (Dryad sb3c6) | Biplane fluoroscopy | 5 cadaver feet, load up to 588 N | deceased | – | Bone motion of talus, calcaneus, navicular, cuboid under load (spreadsheet) | – | CC0 | Open Dryad | small | https://doi.org/10.5061/dryad.sb3c6 |
| Auckland "Bone_Shape" (figshare 19335395) | CT-derived foot bones | ? | ? | bones | bound / half-bound / normal foot bones | – | **[UNVERIFIED]** | figshare | 29 MB | https://auckland.figshare.com/articles/model/Bone_Shape/19335395 |
| Foot Tumor CT Image Dataset (Mendeley dsf4vmpnv7) | MDCT foot/ankle | ? | ? | ? | tumour yes/no only | – | **[UNVERIFIED]** | Mendeley | ? | https://data.mendeley.com/datasets/dsf4vmpnv7/1 |
| Leeds FOAMRIS atlas | Foot MRI atlas for OA scoring | – | – | – | scoring atlas, masks unlikely | – | **[UNVERIFIED]** | Leeds repository | – | https://doi.org/10.5518/1568 |

### Weight-bearing (standing) CT: nothing public

| Lead | What | Data status |
|---|---|---|
| FootSeg (IEEE 2022, doc 10034620) | 31 foot bones on **weight-bearing CBCT**, mIoU 90.3% | Authors said they would release images, labels, code; the GitHub link in the paper points to CTPelvic1K. **Not released [UNVERIFIED]** |
| Van den Borre et al., Foot & Ankle Orthop. Dec 2024 | nnU-Net on 45 WBCT cases | no data statement seen |
| Lapins et al. 2025 (Utah SCI, Foot & Ankle Orthop., doi 10.1177/24730114251390497) | WBCT SSM (ShapeWorks) | PDF not readable; availability unknown |
| 21 healthy + 21 flatfoot feet, unloaded vs full-body loaded CT (SSM study) | loaded/unloaded pairs: ideal for a gravity term | not public |
| Bern foot CT CNN (50 manually segmented CTs) | BORIS record "metadata only" | not public |
| ASM foot bones on 21 WB extremity CBCT | – | not public |

Upright whole-body CT (Keio, KUMC standing scanner, 2026 Radiology upright chest CT): research data, not public.
Practical gravity source for the foot: the Dryad cadaver axial-load kinematics (CC0) as a check, plus physics.

## 3. Soft tissue (muscles / tendons / fat) with labels, hands + feet

| Set | Region | Soft-tissue labels | Licence |
|---|---|---|---|
| PIANO + NIMBLE muscle masks | hand | muscle masks (large muscle areas; 7 groups in the model) | repo Apache-2.0; data terms **[UNVERIFIED]** |
| Visible Human LE geometry | pelvis → foot | 76 muscles, 2 fat layers incl. dermis, cartilage, knee ligaments | CC BY 4.0 (female page) |
| SAROS (existing) | legs/arms on sparse slices | muscle (one label), subcutaneous tissue | CC BY 3.0/4.0 subsets |
| LegSegNet (arXiv 2605.30829) | lower-extremity CT | bone, muscle, SAT, IMAT (slice-level, 1,302 slices) | weights on GitHub; data not released |
| Barbic hand MRI segmentation | hand | muscles, tendons, ligaments, fat | not released |
No open tendon labels for hand or foot were found anywhere.

## 4. Ranked shortlist

**Hands**
1. PIANO_mri_data Part 1 + NIMBLE muscle masks: the only open labelled 3D hand interiors (bone + muscle masks, many poses). Check data terms and ages before use.
2. VSDFullBody hands + TotalSegmentator `appendicular_bones` pseudo-labels: real CT with skin, ~100 subjects.
3. USC Hand MRI (CC BY 4.0, 0.5 mm iso, 12 poses): skin/fat envelope across poses; labels via PIANO-trained model.
4. NIMBLE model: bone + muscle + skin prior for a synthetic check.
5. SimTK carpal database: 1,215 wrist positions for carpal kinematics (shape/pose prior).
6. Mendeley 4D wrist MRI (CC BY 4.0): motion, no labels. 7. OpenHands finger SSM (CC BY-SA 4.0).

**Feet**
1. BoneHub vsd-feet-seg: 30 feet, 56 bones, 1.3 GB, NC-SA (deceased).
2. Visible Human LE geometry: the only foot set with muscle + fat + dermis layers (2 subjects, CC BY 4.0).
3. VSDFullBodyBoneReconstruction: whole lower body with skin.
4. Utah Hive arthrodesis CT (CC BY 3.0): extra living-patient foot CTs with hindfoot surfaces; one side fused.
5. Zenodo 3464747 MRI foot bone SSM (CC BY 4.0): shape checks.
6. Dryad cadaver axial-load kinematics (CC0): only open data on how foot bones move under body weight.
Weight-bearing CT: none public; the leads in §2 need author contact.

## Sources
- https://github.com/reyuwei/PIANO_mri_data ; https://github.com/reyuwei/NIMBLE_model ; http://liyuwei.cc/proj/piano.html ; https://arxiv.org/abs/2106.10893 ; https://arxiv.org/abs/2202.04533
- https://viterbi-web.usc.edu/~jbarbic/hand-mri-dataset/download.php ; https://arxiv.org/abs/2411.18630
- https://data.mendeley.com/datasets/9kx5xp7h6d ; https://simtk.org/projects/carpal-database ; https://github.com/abel-research/OpenHands
- https://zenodo.org/records/20206461 ; https://zenodo.org/records/3953592 ; https://arxiv.org/pdf/2304.14412 ; https://eprints.soton.ac.uk/491904
- https://arxiv.org/abs/2507.05193 (RAM-W600) ; https://arxiv.org/abs/1712.06957 (MURA)
- https://huggingface.co/datasets/BoneHub/vsd-feet-seg ; https://zenodo.org/records/8302449 ; https://zenodo.org/records/8270365
- https://hive.utah.edu/records/fmfxm-02c03 ; https://simtk.org/projects/3d-vh-geometry ; https://www.nature.com/articles/s41597-022-01905-2 ; https://digitalcommons.du.edu/visiblehuman/1
- https://zenodo.org/records/3464747 ; https://doi.org/10.5061/dryad.sb3c6 ; https://auckland.figshare.com/articles/model/Bone_Shape/19335395 ; https://data.mendeley.com/datasets/dsf4vmpnv7/1
- https://ieeexplore.ieee.org/document/10034620 (FootSeg) ; https://doaj.org/article/90f54ea81ad746388542d468c2776976 (Van den Borre) ; https://publications.sci.utah.edu/publications/Lap2025a/lapins-et-al-2025.pdf
- https://arxiv.org/abs/2605.30829 (LegSegNet) ; https://arxiv.org/abs/2601.22576 (Bonnet: no hand/foot data)
