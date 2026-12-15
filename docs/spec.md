# Intelligent ROP Screening: feasibility, data and plan

Assessed 14 December 2026. No model has been trained yet; everything about model performance below is a target or an expectation.

## Verdict

**Keep the topic. Change the primary dataset and the outputs.**

A working decision-support web app is realistic for a 4-person mini project. The weak point was never the idea, it was relying on the Ostrava data alone (18 infants with ROP stages). A public Shenzhen dataset has ROP in far more infants, with stage labels, patient IDs, gestational age and birth weight.

Do not claim: a new method, Plus/zone/stage from the Ostrava data, clinical validity, or smartphone screening.

## Datasets

| Dataset | Where it is | Images / infants | Labels | Clinical data | Use it for |
|---|---|---|---|---|---|
| Shenzhen ([Figshare](https://figshare.com/articles/figure/_b_A_Fundus_Image_Dataset_for_Intelligent_b_b_Retinopathy_of_Prematurity_b_b_System_b_/25514449), 203 MB) | Not downloaded by you | 1,099 / 483 | Normal, stage 1, 2, 3, laser scars | GA, birth weight, sex, eye | **Primary training** |
| Ostrava ([Figshare collection](https://springernature.figshare.com/collections/Retinal_Image_Dataset_of_Infants_and_Retinopathy_of_Prematurity_2/6626162), 2.7 GB) | CSV only | 6,004 / 188 (484 exams) | DG codes, Plus | GA, birth weight, PMA, sex, camera | Timeline, similar cases, cross-hospital test |
| FARFUM-RoP ([Figshare](https://figshare.com/collections/_/6721269)) | Not downloaded | 1,533 / 68 | Normal / Pre-Plus / Plus, 5 graders | GA, birth weight, sex | Optional Plus model |
| HVDROPDB classification (India) | On your machine (.rar) | 185 files, 164 unique | ROP / Normal | None, no patient IDs | External test only |
| HVDROPDB segmentation | On your machine | 300 files, 262 unique | Disc, vessel, ridge masks | None | Optional ridge/vessel overlay |

### Infants per class

| Shenzhen class | Images | Infants |
|---|---|---|
| Normal | 236 | 130 |
| Stage 1 | 94 | 71 |
| Stage 2 | 165 | 112 |
| Stage 3 | 261 | 162 |
| Laser scars | 343 | 163 |

| Ostrava group | Exams | Infants |
|---|---|---|
| Normal (code 0) | 278 | 135 |
| ROP (codes 2, 3, 4, 8) | 64 | 18 |
| Other abnormality (10 to 13) | 110 | 40 |
| Excluded (1, 9) | 32 | 14 |

An infant can appear in more than one row.

### Problems found in the files

1. **HVDROPDB `Neo_ROP` has 35 files but only 15 different images.**
2. **`RetCam_Normal/14.png` and `RetCam_ROP/19.png` are the same file** with opposite labels.
3. 97 HVDROPDB classification images also appear in the segmentation set. Do not train on one and test on the other.
4. Shenzhen has 7 groups of identical files, 3 of them with conflicting labels.
5. Ostrava camera and diagnosis are entangled: 93 of 110 "Other" exams are camera 1.
6. Ostrava file names contain the diagnosis code. Never feed a file name to the model.

### Clinical data alone

How well one number separates infants who had ROP from infants who were only ever Normal (AUROC; 0.5 is a coin flip, 1.0 is perfect):

| Dataset | Gestational age | Birth weight |
|---|---|---|
| Ostrava (18 vs 128 infants) | 0.94 | 0.95 |
| Shenzhen (about 370 vs 113 infants) | 0.66 | 0.67 |

On Ostrava, birth details nearly give away the answer, so a fused model there cannot show that the images matter. On Shenzhen the images have to do the work. In Shenzhen "had ROP" includes laser-treated infants.

### Still missing

- Oxygen or respiratory support: in none of the clinical tables I read.
- Zone labels: none found. Without zone and Plus together, the system cannot say whether an eye needs treatment.
- PMA: Ostrava only.
- Smartphone images: none.
- Indian patient-level data with clinical variables: none.

## Tech spec check

| In the briefs | Verdict |
|---|---|
| CNN/ViT image encoder, ~512-D | Realistic. Use EfficientNet-B0 with a 512-D projection layer |
| Clinical MLP and fusion | Realistic. Inputs: GA, birth weight, sex. The gain may be small; report it either way |
| Stage output | Realistic with Shenzhen |
| Plus / Pre-Plus output | Stretch goal, separate model on FARFUM |
| Zone / treatment decision | Not feasible |
| Oxygen as input | Not feasible |
| Image-quality gate | Realistic as rules (blur, exposure, field coverage). No quality labels for a learned one |
| Grad-CAM heatmap | Realistic, but it is coarse and may miss a thin ridge. Call it "model attention" |
| Vector database | Realistic. PostgreSQL + pgvector |
| Similar cases "with known outcomes" | Show their labels; outcome data was not found |
| Longitudinal trajectory | Display past exams using Ostrava (116 infants have 2 or more). No trajectory prediction |
| Hospital system integration | Not feasible. Manual entry |
| Smartphone adapter | Future work only |
| Hardware | RTX 4050 (6 GB) and 15 GB RAM are enough for this model size. 39 GB disk is free. PyTorch is not installed yet |

## Plan (about 10 weeks, adjust to your review dates)

**Weeks 1: data.** Tell your guide about the change. Download Shenzhen and Ostrava, check each licence on its page, remove duplicates and conflicting labels, build one manifest file, split by infant (5-fold plus a held-out test set).

**Weeks 2 to 3: baselines.** Image-only EfficientNet-B0 on Shenzhen with 4 outputs: Normal / Stage 1-2 / Stage 3 / Laser-treated. Clinical-only baseline.

> **Gate at end of week 3.** Target: at least 0.85 sensitivity for "any ROP stage vs Normal" on held-out infants. If missed, drop to 2 outputs (Normal / ROP or treated) and continue. These targets are chosen for this project, not taken from literature.

**Weeks 4 to 5: fusion and testing.** Image vs clinical vs fused comparison. Test on HVDROPDB (Indian) and Ostrava without retraining, and report the drop honestly.

**Weeks 5 to 7: backend.** FastAPI, PostgreSQL + pgvector, retrieval of 3 to 5 cases, quality rules, Grad-CAM, "low confidence, specialist review".

**Weeks 7 to 9: frontend.** New exam, result, similar cases, doctor sign-off, timeline. React, or Streamlit if behind.

**Week 10: wrap-up.** Docker Compose, evaluation report, demo script.

**Only if ahead:** Plus model on FARFUM; ridge overlay from the segmentation masks.

Suggested roles for 4: data and evaluation; model and Grad-CAM; backend and database; frontend and report. Build the app against a dummy model from week 5 so nobody waits for training.

## Not verified

- The Nature and PubMed Central papers blocked automated reading, so class definitions and licences for Shenzhen, FARFUM and HVDROPDB are unchecked. Figshare lists no licence for Shenzhen or FARFUM; it lists CC0 for Ostrava.
- FARFUM images were not downloaded. Its consensus values 1/2/3 are presumed to mean Normal/Pre-Plus/Plus.
- Ostrava images were checked by listing the remote archive and viewing a few samples.
- Camera models and image quality across all of Shenzhen were not audited.
