# Results

Every number here comes from a `runs/*/metrics.json`. The test split was scored
once per model, after the checkpoint had been chosen on validation data.

## Test set, image level

| Model | Seeds | Macro-F1 | Accuracy | Any-ROP AUROC | Any-ROP sensitivity | Any-ROP specificity |
|---|---|---|---|---|---|---|
| Clinical only (logistic regression) | - | 0.219 | 0.333 | 0.405 | 0.820 | 0.147 |
| Image + birth details (fusion) | 3 | 0.941 ± 0.009 | 0.944 ± 0.008 | 1.000 ± 0.001 | 0.967 ± 0.024 | 1.000 ± 0.000 |
| Image only | 3 | 0.936 ± 0.007 | 0.940 ± 0.006 | 1.000 ± 0.000 | 0.973 ± 0.015 | 1.000 ± 0.000 |

## Test set, infant level

One row per baby: the mean probability over their images, against the most
severe label among those images. The four-class score is usually *lower* here
than image level, and that is expected rather than a fault: a baby whose eyes
show both early and stage 3 counts as stage 3, while averaging the
probabilities pulls the prediction back towards early. The any-ROP numbers are
unaffected by that blurring and are the ones to quote for screening.

| Model | Seeds | Macro-F1 | Any-ROP AUROC | Any-ROP sensitivity |
|---|---|---|---|---|
| Image + birth details (fusion) | 3 | 0.876 ± 0.012 | 0.999 ± 0.002 | 0.942 ± 0.000 |
| Image only | 3 | 0.842 ± 0.023 | 1.000 ± 0.000 | 0.936 ± 0.009 |

## Confusion matrix (image_s44, best on validation)

Rows are the true label, columns the prediction.

| true \ predicted | normal | early | stage3 | treated |
|---|---|---|---|---|
| **normal** | 34 | 0 | 0 | 0 |
| **early** | 2 | 31 | 3 | 0 |
| **stage3** | 0 | 2 | 35 | 0 |
| **treated** | 0 | 0 | 1 | 48 |

Recall per class: normal 1.00, early 0.86, stage3 0.95, treated 0.98

## External test (HVDROPDB, India)

Photos from another hospital, never used for training or for choosing a model.
This set only records ROP or normal, so it is scored as any-ROP. Mean and spread
over seeds. The fusion model gets training-average birth details here, because
this set has none.

| Model | Camera | Images | ROP | Sensitivity | Specificity | AUROC |
|---|---|---|---|---|---|---|
| Image only | all | 163 | 64 | 0.719 ± 0.080 | 0.939 ± 0.016 | 0.956 ± 0.014 |
| Image only | neo | 65 | 15 | 0.689 ± 0.113 | 0.973 ± 0.009 | 0.951 ± 0.028 |
| Image only | retcam | 98 | 49 | 0.728 ± 0.077 | 0.905 ± 0.025 | 0.947 ± 0.022 |
| Fusion | all | 163 | 64 | 0.740 ± 0.027 | 0.926 ± 0.027 | 0.954 ± 0.019 |
| Fusion | neo | 65 | 15 | 0.778 ± 0.063 | 0.960 ± 0.043 | 0.959 ± 0.015 |
| Fusion | retcam | 98 | 49 | 0.728 ± 0.025 | 0.891 ± 0.010 | 0.948 ± 0.017 |

Read the per-camera rows as well as the combined one: the Neo camera has far
fewer ROP images, so a combined score can partly reflect which camera took
the picture.

## How much signal the birth details carry, by split

Birth weight alone, one row per infant, separating ROP from normal.

| Split | Infants | ROP | AUROC birth weight | AUROC gestational age | Mean BW normal (g) | Mean BW ROP (g) |
|---|---|---|---|---|---|---|
| train | 343 | 253 | 0.690 | 0.688 | 1485 | 1180 |
| val | 70 | 53 | 0.714 | 0.727 | 1455 | 1146 |
| test | 67 | 49 | 0.497 | 0.447 | 1209 | 1223 |
| all | 480 | 355 | 0.665 | 0.658 | 1441 | 1181 |

**This matters for the fusion result.** Birth weight separates ROP from
normal across the dataset as a whole, but not inside the test split, where
the healthy infants happen to be unusually small. Birth weight therefore
has little to contribute on this test split, whichever way the fusion
comparison lands. The split was stratified on diagnosis, not birth weight.


## Does adding the birth details help?

Macro-F1 on the test split: image only 0.936, fusion 0.941, a difference of +0.005. The widest seed-to-seed spread is 0.009.

The gap is inside the seed-to-seed spread, so these runs do not show that
the birth details add anything measurable. That is a real result, not a
failure, and it is worth saying plainly.

## What these numbers mean

- Chance on four classes is 0.25 accuracy. The clinical-only baseline reaches 0.40 any-ROP AUROC on the test split.
- Compare fusion against image-only on the same seeds. If the gap is inside the
  seed-to-seed spread, the birth details added nothing measurable, which is a real
  result and worth saying plainly.
- Infant-level numbers are the ones a clinician cares about: a baby is screened, not
  a photograph.

## What this does not show

- **The scores are very high, and that is itself worth questioning.** They come
  from one centre's curated, retrospective collection, where the four classes are
  visually distinct and laser scars in particular are unmistakable. Infant-level
  separation was checked (no baby is in two splits) and so was near-duplicate
  leakage (a 256-bit difference hash found no pair within Hamming distance 8,
  across splits or within an infant), and shuffled labels score at chance. So the
  result is not an artefact of leakage. It is a measure of how separable *this*
  dataset is, which is not the same as how hard real screening is.
- The external test above is small, and it only records ROP or normal, so staging
  has not been checked on another hospital's images.
- Training images come from one hospital, collected retrospectively.
- A small test set: 156 images from 68 infants, so the intervals are wide.
- No zone and no plus disease, which drive real treatment decisions.
- Stage 1 and stage 2 are merged into one `early` class.
- This is a prototype for a class project, not a diagnostic device.
