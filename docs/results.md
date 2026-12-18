# Results

Every number here comes from a `runs/*/metrics.json`. The test split was scored
once per model, after the checkpoint had been chosen on validation data.

## Test set, image level

| Model | Seeds | Macro-F1 | Accuracy | Any-ROP AUROC | Any-ROP sensitivity | Any-ROP specificity |
|---|---|---|---|---|---|---|
| Clinical only (logistic regression) | - | 0.216 | 0.327 | 0.405 | 0.795 | 0.147 |
| Image + birth details (fusion) | 3 | 0.945 ± 0.010 | 0.949 ± 0.009 | 0.999 ± 0.001 | 0.970 ± 0.017 | 1.000 ± 0.000 |
| Image only | 3 | 0.940 ± 0.023 | 0.944 ± 0.020 | 1.000 ± 0.000 | 0.973 ± 0.027 | 1.000 ± 0.000 |

## Test set, infant level

One row per baby: the mean probability over their images, against the most
severe label among those images. The four-class score is usually *lower* here
than image level, and that is expected rather than a fault: a baby whose eyes
show both early and stage 3 counts as stage 3, while averaging the
probabilities pulls the prediction back towards early. The any-ROP numbers are
unaffected by that blurring and are the ones to quote for screening.

| Model | Seeds | Macro-F1 | Any-ROP AUROC | Any-ROP sensitivity |
|---|---|---|---|---|
| Image + birth details (fusion) | 3 | 0.871 ± 0.015 | 0.999 ± 0.002 | 0.942 ± 0.000 |
| Image only | 3 | 0.853 ± 0.009 | 1.000 ± 0.000 | 0.936 ± 0.009 |

## Confusion matrix (fusion_s44, best on validation)

Rows are the true label, columns the prediction.

| true \ predicted | normal | early | stage3 | treated |
|---|---|---|---|---|
| **normal** | 34 | 0 | 0 | 0 |
| **early** | 3 | 32 | 1 | 0 |
| **stage3** | 0 | 4 | 33 | 0 |
| **treated** | 1 | 0 | 0 | 48 |

Recall per class: normal 1.00, early 0.89, stage3 0.89, treated 0.98

## External test (HVDROPDB, India)

Not available: the HVDROPDB archive is not on this machine, so the model
has not been tested on images from another hospital.

## How much signal the birth details carry, by split

Birth weight alone, one row per infant, separating ROP from normal.

| Split | Infants | ROP | AUROC birth weight | AUROC gestational age | Mean BW normal (g) | Mean BW ROP (g) |
|---|---|---|---|---|---|---|
| train | 344 | 254 | 0.691 | 0.689 | 1485 | 1176 |
| val | 70 | 53 | 0.714 | 0.727 | 1455 | 1146 |
| test | 67 | 49 | 0.497 | 0.447 | 1209 | 1223 |
| all | 481 | 356 | 0.666 | 0.658 | 1441 | 1178 |

**This matters for the fusion result.** Birth weight separates ROP from
normal across the dataset as a whole, but not inside the test split, where
the healthy infants happen to be unusually small. The clinical branch
therefore has nothing to contribute on the test split, so a fusion model
that fails to beat the image-only model here is not evidence that fusion is
a bad idea. The split was stratified on diagnosis, not on birth weight.

## What these numbers mean

- Chance on four classes is 0.25 accuracy. The clinical-only baseline reaches 0.41 any-ROP AUROC on the test split.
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
- The external test on another hospital's images is the check that would settle
  this, and it has not been run: the HVDROPDB archive is not on this machine.
- One hospital's images, collected retrospectively.
- A small test set: 156 images from 68 infants, so the intervals are wide.
- No zone and no plus disease, which drive real treatment decisions.
- Stage 1 and stage 2 are merged into one `early` class.
- This is a prototype for a class project, not a diagnostic device.
