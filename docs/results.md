# Results

Every number here comes from a `runs/*/metrics.json`. The test split was scored
once per model, after the checkpoint had been chosen on validation data.

## Test set, image level

| Model | Seeds | Macro-F1 | Accuracy | Any-ROP AUROC | Any-ROP sensitivity | Any-ROP specificity |
|---|---|---|---|---|---|---|
| Clinical only (logistic regression) | - | 0.219 | 0.333 | 0.405 | 0.820 | 0.147 |
| Image + birth details (fusion) | 3 | 0.959 ± 0.005 | 0.962 ± 0.005 | 1.000 ± 0.000 | 0.984 ± 0.007 | 1.000 ± 0.000 |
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
| Image + birth details (fusion) | 3 | 0.869 ± 0.008 | 1.000 ± 0.000 | 0.942 ± 0.000 |
| Image only | 3 | 0.853 ± 0.009 | 1.000 ± 0.000 | 0.936 ± 0.009 |

## Confusion matrix (fusion_s44, best on validation)

Rows are the true label, columns the prediction.

| true \ predicted | normal | early | stage3 | treated |
|---|---|---|---|---|
| **normal** | 34 | 0 | 0 | 0 |
| **early** | 1 | 34 | 1 | 0 |
| **stage3** | 0 | 4 | 33 | 0 |
| **treated** | 1 | 0 | 0 | 48 |

Recall per class: normal 1.00, early 0.94, stage3 0.89, treated 0.98

## External test (HVDROPDB, India)

Not available: the HVDROPDB archive is not on this machine, so the model
has not been tested on images from another hospital.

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

Macro-F1 on the test split: image only 0.940, fusion 0.959, a difference of +0.019. The widest seed-to-seed spread is 0.023.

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
- The external test on another hospital's images is the check that would settle
  this, and it has not been run: the HVDROPDB archive is not on this machine.
- One hospital's images, collected retrospectively.
- A small test set: 156 images from 68 infants, so the intervals are wide.
- No zone and no plus disease, which drive real treatment decisions.
- Stage 1 and stage 2 are merged into one `early` class.
- This is a prototype for a class project, not a diagnostic device.
