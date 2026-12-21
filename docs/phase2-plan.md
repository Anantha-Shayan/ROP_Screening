# Phase 2: fine-tuning

What was built, the choices behind it, and what was measured on this machine.
Phase 1 (`docs/phase1-plan.md`) produced the manifests this phase reads.

## Goal

Fine-tune an ImageNet-pretrained EfficientNet-B0 on the Shenzhen images and answer
the two questions a panel will ask: does it work on babies it has never seen, and do
the birth details add anything on top of the photographs.

## Architecture

```
image -> EfficientNet-B0 -> avgpool -> Linear(1280, 512) + ReLU + Dropout(0.3)   = embedding
                                                                                      |
fusion only: [ga, bw, sex] -> Linear(3, 16) + ReLU ----------------------------> concat
                                                                                      |
                                                                                 Linear -> 4 classes
```

The embedding is image-only in both modes, so similar-case search behaves identically
whichever model the demo loads.

Training runs in two stages: the backbone frozen while the new head settles, then the
whole network at a low backbone rate.

## Decisions

| Decision | Choice | Why |
|---|---|---|
| Input size | 384 px, as prepared | Ridge and vessel detail matters; it fits in 4 GB at batch 8 |
| Batch size | 8 | Measured: peak 1.15 GB, leaving room for other apps on a 4 GB card |
| Augmentation | flips, rotation ±30°, brightness/contrast ±15%, crop scale 0.8–1.0 | Rotations are natural for fundus photos. Colour is left nearly alone, because colour differs between cameras and must not become a cue |
| Loss | Cross-entropy, label smoothing 0.1, inverse-frequency class weights | Classes are fairly even; the weights are cheap insurance |
| Optimiser | AdamW, weight decay 1e-4, cosine schedule, mixed precision | Standard and stable |
| Stage A | 3 epochs, backbone frozen, head lr 1e-3 | Settles the new head before touching pretrained layers |
| Stage B | up to 17 more epochs, backbone lr 1e-4, head lr 1e-3, stop after 5 epochs with no val gain | The low backbone rate protects the pretrained features |
| Seeds | 42, 43, 44 | The test set is small, so one run's score could be luck |
| Checkpoint | best val macro-F1 | Test is scored once, afterwards, and never tuned on |
| "Any ROP" | early, stage3 and treated are positive | A laser-treated eye had ROP |
| Infant-level result | mean of the probabilities over a baby's images | A clinician screens a baby, not a photograph |
| Intervals | bootstrap over infants, 1,000 resamples | Honest about a 68-infant test set |

## What was measured on this machine

An RTX 3050 Laptop with 4 GB, not the 6 GB card the earlier plan assumed.

- **`channels_last` made the model about 5x slower**, so it is off. Measured for
  EfficientNet-B0 forward+backward with AMP: 81 ms in NCHW against 403 ms in
  channels_last at 224 px, and 81 ms against 595 ms at 384 px. This is the opposite of
  the usual advice and is why the code says so in a comment.
- **`cudnn.benchmark` is off.** The final batch of an epoch is a different size, which
  makes it re-tune every epoch.
- The GPU itself is healthy: 13.5 TFLOP/s fp16 matmul.
- About 12–14 s per epoch in stage B, so a full run takes 3–5 minutes. The first epoch
  looks much slower because the dataloader workers and cuDNN are warming up.

## Leakage checks

- No infant appears in two splits (tested on the real manifest).
- Clinical values are standardised with training-set statistics only, and the one
  missing birth weight is filled with the training median (tested).
- `source_name` holds the label and is never fed to a model.
- The 512-D embedding does not see clinical input, even in fusion mode (tested).
- Near-duplicate images were searched for across splits with a 256-bit difference hash:
  **no pairs within Hamming distance 8**, in or across infants. Phase 1 removed exact
  byte duplicates; this confirms there are no near-identical frames either.

## A finding that changes how the fusion result must be read

Birth weight separates ROP from normal infants across the dataset as a whole
(AUROC 0.67), and inside train (0.69) and val (0.71). **Inside the test split it is
0.50, pure chance.** The healthy infants who landed in the test split happen to be
unusually small: they average 1,169 g against 1,466 g in train.

The split was stratified on diagnosis, not on birth weight, so this is luck rather
than a bug. It matters because the clinical branch has nothing to contribute on the
test split, so a fusion model that fails to beat the image-only model there is not
evidence that fusion is a bad idea. The split was not changed in response to this,
because choosing a split after seeing what it contains is a form of peeking.

## Files

| File | Holds |
|---|---|
| `src/rop/dataset.py` | `ClinicalScaler`, `RopDataset`, `make_loader`, `class_weights` |
| `src/rop/model.py` | `RopNet` |
| `src/rop/metrics.py` | `compute_metrics`, `aggregate_by_infant`, `bootstrap_ci` |
| `src/rop/train.py` | `build_training_data`, `fit`, `select_best`, `predict` |
| `src/rop/baseline.py` | clinical-only logistic regression, signal-by-split table |
| `scripts/train.py` | one run, into `runs/<mode>_s<seed>/` |
| `scripts/evaluate.py` | test and external scores, embeddings export |
| `scripts/report.py` | aggregates runs into `docs/results.md` |
| `scripts/sanity.py` | shuffled-label check and the confident mistakes |

## Not done

- **The external test set is missing.** HVDROPDB needs a local `.rar` that is not on
  this machine, so the model has not been checked on another hospital's images. This is
  the single biggest gap: every number comes from one centre. `scripts/get_data.py`
  will pick the archive up from `ROP_HVDROPDB_RAR` or the Desktop folder if it is
  restored, and `scripts/evaluate.py` scores it automatically once present.
- No zone and no plus disease, which are what drive real treatment decisions.
- Stage 1 and stage 2 are merged into one `early` class.
