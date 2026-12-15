# ROP Screening: Phase 1 (Dataset Preparation) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (recommended here) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

## Context

You chose approach 1 (Shenzhen as main data) and have 3 days until the presentation, so this is rapid prototyping. Phase 1 turns the raw downloads into a clean, leak-free, train-ready dataset inside a new repo. It should take a few hours of day 1, not all of it.

**Goal:** a new repo `~/Projects/rop-screening` where one command produces labelled, de-duplicated, infant-split 384×384 images.

**Architecture:** download scripts fill `data/raw/` (never committed). One small module builds manifests (CSV) and processed images in `data/processed/`. Training in Phase 2 reads only the manifests.

**Tech stack:** Python 3.14 venv, pandas, openpyxl, Pillow, scikit-learn, pytest; PyTorch + torchvision installed now for Phase 2.

**Spec:** `~/Desktop/ROP Mini Project/ROP_Feasibility_and_Plan.md` (copied into the repo as `docs/spec.md`).

### Which data goes in

| Dataset | In the repo? | Why |
|---|---|---|
| Shenzhen (203 MB) | Yes | Training, validation, test |
| HVDROPDB classification (198 MB, you have it) | Yes | External test on Indian images |
| Ostrava (2.7 GB) | **No** | Only needed for the timeline feature, which does not fit 3 days. This drops the second-hospital test on Ostrava too |
| FARFUM, HVDROPDB segmentation | **No** | Stretch goals |

## Global Constraints

- Repo: `~/Projects/rop-screening`, branch `main`, local only. No GitHub remote or push.
- Nothing under `data/` is committed (Figshare lists no licence for Shenzhen).
- The original folder `~/Desktop/ROP Mini Project` is read, never modified.
- Labels, in this order: `normal`, `early` (stage 1-2), `stage3`, `treated` (laser scars).
- Splits are by infant; seed 42.
- Processed images: 384×384 RGB JPEG, quality 95.
- Commits end with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.

## Review Focus

1. The same infant in two splits (inflates scores). Tested in Task 3.
2. The same picture under two labels or two infant IDs. Tested in Task 3.
3. A missing birth weight (1 infant has none): stays empty, never 0. Tested in Task 3.
4. A truncated or changed download: checksum mismatch stops with an error. Tested in Task 2.
5. Image with almost no black border, or fully black: cropping must not crash. Tested in Task 4.

## Files

```
rop-screening/
  README.md  .gitignore  pyproject.toml  requirements.txt  requirements-train.txt
  docs/            spec.md, the two briefs, plan copy, data_report.md
  scripts/         get_data.py, prepare_data.py
  src/rop/         __init__.py, download.py, prepare.py, images.py
  tests/           test_download.py, test_prepare.py, test_images.py
  data/raw/        shenzhen/, hvdropdb/          (git-ignored)
  data/processed/  manifest.csv, external.csv, dropped.csv, images/  (git-ignored)
```

---

### Task 1: Repo and environment

**Files:** Create `.gitignore` (`data/`, `.venv/`, `__pycache__/`, `*.pt`), `pyproject.toml` (package `rop` from `src/`), `requirements.txt` (numpy, pandas, openpyxl, pillow, scikit-learn, pytest), `requirements-train.txt` (torch, torchvision), `README.md`, `docs/`.

- [ ] Confirm `~/Projects/rop-screening` does not exist (it did not when checked), then `git init -b main`.
- [ ] Create the files above; copy the spec, both `.docx` briefs and this plan into `docs/`.
- [ ] `python3 -m venv .venv`, install `requirements.txt` and `pip install -e .`.
- [ ] Start the `requirements-train.txt` install in the background (several GB; 39 GB free). Then check `torch.cuda.is_available()` prints `True`. If there is no Python 3.14 GPU build, report it before trying another Python version.
- [ ] Commit: `chore: scaffold rop-screening`.

### Task 2: Get the data

**Files:** `src/rop/download.py`, `scripts/get_data.py`, `tests/test_download.py`

**Produces:** `fetch(url: str, dest: Path, md5: str) -> Path` (skips the download if `dest` already matches; raises `ValueError` on mismatch and leaves no file at `dest`).

Sources:
- `https://ndownloader.figshare.com/files/65156070` → `data/raw/shenzhen/dataset.zip`, md5 `a7ec637edf420aafbaaaee220282487f`
- `https://ndownloader.figshare.com/files/65156304` → `data/raw/shenzhen/info.xlsx`, md5 `beaf83075667f0929d46c3de2eaf454b`
- `~/Desktop/ROP Mini Project/HVDROPDB_RetCam_Neo_Classification.rar` → `data/raw/hvdropdb/`, extracted with `unar`

- [ ] Write tests `test_fetch_skips_when_checksum_matches` and `test_fetch_rejects_bad_checksum` (use `file://` URLs in `tmp_path`); run, expect failure.
- [ ] Implement `fetch` and `get_data.py` (download, unzip, unrar). Copy the already-downloaded Shenzhen files from the scratch folder first if still present.
- [ ] Run tests (pass) and the script; expect 1,099 Shenzhen images and 185 HVDROPDB images.
- [ ] Commit: `feat: dataset download with checksums`.

### Task 3: Manifest, labels, de-duplication, split

**Files:** `src/rop/prepare.py`, `tests/test_prepare.py`

**Produces:**
- `LABELS = ("normal", "early", "stage3", "treated")`
- `label_from_name(img_name: str) -> str` (`Normal_*`→normal, `Stage_1_ROP_*`/`Stage_2_ROP_*`→early, `Stage_3_ROP_*`→stage3, `laser_scars_*`→treated; else `ValueError`)
- `load_shenzhen(xlsx: Path, image_root: Path) -> DataFrame` with columns `image_path, img_name, infant_id (str, leading zeros kept), eye, label, sex, ga_weeks (weeks + days/7), bw_g`
- `drop_duplicates(df) -> tuple[DataFrame, DataFrame]` (kept, dropped with `reason`): identical file bytes with one label keep the first by name; with conflicting labels drop all copies
- `assign_split(df, seed: int = 42) -> DataFrame` adding `split`: `StratifiedGroupKFold(n_splits=7)` on label, grouped by `infant_id`; fold 0 `test`, fold 1 `val`, rest `train`

Sheet 1 of `info.xlsx` has `ID, img_name, eye`; sheet 2 has `ID, Gender, Gestational age at birth(week), …(day), Birth weight(g)`.

- [ ] Write failing tests on tiny synthetic data:
  - `test_label_mapping` (all five name patterns, plus unknown raises)
  - `test_same_label_duplicate_keeps_one`
  - `test_conflicting_duplicate_drops_both`
  - `test_missing_birth_weight_is_nan`
  - `test_split_has_no_shared_infant` (`df.groupby("infant_id").split.nunique().max() == 1`)
  - `test_every_split_has_every_label`
- [ ] Implement; run tests, expect pass.
- [ ] Commit: `feat: manifest with dedup and infant-level split`.

### Task 4: Image preprocessing and external test set

**Files:** `src/rop/images.py`, `scripts/prepare_data.py`, `tests/test_images.py`; add `load_hvdropdb` to `src/rop/prepare.py`

**Produces:**
- `preprocess_image(src: Path, dst: Path, size: int = 384) -> None`: crop to the non-black bounding box (pixel max > 15), pad to square with black, resize
- `load_hvdropdb(root: Path) -> DataFrame` with `image_path, label ("normal"|"rop"), camera ("retcam"|"neo")`, de-duplicated with the same rules as Task 3
- `prepare_data.py` writes `manifest.csv`, `external.csv`, `dropped.csv`, `images/`; `image_path` in the CSVs is the processed file, relative to the repo root. Source folder names must not appear in processed file names (use `sz_0001.jpg`, `hv_0001.jpg`), so labels cannot leak through names.

- [ ] Write failing tests `test_crop_removes_black_border`, `test_all_black_image_does_not_crash`, `test_output_is_square_384`, `test_hvdropdb_conflict_dropped`.
- [ ] Implement; run tests, expect pass.
- [ ] Run `python scripts/prepare_data.py`. Expect **1,090 images from 482 infants** (normal 236, early 253, stage3 259, treated 342) and **163 external images** (normal 99, rop 64). Any other number: stop and find out why.
- [ ] Commit: `feat: processed images and external test set`.

### Task 5: Data report

**Files:** `docs/data_report.md`, `README.md`

- [ ] Have `prepare_data.py` print and write images and infants per split and class, mean GA and birth weight per class, and what was dropped and why.
- [ ] Make a contact sheet of processed images per class (`data/processed/sheet.jpg`) and look at it for bad crops.
- [ ] README: setup (3 commands), data sources, licence warning, what is git-ignored.
- [ ] Full check from the repo root: `pytest -q` passes; `git status` clean; `git ls-files | grep '^data/'` prints nothing.
- [ ] Commit: `docs: data report`. This report is also a slide for your presentation.

---

## After Phase 1 (planned separately; shown so you can object now)

To fit 3 days I propose cutting PostgreSQL/pgvector, FastAPI, React, Docker and the timeline from the demo and presenting them as future work.

| Day | Work |
|---|---|
| 1 | Phase 1, then start the image model training |
| 2 | Clinical fusion, test results, Streamlit demo with similar cases (in memory) |
| 3 | Heatmap, slides, rehearsal |
