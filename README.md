# ROP screening (mini project)

Research prototype that helps flag retinopathy of prematurity from infant retinal photos plus
gestational age and birth weight. Not a diagnostic device.

## Setup

Linux and macOS:
```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -e .
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python scripts/get_data.py       # downloads into data/raw (git-ignored)
.venv/bin/python scripts/prepare_data.py   # builds data/processed and docs/data_report.md
.venv/bin/python -m pytest -q
```

Windows (PowerShell):
```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -e .
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe scripts/get_data.py
.\.venv\Scripts\python.exe scripts/prepare_data.py
.\.venv\Scripts\python.exe -m pytest -q
```

Pick the CUDA index that matches your driver; `cu128` suits an RTX 30-series or newer.

## Training

Everything at once (6 runs, roughly 40 minutes on an RTX 3050):
```
python scripts/check_leakage.py                     # gate: no infant or near-duplicate across splits
python scripts/run_all.py --seeds 42 43 44          # trains, evaluates, writes docs/results.md
```

Or one run at a time:
```
python scripts/train.py --mode image  --seed 42     # --mode fusion for the clinical branch
python scripts/evaluate.py --run runs/image_s42     # scores the test split once
python scripts/sanity.py --run runs/image_s42       # shuffled-label and confident-error check
python scripts/report.py                            # writes docs/results.md
```
`runs/` is git-ignored; `docs/results.md` is committed. On a 4 GB card use
`--batch-size 8`. Design notes and what was measured: `docs/phase2-plan.md`.

## Demo

```
.venv/bin/pip install -r requirements-demo.txt
.venv/bin/python scripts/build_guard.py    # once per trained model
.venv/bin/python -m demo.app               # then open http://127.0.0.1:8000
```
Needs trained weights in `runs/` (git-ignored: train them, or copy the folder from the
machine that did). Runs offline, on the GPU if there is one. It uses the image-only run
with the best validation score. What to show and say: `docs/demo-guide.md`.

The input check in `build_guard.py` refuses pictures that are not retinal photos. Its limits
come from training and validation photos only.

## Data (nothing under `data/` is committed)
- **Shenzhen** ROP dataset (Figshare 25514449): training, validation and test. Figshare lists no
  licence for it, so check the paper's terms before sharing the images.
- **HVDROPDB classification** (India): external test only, no patient IDs.

## Using the output
- `data/processed/manifest.csv`: Shenzhen images with `label` (normal, early, stage3, treated),
  `infant_id`, `eye`, `sex`, `ga_weeks`, `bw_g` and `split` (train/val/test, split by infant).
- `data/processed/external.csv`: HVDROPDB images, `label` (normal, rop), `camera`.
- Read manifests with `rop.prepare.read_manifest`, not `pd.read_csv` (it keeps infant IDs like `00095`).
- Never use `source_name` as a model input; it contains the label.
- One birth weight is missing: fill it with the training-set median inside the training code.
- Details: `docs/data_report.md`, `docs/spec.md`.
