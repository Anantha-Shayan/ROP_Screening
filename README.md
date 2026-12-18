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
```
python scripts/train.py --mode image  --seed 42     # then 43, 44
python scripts/train.py --mode fusion --seed 42
python scripts/evaluate.py --run runs/image_s42     # scores the test split once
python scripts/report.py                            # writes docs/results.md
python scripts/sanity.py --run runs/image_s42       # shuffled-label and error check
```
`runs/` is git-ignored; `docs/results.md` is committed.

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
