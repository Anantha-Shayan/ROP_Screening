# ROP screening (mini project)

Research prototype that helps flag retinopathy of prematurity from infant retinal photos plus
gestational age and birth weight. Not a diagnostic device.

## Setup
```
python3 -m venv .venv
.venv/bin/pip install -r requirements-train.txt && .venv/bin/pip install -e .
.venv/bin/python scripts/get_data.py       # downloads into data/raw (git-ignored)
.venv/bin/python scripts/prepare_data.py   # builds data/processed (git-ignored) and docs/data_report.md
.venv/bin/python -m pytest -q
```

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
