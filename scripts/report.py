"""Collect every evaluated run into docs/results.md.

    python scripts/report.py

Reports whatever the runs actually show, including a fusion model that does not help.
"""
import json
import statistics
from pathlib import Path

import numpy as np

from rop.baseline import clinical_only
from rop.prepare import LABELS, read_manifest

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def _fmt(values: list[float]) -> str:
    vals = [v for v in values if v is not None and not np.isnan(v)]
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{statistics.mean(vals):.3f} ± {statistics.pstdev(vals):.3f}"


def main() -> None:
    runs = []
    for p in sorted(RUNS.glob("*/metrics.json")):
        runs.append(json.loads(p.read_text()))
    if not runs:
        raise SystemExit("no runs/*/metrics.json found; run scripts/evaluate.py first")

    manifest = read_manifest(ROOT / "data/processed/manifest.csv")
    base = clinical_only(manifest)

    by_mode: dict[str, list[dict]] = {}
    for r in runs:
        by_mode.setdefault(r["mode"], []).append(r)

    lines = [
        "# Results",
        "",
        "Every number here comes from a `runs/*/metrics.json`. The test split was scored",
        "once per model, after the checkpoint had been chosen on validation data.",
        "",
        "## Test set, image level",
        "",
        "| Model | Seeds | Macro-F1 | Accuracy | Any-ROP AUROC | Any-ROP sensitivity | Any-ROP specificity |",
        "|---|---|---|---|---|---|---|",
        f"| Clinical only (logistic regression) | - | {base['macro_f1']:.3f} | "
        f"{base['accuracy']:.3f} | {base['any_rop_auroc']:.3f} | "
        f"{base['any_rop_sensitivity']:.3f} | {base['any_rop_specificity']:.3f} |",
    ]
    for mode in sorted(by_mode):
        rs = [r["test_image_level"] for r in by_mode[mode]]
        name = "Image only" if mode == "image" else "Image + birth details (fusion)"
        lines.append(
            f"| {name} | {len(rs)} | {_fmt([r['macro_f1'] for r in rs])} | "
            f"{_fmt([r['accuracy'] for r in rs])} | {_fmt([r['any_rop_auroc'] for r in rs])} | "
            f"{_fmt([r['any_rop_sensitivity'] for r in rs])} | "
            f"{_fmt([r['any_rop_specificity'] for r in rs])} |")

    lines += ["", "## Test set, infant level",
              "", "One row per baby: the mean probability over their images.", "",
              "| Model | Seeds | Macro-F1 | Any-ROP AUROC | Any-ROP sensitivity |",
              "|---|---|---|---|---|"]
    for mode in sorted(by_mode):
        rs = [r["test_infant_level"] for r in by_mode[mode]]
        name = "Image only" if mode == "image" else "Image + birth details (fusion)"
        lines.append(f"| {name} | {len(rs)} | {_fmt([r['macro_f1'] for r in rs])} | "
                     f"{_fmt([r['any_rop_auroc'] for r in rs])} | "
                     f"{_fmt([r['any_rop_sensitivity'] for r in rs])} |")

    # Confusion matrix of the run that validated best.
    best = max(runs, key=lambda r: r["val_macro_f1"])
    cm = best["test_image_level"]["confusion"]
    lines += ["", f"## Confusion matrix ({best['run']}, best on validation)", "",
              "Rows are the true label, columns the prediction.", "",
              "| true \\ predicted | " + " | ".join(LABELS) + " |",
              "|---" * (len(LABELS) + 1) + "|"]
    for name, row in zip(LABELS, cm):
        lines.append(f"| **{name}** | " + " | ".join(str(v) for v in row) + " |")

    recall = best["test_image_level"]["per_class_recall"]
    lines += ["", "Recall per class: " +
              ", ".join(f"{n} {r:.2f}" for n, r in zip(LABELS, recall) if r is not None), ""]

    ext = best.get("external_hvdropdb")
    lines += ["## External test (HVDROPDB, India)", ""]
    if isinstance(ext, dict):
        lines += ["| Camera | Images | ROP | Sensitivity | Specificity | AUROC |", "|---|---|---|---|---|---|"]
        for cam, m in ext.items():
            def f(v):
                return "n/a" if v is None else f"{v:.3f}"
            lines.append(f"| {cam} | {m['n']} | {m['n_rop']} | {f(m['sensitivity'])} | "
                         f"{f(m['specificity'])} | {f(m['auroc'])} |")
        lines += ["", "Read the per-camera rows, not the combined one: the Neo camera has far",
                  "fewer ROP images, so a good combined score can come partly from the model",
                  "recognising which camera took the picture.", ""]
    else:
        lines += ["Not available: the HVDROPDB archive is not on this machine, so the model",
                  "has not been tested on images from another hospital.", ""]

    lines += [
        "## What these numbers mean",
        "",
        f"- Chance on four classes is 0.25 accuracy. The clinical-only baseline reaches "
        f"{base['any_rop_auroc']:.2f} any-ROP AUROC, so birth details alone carry some signal.",
        "- Compare fusion against image-only on the same seeds. If the gap is inside the",
        "  seed-to-seed spread, the birth details added nothing measurable, which is a real",
        "  result and worth saying plainly.",
        "- Infant-level numbers are the ones a clinician cares about: a baby is screened, not",
        "  a photograph.",
        "",
        "## What this does not show",
        "",
        "- One hospital's images, collected retrospectively.",
        "- A small test set: 156 images from 68 infants, so the intervals are wide.",
        "- No zone and no plus disease, which drive real treatment decisions.",
        "- Stage 1 and stage 2 are merged into one `early` class.",
        "- This is a prototype for a class project, not a diagnostic device.",
        "",
    ]

    out = ROOT / "docs/results.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
