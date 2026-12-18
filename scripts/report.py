"""Collect every evaluated run into docs/results.md.

    python scripts/report.py

Reports whatever the runs actually show, including a fusion model that does not help.
"""
import json
import statistics
from pathlib import Path

import numpy as np

from rop.baseline import clinical_only, clinical_signal_by_split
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
        runs.append(json.loads(p.read_text(encoding="utf-8")))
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
              "",
              "One row per baby: the mean probability over their images, against the most",
              "severe label among those images. The four-class score is usually *lower* here",
              "than image level, and that is expected rather than a fault: a baby whose eyes",
              "show both early and stage 3 counts as stage 3, while averaging the",
              "probabilities pulls the prediction back towards early. The any-ROP numbers are",
              "unaffected by that blurring and are the ones to quote for screening.", "",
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

    sig = clinical_signal_by_split(manifest)
    lines += ["## How much signal the birth details carry, by split", "",
              "Birth weight alone, one row per infant, separating ROP from normal.", "",
              "| Split | Infants | ROP | AUROC birth weight | AUROC gestational age | Mean BW normal (g) | Mean BW ROP (g) |",
              "|---|---|---|---|---|---|---|"]
    for _, r in sig.iterrows():
        lines.append(f"| {r['split']} | {r['infants']} | {r['rop_infants']} | "
                     f"{r['auroc_birth_weight']:.3f} | {r['auroc_gestational_age']:.3f} | "
                     f"{r['mean_bw_normal']} | {r['mean_bw_rop']} |")
    test_auc = sig.loc[sig["split"] == "test", "auroc_birth_weight"]
    if len(test_auc) and test_auc.iloc[0] < 0.55:
        lines += ["", "**This matters for the fusion result.** Birth weight separates ROP from",
                  "normal across the dataset as a whole, but not inside the test split, where",
                  "the healthy infants happen to be unusually small. The clinical branch",
                  "therefore has nothing to contribute on the test split, so a fusion model",
                  "that fails to beat the image-only model here is not evidence that fusion is",
                  "a bad idea. The split was stratified on diagnosis, not on birth weight.", ""]

    lines += [
        "## What these numbers mean",
        "",
        f"- Chance on four classes is 0.25 accuracy. The clinical-only baseline reaches "
        f"{base['any_rop_auroc']:.2f} any-ROP AUROC on the test split.",
        "- Compare fusion against image-only on the same seeds. If the gap is inside the",
        "  seed-to-seed spread, the birth details added nothing measurable, which is a real",
        "  result and worth saying plainly.",
        "- Infant-level numbers are the ones a clinician cares about: a baby is screened, not",
        "  a photograph.",
        "",
        "## What this does not show",
        "",
        "- **The scores are very high, and that is itself worth questioning.** They come",
        "  from one centre's curated, retrospective collection, where the four classes are",
        "  visually distinct and laser scars in particular are unmistakable. Infant-level",
        "  separation was checked (no baby is in two splits) and so was near-duplicate",
        "  leakage (a 256-bit difference hash found no pair within Hamming distance 8,",
        "  across splits or within an infant), and shuffled labels score at chance. So the",
        "  result is not an artefact of leakage. It is a measure of how separable *this*",
        "  dataset is, which is not the same as how hard real screening is.",
        "- The external test on another hospital's images is the check that would settle",
        "  this, and it has not been run: the HVDROPDB archive is not on this machine.",
        "- One hospital's images, collected retrospectively.",
        f"- A small test set: {base['n']} images from "
        f"{manifest[manifest.split == 'test'].infant_id.nunique()} infants, so the intervals are wide.",
        "- No zone and no plus disease, which drive real treatment decisions.",
        "- Stage 1 and stage 2 are merged into one `early` class.",
        "- This is a prototype for a class project, not a diagnostic device.",
        "",
    ]

    out = ROOT / "docs/results.md"
    # Explicit UTF-8: on Windows write_text defaults to the locale encoding, which
    # writes the +/- sign as a byte that is not valid UTF-8.
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
