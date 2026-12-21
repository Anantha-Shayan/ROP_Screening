"""Learn what a normal input looks like, so the demo can refuse photos it should not judge.

    python scripts/build_guard.py --run runs/image_s42

Quality limits come from the training photos. Familiarity limits come from the
validation photos, which the network did not train on. Test photos are not used.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from rop.inference import Guard, Predictor, best_run, measure
from rop.prepare import read_manifest

ROOT = Path(__file__).resolve().parents[1]
REJECT_FACTOR = 1.03  # refuse just beyond the least familiar validation photo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="default: best image run on validation")
    args = ap.parse_args()
    run = Path(args.run) if args.run else best_run(ROOT / "runs")

    df = read_manifest(ROOT / "data/processed/manifest.csv")
    predictor = Predictor(run)

    def look(split):
        ims = []
        for rel in df.loc[df["split"] == split, "image_path"]:
            with Image.open(ROOT / rel) as im:
                ims.append(im.convert("RGB"))
        return predictor.features(ims), [measure(im) for im in ims]

    ref, stats = look("train")
    val, _ = look("val")

    def pct(key, q):
        return float(np.percentile([s[key] for s in stats], q))

    guard = Guard({}, ref)
    dist = np.array([guard.distance(f) for f in val])
    guard.limits = {
        "sharpness_min": pct("sharpness", 1),
        "brightness_min": pct("brightness", 1),
        "brightness_max": pct("brightness", 99),
        "coverage_min": pct("coverage", 0) * 0.9,
        "distance_warn": float(np.percentile(dist, 99)),
        "distance_reject": float(dist.max() * REJECT_FACTOR),
    }
    guard.save(run)
    print(f"{run.name}: {guard.limits}")


if __name__ == "__main__":
    main()
