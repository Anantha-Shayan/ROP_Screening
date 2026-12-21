"""Checks that the model learned the disease and not a shortcut.

    python scripts/sanity.py --run runs/image_s42

Shuffled labels must score near chance. If a trained model still beats chance on
shuffled labels, something is leaking and the headline numbers cannot be trusted.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rop.dataset import ClinicalScaler, make_loader
from rop.metrics import compute_metrics
from rop.model import RopNet
from rop.prepare import LABELS, read_manifest
from rop.train import predict

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--size", type=int, default=384)
    args = ap.parse_args()

    run = Path(args.run)
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    scaler = ClinicalScaler.load(run / "scaler.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    net = RopNet(mode=ckpt["mode"], pretrained=False)
    net.load_state_dict(ckpt["model"])
    net.to(device).eval()

    manifest = read_manifest(ROOT / "data/processed/manifest.csv")
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)
    loader = make_loader(test, ROOT, False, scaler, args.batch_size, args.workers, args.size)
    y, probs = predict(net, loader, device)

    real = compute_metrics(y, probs)
    rng = np.random.default_rng(0)
    shuffled = compute_metrics(rng.permutation(y), probs)

    out = {
        "run": run.name,
        "test_macro_f1": real["macro_f1"],
        "shuffled_label_macro_f1": shuffled["macro_f1"],
        "shuffled_label_any_rop_auroc": shuffled["any_rop_auroc"],
        "chance_accuracy": 1 / len(LABELS),
    }

    # The confident mistakes: where to look for a systematic problem.
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    wrong = np.flatnonzero(pred != y)
    worst = wrong[np.argsort(-conf[wrong])][:10]
    out["most_confident_errors"] = [
        {"image_path": test.loc[int(i), "image_path"],
         "infant_id": test.loc[int(i), "infant_id"],
         "true": LABELS[int(y[i])], "predicted": LABELS[int(pred[i])],
         "confidence": round(float(conf[i]), 3)}
        for i in worst
    ]

    (run / "sanity.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    if shuffled["macro_f1"] > 0.35:
        print("\nWARNING: shuffled labels score well above chance. Investigate a leak.")


if __name__ == "__main__":
    main()
