"""Fine-tune one model.

    python scripts/train.py --mode image  --seed 42
    python scripts/train.py --mode fusion --seed 42

Writes runs/<mode>_s<seed>/ with best.pt, log.csv, scaler.json and summary.json.
"""
import argparse
import json
from pathlib import Path

import torch

from rop.model import RopNet
from rop.prepare import read_manifest
from rop.train import build_training_data, fit

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["image", "fusion"], default="image")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--run-dir", default=None)
    args = ap.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else ROOT / "runs" / f"{args.mode}_s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(ROOT / "data/processed/manifest.csv")
    data = build_training_data(manifest, ROOT, args.batch_size, args.workers, args.size)
    data["scaler"].save(run_dir / "scaler.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{args.mode} seed {args.seed} on {device} "
          f"({len(data['train_loader'].dataset)} train / "
          f"{len(data['val_loader'].dataset)} val images)", flush=True)

    net = RopNet(mode=args.mode, pretrained=True)
    out = fit(net, data["train_loader"], data["val_loader"], run_dir,
              data["class_weights"], seed=args.seed, epochs=args.epochs, device=device)

    summary = {k: v for k, v in out.items() if k != "history"} | {
        "mode": args.mode, "seed": args.seed, "batch_size": args.batch_size,
        "size": args.size, "device": str(device),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
