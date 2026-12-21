"""Score a finished run on the test split and export embeddings.

    python scripts/evaluate.py --run runs/image_s42

The test split is scored once, after training has chosen its checkpoint on val.
Writes metrics.json, preds.csv, embeddings.npy and embeddings_index.csv into the run.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rop.dataset import ClinicalScaler, make_loader
from rop.metrics import aggregate_by_infant, bootstrap_ci, compute_metrics
from rop.model import RopNet
from rop.prepare import LABELS, read_manifest
from rop.train import predict

ROOT = Path(__file__).resolve().parents[1]
CI_METRICS = ("macro_f1", "accuracy", "any_rop_sensitivity", "any_rop_specificity", "any_rop_auroc")


def _with_ci(y, probs, infants, by_infant, boots, seed):
    m = compute_metrics(y, probs)
    for name in CI_METRICS:
        lo, hi = bootstrap_ci(y, probs, infants, name, n=boots, seed=seed, by_infant=by_infant)
        m[f"{name}_ci95"] = [lo, hi]
    return m


def evaluate_external(net, device, scaler, batch_size, workers, size) -> dict | None:
    """HVDROPDB is normal vs rop only, so it is scored as any-ROP."""
    path = ROOT / "data/processed/external.csv"
    if not path.exists():
        return None
    ext = read_manifest(path)
    for col in ("ga_weeks", "bw_g", "sex"):
        ext[col] = np.nan  # no clinical data in this set
    loader = make_loader(ext.assign(label="normal"), ROOT, False, scaler,
                         batch_size, workers, size)
    _, probs = predict(net, loader, device)

    truth = (ext["label"] == "rop").to_numpy()
    score = 1.0 - probs[:, 0]
    pred_rop = probs.argmax(axis=1) > 0
    out = {}
    for camera in ["all", *sorted(ext["camera"].unique())]:
        m = np.ones(len(ext), bool) if camera == "all" else (ext["camera"] == camera).to_numpy()
        t, p, s = truth[m], pred_rop[m], score[m]
        from sklearn.metrics import roc_auc_score
        out[camera] = {
            "n": int(m.sum()),
            "n_rop": int(t.sum()),
            "sensitivity": float(p[t].mean()) if t.any() else None,
            "specificity": float((~p[~t]).mean()) if (~t).any() else None,
            "auroc": float(roc_auc_score(t, s)) if len(np.unique(t)) == 2 else None,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--bootstrap", type=int, default=1000)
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

    metrics = {
        "run": run.name,
        "mode": ckpt["mode"],
        "best_epoch": ckpt["epoch"],
        "val_macro_f1": ckpt["val_macro_f1"],
        "labels": list(LABELS),
        "test_image_level": _with_ci(y, probs, test["infant_id"], False, args.bootstrap, 0),
    }
    # aggregate_by_infant returns one row per infant, ordered by sorted infant id, so the
    # id array for the bootstrap must be that same list, not the image-level column.
    yi, pi = aggregate_by_infant(y, probs, test["infant_id"])
    infant_ids = sorted(test["infant_id"].unique())
    assert len(infant_ids) == len(yi), "infant rows and ids are out of step"
    metrics["test_infant_level"] = _with_ci(yi, pi, infant_ids, False, args.bootstrap, 0)

    ext = evaluate_external(net, device, scaler, args.batch_size, args.workers, args.size)
    metrics["external_hvdropdb"] = ext if ext else "not available on this machine"

    preds = test[["image_path", "infant_id", "label", "split"]].copy()
    preds["predicted"] = [LABELS[i] for i in probs.argmax(axis=1)]
    for j, name in enumerate(LABELS):
        preds[f"p_{name}"] = probs[:, j]
    preds.to_csv(run / "preds.csv", index=False)

    # Embeddings for every image, for similar-case search in the demo.
    all_loader = make_loader(manifest, ROOT, False, scaler, args.batch_size, args.workers, args.size)
    _, _, emb = predict(net, all_loader, device, return_embeddings=True)
    np.save(run / "embeddings.npy", emb)
    manifest[["image_path", "infant_id", "label", "split"]].to_csv(
        run / "embeddings_index.csv", index=False)

    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))
    t = metrics["test_image_level"]
    print(f"{run.name}: test macro-F1 {t['macro_f1']:.3f} "
          f"CI {t['macro_f1_ci95'][0]:.3f}-{t['macro_f1_ci95'][1]:.3f}, "
          f"any-ROP AUROC {t['any_rop_auroc']:.3f}")


if __name__ == "__main__":
    main()
