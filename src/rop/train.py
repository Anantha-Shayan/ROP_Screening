"""Two-stage fine-tuning: train the new head, then the whole network at a low rate.

Both the image-only and the fusion model go through this one function, so a
difference between them is a difference in the model and not in the recipe.
"""
from __future__ import annotations

import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rop.metrics import compute_metrics

STAGE_A_EPOCHS = 3
STAGE_A_HEAD_LR = 1e-3
STAGE_B_BACKBONE_LR = 1e-4
STAGE_B_HEAD_LR = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
PATIENCE = 5


def build_training_data(manifest: "pd.DataFrame", root: Path, batch_size: int = 16,
                        num_workers: int = 4, size: int = 384):
    """Train and val loaders, the scaler and class weights. Test rows are dropped here
    so no later step can reach them by accident."""
    from rop.dataset import ClinicalScaler, class_weights, make_loader

    train_df = manifest[manifest["split"] == "train"]
    val_df = manifest[manifest["split"] == "val"]
    if train_df.empty or val_df.empty:
        raise ValueError("manifest has no train or no val rows")

    scaler = ClinicalScaler.fit(train_df)
    return {
        "train_loader": make_loader(train_df, root, True, scaler, batch_size, num_workers, size),
        "val_loader": make_loader(val_df, root, False, scaler, batch_size, num_workers, size),
        "scaler": scaler,
        "class_weights": class_weights(train_df),
        "splits_used": sorted({*train_df["split"], *val_df["split"]}),
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def select_best(history: list[dict]) -> int:
    """Index of the epoch with the highest val macro-F1; the earliest one wins a tie."""
    if not history:
        raise ValueError("history is empty")
    best = max(h["val_macro_f1"] for h in history)
    return next(i for i, h in enumerate(history) if h["val_macro_f1"] == best)


@torch.no_grad()
def predict(model: nn.Module, loader, device: torch.device, return_embeddings: bool = False):
    """Returns (y_true, probs[, embeddings]) over the whole loader."""
    model.eval()
    ys, ps, es = [], [], []
    for image, clinical, y in loader:
        image = image.to(device, non_blocking=True)
        clinical = clinical.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits, emb = model(image, clinical)
        ps.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        ys.append(y.numpy())
        if return_embeddings:
            es.append(emb.float().cpu().numpy())
    y_true = np.concatenate(ys)
    probs = np.concatenate(ps)
    if return_embeddings:
        return y_true, probs, np.concatenate(es)
    return y_true, probs


def _run_epoch(model, loader, criterion, optimizer, scaler, device) -> float:
    model.train()
    total, n = 0.0, 0
    for image, clinical, y in loader:
        image = image.to(device, non_blocking=True)
        clinical = clinical.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            logits, _ = model(image, clinical)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total += float(loss.detach()) * len(y)
        n += len(y)
    return total / max(n, 1)


def fit(model: nn.Module, train_loader, val_loader, run_dir: Path,
        class_weights: torch.Tensor, seed: int = 42, epochs: int = 20,
        device: torch.device | None = None, patience: int = PATIENCE,
        stage_a_epochs: int = STAGE_A_EPOCHS) -> dict:
    """Train, keeping the checkpoint with the best val macro-F1. Never reads test data."""
    set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Measured on an RTX 3050: channels_last made EfficientNet-B0 about 5x slower
    # here, and cudnn.benchmark re-tunes on every odd-sized final batch. Both left off.
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device),
                                    label_smoothing=LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    history: list[dict] = []
    best_f1 = -1.0
    log_path = run_dir / "log.csv"
    with log_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, ["epoch", "stage", "train_loss", "val_loss",
                                     "val_macro_f1", "val_any_rop_auroc", "seconds"])
        writer.writeheader()

        for epoch in range(epochs):
            stage = "A" if epoch < stage_a_epochs else "B"
            if epoch == 0:
                model.set_backbone_trainable(False)
                optimizer = torch.optim.AdamW(
                    [p for p in model.parameters() if p.requires_grad],
                    lr=STAGE_A_HEAD_LR, weight_decay=WEIGHT_DECAY)
                sched = None
            elif epoch == stage_a_epochs:
                model.set_backbone_trainable(True)
                optimizer = torch.optim.AdamW(
                    model.param_groups(STAGE_B_BACKBONE_LR, STAGE_B_HEAD_LR),
                    weight_decay=WEIGHT_DECAY)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(epochs - stage_a_epochs, 1))

            t0 = time.time()
            train_loss = _run_epoch(model, train_loader, criterion, optimizer, scaler, device)
            y_true, probs = predict(model, val_loader, device)
            val_loss = float(nn.functional.cross_entropy(
                torch.log(torch.tensor(probs).clamp_min(1e-9)), torch.tensor(y_true)))
            m = compute_metrics(y_true, probs)
            if sched is not None:
                sched.step()

            row = {"epoch": epoch, "stage": stage, "train_loss": round(train_loss, 4),
                   "val_loss": round(val_loss, 4), "val_macro_f1": round(m["macro_f1"], 4),
                   "val_any_rop_auroc": round(m["any_rop_auroc"], 4),
                   "seconds": round(time.time() - t0, 1)}
            history.append(row)
            writer.writerow(row)
            fh.flush()
            print(f"epoch {epoch:2d} [{stage}] train_loss {train_loss:.4f} "
                  f"val_f1 {m['macro_f1']:.4f} auroc {m['any_rop_auroc']:.4f} "
                  f"({row['seconds']}s)", flush=True)

            if m["macro_f1"] > best_f1:
                best_f1 = m["macro_f1"]
                torch.save({"model": model.state_dict(), "mode": model.mode,
                            "epoch": epoch, "val_macro_f1": best_f1}, run_dir / "best.pt")
            if epoch - history[select_best(history)]["epoch"] >= patience:
                print(f"no val gain for {patience} epochs, stopping", flush=True)
                break

    return {"best_epoch": history[select_best(history)]["epoch"],
            "best_val_macro_f1": best_f1,
            "epochs_run": len(history),
            "history": history}
