"""Scoring for the 4-class model, plus the any-ROP and infant-level views.

Class order is rop.prepare.LABELS: normal, early, stage3, treated. "Any ROP" treats
early, stage3 and treated as positive, because a laser-treated eye had ROP.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from rop.prepare import LABELS

# Worst label wins when one infant's images disagree.
SEVERITY = {"normal": 0, "early": 1, "stage3": 2, "treated": 3}


def _check_lengths(y_true: np.ndarray, probs: np.ndarray, infants: np.ndarray) -> None:
    """Catch a mismatch loudly. Passing image-level ids beside infant-level rows gives a
    plausible-looking but wrong interval, which is worse than a crash."""
    if not (len(y_true) == len(probs) == len(infants)):
        raise ValueError(
            f"length mismatch: y_true {len(y_true)}, probs {len(probs)}, "
            f"infants {len(infants)}. Infant-level rows need infant-level ids.")


def any_rop_score(probs: np.ndarray) -> np.ndarray:
    """Probability that an eye is not normal."""
    return 1.0 - np.asarray(probs)[:, 0]


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    y_pred = probs.argmax(axis=1)
    labels = list(range(len(LABELS)))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.diag(cm) / cm.sum(axis=1)

    pos_true = y_true > 0
    pos_pred = y_pred > 0
    tp = int((pos_true & pos_pred).sum())
    fn = int((pos_true & ~pos_pred).sum())
    tn = int((~pos_true & ~pos_pred).sum())
    fp = int((~pos_true & pos_pred).sum())

    score = any_rop_score(probs)
    auroc = float("nan") if len(np.unique(pos_true)) < 2 else float(roc_auc_score(pos_true, score))

    return {
        "n": int(len(y_true)),
        "accuracy": float((y_pred == y_true).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class_recall": [None if np.isnan(r) else float(r) for r in recall],
        "confusion": cm.tolist(),
        "any_rop_sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "any_rop_specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "any_rop_auroc": auroc,
    }


def aggregate_by_infant(y_true: np.ndarray, probs: np.ndarray, infants) -> tuple[np.ndarray, np.ndarray]:
    """One row per infant: mean probability over their images, worst of their labels."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    infants = np.asarray(infants, dtype=object)
    _check_lengths(y_true, probs, infants)

    out_y, out_p = [], []
    for inf in sorted(set(infants.tolist())):
        m = infants == inf
        out_y.append(max(y_true[m], key=lambda i: SEVERITY[LABELS[i]]))
        out_p.append(probs[m].mean(axis=0))
    return np.array(out_y), np.vstack(out_p)


def bootstrap_ci(y_true, probs, infants, metric: str, n: int = 1000, seed: int = 0,
                 by_infant: bool = False) -> tuple[float, float]:
    """A 95% interval for `metric`, resampling infants so an infant's images move together."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    infants = np.asarray(infants, dtype=object)
    _check_lengths(y_true, probs, infants)

    groups = sorted(set(infants.tolist()))
    rows = {g: np.flatnonzero(infants == g) for g in groups}
    rng = np.random.default_rng(seed)

    vals = []
    for _ in range(n):
        picked = rng.choice(len(groups), size=len(groups), replace=True)
        idx = np.concatenate([rows[groups[i]] for i in picked])
        # Relabel so repeats of one infant stay separate when aggregating.
        names = np.concatenate([[f"{groups[i]}#{k}"] * len(rows[groups[i]])
                                for k, i in enumerate(picked)]).astype(object)
        yt, pr = (aggregate_by_infant(y_true[idx], probs[idx], names) if by_infant
                  else (y_true[idx], probs[idx]))
        v = compute_metrics(yt, pr)[metric]
        if v is not None and not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
