"""Clinical-only baseline: what gestational age, birth weight and sex alone can do.

This is the number the image model has to beat. Without it, a good-looking fusion
score says nothing about whether the images contributed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from rop.dataset import ClinicalScaler
from rop.metrics import compute_metrics
from rop.prepare import LABELS


def clinical_signal_by_split(manifest: pd.DataFrame) -> pd.DataFrame:
    """How well birth weight alone separates ROP from normal, one row per split.

    Worth checking before reading anything into a fusion result: if a split happens to
    carry no clinical signal, the clinical branch cannot help on it, and that is a
    property of the split rather than of the method.
    """
    from sklearn.metrics import roc_auc_score

    inf = (manifest.groupby("infant_id")
           .agg(label=("label", "first"), split=("split", "first"),
                bw_g=("bw_g", "first"), ga_weeks=("ga_weeks", "first"))
           .dropna(subset=["bw_g"]))
    inf["rop"] = inf["label"] != "normal"

    rows = []
    for split in ["train", "val", "test", "all"]:
        s = inf if split == "all" else inf[inf["split"] == split]
        if s.empty or s["rop"].nunique() < 2:
            continue
        rows.append({
            "split": split,
            "infants": len(s),
            "rop_infants": int(s["rop"].sum()),
            # Lower weight should mean more ROP, hence the negation.
            "auroc_birth_weight": round(float(roc_auc_score(s["rop"], -s["bw_g"])), 3),
            "auroc_gestational_age": round(float(roc_auc_score(s["rop"], -s["ga_weeks"])), 3),
            "mean_bw_normal": round(float(s.loc[~s["rop"], "bw_g"].mean())),
            "mean_bw_rop": round(float(s.loc[s["rop"], "bw_g"].mean())),
        })
    return pd.DataFrame(rows)


def clinical_only(manifest: pd.DataFrame, seed: int = 42) -> dict:
    """Fit on train, score on test, with the same metrics as the image models."""
    train = manifest[manifest["split"] == "train"]
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)

    scaler = ClinicalScaler.fit(train)
    x_train, x_test = scaler.transform(train), scaler.transform(test)
    y_train = train["label"].map(lambda s: LABELS.index(s)).to_numpy()
    y_test = test["label"].map(lambda s: LABELS.index(s)).to_numpy()

    # Multinomial is the default for multi-class in current scikit-learn.
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(x_train, y_train)

    # Align columns in case a class is missing from train.
    probs = np.zeros((len(x_test), len(LABELS)))
    probs[:, clf.classes_] = clf.predict_proba(x_test)

    out = compute_metrics(y_test, probs)
    out["model"] = "clinical_only_logreg"
    out["features"] = ["ga_weeks_z", "bw_g_z", "sex"]
    return out
