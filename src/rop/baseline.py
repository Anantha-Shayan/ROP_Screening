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


def clinical_only(manifest: pd.DataFrame, seed: int = 42) -> dict:
    """Fit on train, score on test, with the same metrics as the image models."""
    train = manifest[manifest["split"] == "train"]
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)

    scaler = ClinicalScaler.fit(train)
    x_train, x_test = scaler.transform(train), scaler.transform(test)
    y_train = train["label"].map(lambda s: LABELS.index(s)).to_numpy()
    y_test = test["label"].map(lambda s: LABELS.index(s)).to_numpy()

    clf = LogisticRegression(max_iter=2000, multi_class="multinomial", random_state=seed)
    clf.fit(x_train, y_train)

    # Align columns in case a class is missing from train.
    probs = np.zeros((len(x_test), len(LABELS)))
    probs[:, clf.classes_] = clf.predict_proba(x_test)

    out = compute_metrics(y_test, probs)
    out["model"] = "clinical_only_logreg"
    out["features"] = ["ga_weeks_z", "bw_g_z", "sex"]
    return out
