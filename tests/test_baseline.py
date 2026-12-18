import numpy as np
import pandas as pd
import pytest

from rop.baseline import clinical_only, clinical_signal_by_split
from rop.prepare import LABELS


def _manifest(n_per_split=40, separable=True, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    i = 0
    for split in ("train", "val", "test"):
        for k in range(n_per_split):
            label = LABELS[k % len(LABELS)]
            # Normal infants are heavier when the signal is meant to be separable.
            base = 1500 if (label == "normal" and separable) else 1100
            rows.append({"image_path": f"{split}_{k}.jpg", "infant_id": f"{i:05d}",
                         "split": split, "label": label,
                         # Drawn at random: tying sex to k would make it predict the
                         # label outright and the fixture would test nothing.
                         "sex": rng.choice(["F", "M"]),
                         "ga_weeks": 28 + rng.normal(0, 1),
                         "bw_g": base + rng.normal(0, 80)})
            i += 1
    return pd.DataFrame(rows)


def test_clinical_only_returns_the_standard_metric_block():
    out = clinical_only(_manifest())
    for key in ("macro_f1", "accuracy", "any_rop_auroc", "any_rop_sensitivity", "confusion"):
        assert key in out
    assert out["model"] == "clinical_only_logreg"
    assert np.array(out["confusion"]).shape == (len(LABELS), len(LABELS))


def test_clinical_only_beats_chance_when_weight_separates_the_classes():
    out = clinical_only(_manifest(separable=True))
    assert out["any_rop_auroc"] > 0.7


def test_clinical_only_is_near_chance_when_weight_carries_nothing():
    out = clinical_only(_manifest(separable=False))
    assert 0.3 < out["any_rop_auroc"] < 0.7


def test_clinical_only_handles_a_missing_birth_weight():
    df = _manifest()
    df.loc[0, "bw_g"] = np.nan
    assert np.isfinite(clinical_only(df)["macro_f1"])


def test_signal_by_split_covers_every_split_and_the_whole_set():
    sig = clinical_signal_by_split(_manifest())
    assert list(sig["split"]) == ["train", "val", "test", "all"]
    assert (sig["infants"] > 0).all()


def test_signal_by_split_detects_a_real_separation():
    sig = clinical_signal_by_split(_manifest(separable=True))
    assert sig.loc[sig.split == "all", "auroc_birth_weight"].iloc[0] > 0.8
    row = sig.loc[sig.split == "all"].iloc[0]
    assert row["mean_bw_normal"] > row["mean_bw_rop"]


def test_signal_by_split_reports_chance_when_there_is_none():
    sig = clinical_signal_by_split(_manifest(separable=False))
    assert 0.35 < sig.loc[sig.split == "all", "auroc_birth_weight"].iloc[0] < 0.65


def test_signal_by_split_counts_each_infant_once():
    df = _manifest(n_per_split=4)
    repeated = pd.concat([df, df], ignore_index=True)  # same infants photographed twice
    assert (clinical_signal_by_split(df)["infants"].tolist()
            == clinical_signal_by_split(repeated)["infants"].tolist())
