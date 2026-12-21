import numpy as np
import pytest

from rop.metrics import aggregate_by_infant, bootstrap_ci, compute_metrics

NORMAL, EARLY, STAGE3, TREATED = 0, 1, 2, 3


def onehot(*labels):
    p = np.zeros((len(labels), 4))
    p[np.arange(len(labels)), labels] = 1.0
    return p


def test_perfect_predictions_score_one():
    y = np.array([NORMAL, EARLY, STAGE3, TREATED])
    m = compute_metrics(y, onehot(*y))
    assert m["macro_f1"] == 1.0
    assert m["accuracy"] == 1.0
    assert m["any_rop_sensitivity"] == 1.0
    assert m["any_rop_specificity"] == 1.0


def test_treated_counts_as_rop():
    # A treated eye predicted treated is a true positive for any-ROP, not a normal.
    y = np.array([TREATED, NORMAL])
    m = compute_metrics(y, onehot(TREATED, NORMAL))
    assert m["any_rop_sensitivity"] == 1.0
    assert m["any_rop_specificity"] == 1.0


def test_treated_called_normal_is_a_missed_rop():
    y = np.array([TREATED])
    assert compute_metrics(y, onehot(NORMAL))["any_rop_sensitivity"] == 0.0


def test_stage_confusion_still_counts_as_found_rop():
    # early predicted stage3 is wrong 4-class but right on any-ROP.
    y = np.array([EARLY])
    m = compute_metrics(y, onehot(STAGE3))
    assert m["accuracy"] == 0.0
    assert m["any_rop_sensitivity"] == 1.0


def test_auroc_is_nan_with_one_class_only():
    m = compute_metrics(np.array([NORMAL, NORMAL]), onehot(NORMAL, NORMAL))
    assert np.isnan(m["any_rop_auroc"])


def test_infant_aggregation_takes_most_severe_label():
    y = np.array([NORMAL, STAGE3])
    probs = onehot(NORMAL, STAGE3)
    yt, pr = aggregate_by_infant(y, probs, ["00001", "00001"])
    assert yt.tolist() == [STAGE3]
    assert pr.shape == (1, 4)
    np.testing.assert_allclose(pr[0], [0.5, 0, 0.5, 0])


def test_infant_aggregation_keeps_infants_apart():
    y = np.array([NORMAL, TREATED])
    yt, _ = aggregate_by_infant(y, onehot(NORMAL, TREATED), ["00001", "00002"])
    assert yt.tolist() == [NORMAL, TREATED]


def test_leading_zero_infant_ids_are_not_merged():
    y = np.array([NORMAL, TREATED])
    yt, _ = aggregate_by_infant(y, onehot(NORMAL, TREATED), ["00095", "95"])
    assert len(yt) == 2


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, size=60)
    probs = rng.dirichlet(np.ones(4) * 0.5, size=60)
    probs[np.arange(60), y] += 0.35  # nudged towards the truth, far from perfect
    probs /= probs.sum(axis=1, keepdims=True)
    infants = [f"{i // 2:05d}" for i in range(60)]

    point = compute_metrics(y, probs)["macro_f1"]
    assert 0.0 < point < 1.0, "fixture must be imperfect or the interval collapses"
    lo, hi = bootstrap_ci(y, probs, infants, "macro_f1", n=200, seed=0)
    assert lo <= point <= hi
    assert lo < hi


def test_bootstrap_ci_by_infant_aggregates_image_level_input():
    # The by_infant path takes image-level rows and aggregates inside each resample,
    # so several images may share an infant id.
    rng = np.random.default_rng(3)
    y = rng.integers(0, 4, size=40)
    probs = rng.dirichlet(np.ones(4) * 0.5, size=40)
    probs[np.arange(40), y] += 0.35
    probs /= probs.sum(axis=1, keepdims=True)
    infants = [f"{i // 4:05d}" for i in range(40)]  # 10 infants, 4 images each

    lo, hi = bootstrap_ci(y, probs, infants, "macro_f1", n=150, seed=0, by_infant=True)
    assert 0.0 <= lo <= hi <= 1.0


def test_bootstrap_ci_rejects_mismatched_lengths():
    # The real bug this guards: infant-level rows paired with image-level ids.
    y = np.array([0, 1, 2, 3])
    with pytest.raises(ValueError, match="length mismatch"):
        bootstrap_ci(y, onehot(0, 1, 2, 3), ["a", "b"], "macro_f1", n=5)


def test_aggregate_by_infant_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="length mismatch"):
        aggregate_by_infant(np.array([0, 1]), onehot(0, 1), ["only_one"])


def test_bootstrap_ci_is_deterministic_for_a_seed():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 4, size=40)
    probs = rng.dirichlet(np.ones(4), size=40)
    infants = [f"{i // 2:05d}" for i in range(40)]
    a = bootstrap_ci(y, probs, infants, "macro_f1", n=100, seed=7)
    b = bootstrap_ci(y, probs, infants, "macro_f1", n=100, seed=7)
    assert a == b
