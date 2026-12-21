import numpy as np
import pandas as pd
import pytest
from PIL import Image

from rop.prepare import LABELS, read_manifest

torch = pytest.importorskip("torch")
from rop.dataset import ClinicalScaler, RopDataset, class_weights, make_loader  # noqa: E402

MANIFEST = "data/processed/manifest.csv"


def _frame(n=6, missing_bw=False):
    df = pd.DataFrame({
        "image_path": [f"img_{i}.jpg" for i in range(n)],
        "infant_id": [f"{i // 2:05d}" for i in range(n)],
        "label": [LABELS[i % len(LABELS)] for i in range(n)],
        "sex": ["F", "M"] * (n // 2),
        "ga_weeks": np.linspace(26, 32, n),
        "bw_g": np.linspace(800, 1800, n),
    })
    if missing_bw:
        df.loc[0, "bw_g"] = np.nan
    return df


def _write_images(tmp_path, df):
    for rel in df["image_path"]:
        arr = np.random.default_rng(0).integers(0, 255, (40, 50, 3), dtype=np.uint8)
        Image.fromarray(arr).save(tmp_path / rel)
    return tmp_path


def test_scaler_fills_missing_bw_with_train_median():
    df = _frame(missing_bw=True)
    sc = ClinicalScaler.fit(df)
    expected = float(pd.to_numeric(df["bw_g"]).median())
    assert sc.bw_median == pytest.approx(expected)
    out = sc.transform(df)
    assert np.isfinite(out).all()
    # The filled row sits exactly at the median, so its z-score matches.
    assert out[0, 1] == pytest.approx((expected - sc.bw_mean) / sc.bw_std)


def test_scaler_uses_train_statistics_only():
    train, val = _frame(8), _frame(4)
    val["bw_g"] = val["bw_g"] + 5000  # a wildly different val set
    sc = ClinicalScaler.fit(train)
    before = (sc.bw_mean, sc.bw_std)
    sc.transform(val)
    assert (sc.bw_mean, sc.bw_std) == before, "transform must not refit"
    tr = sc.transform(train)
    assert tr[:, 0].mean() == pytest.approx(0, abs=1e-5)
    assert tr[:, 1].mean() == pytest.approx(0, abs=1e-5)
    # The shifted val set must land far from zero, proving train stats were reused.
    assert abs(sc.transform(val)[:, 1].mean()) > 5


def test_scaler_round_trips_through_json(tmp_path):
    sc = ClinicalScaler.fit(_frame())
    p = tmp_path / "scaler.json"
    sc.save(p)
    assert ClinicalScaler.load(p) == sc


def test_item_shapes_and_label_index(tmp_path):
    df = _frame()
    _write_images(tmp_path, df)
    ds = RopDataset(df, tmp_path, train=False, scaler=ClinicalScaler.fit(df), size=64)
    img, clin, y = ds[2]
    assert img.shape == (3, 64, 64)
    assert img.dtype == torch.float32
    assert clin.shape == (3,)
    assert y == LABELS.index(df.loc[2, "label"])


def test_dataset_without_scaler_yields_zero_clinical(tmp_path):
    df = _frame()
    _write_images(tmp_path, df)
    ds = RopDataset(df, tmp_path, train=False, scaler=None, size=64)
    assert torch.equal(ds[0][1], torch.zeros(3))


def test_train_transform_augments_but_eval_does_not(tmp_path):
    df = _frame()
    _write_images(tmp_path, df)
    tr = RopDataset(df, tmp_path, train=True, scaler=None, size=64)
    ev = RopDataset(df, tmp_path, train=False, scaler=None, size=64)
    torch.manual_seed(0)
    assert not torch.equal(tr[0][0], tr[0][0]), "augmentation should vary between reads"
    assert torch.equal(ev[0][0], ev[0][0]), "eval transform must be deterministic"


def test_loader_batches(tmp_path):
    df = _frame(8)
    _write_images(tmp_path, df)
    loader = make_loader(df, tmp_path, train=False, scaler=None,
                         batch_size=4, num_workers=0, size=64)
    img, clin, y = next(iter(loader))
    assert img.shape == (4, 3, 64, 64)
    assert clin.shape == (4, 3)
    assert y.shape == (4,)


def test_class_weights_favour_rare_classes():
    df = pd.DataFrame({"label": ["normal"] * 10 + ["early"] * 2 + ["stage3"] * 5 + ["treated"] * 5})
    w = class_weights(df)
    assert w.shape == (4,)
    assert w[LABELS.index("early")] > w[LABELS.index("normal")]


# --- guards on the real manifest -------------------------------------------------

@pytest.mark.skipif(not __import__("pathlib").Path(MANIFEST).exists(),
                    reason="run scripts/prepare_data.py first")
def test_manifest_has_no_infant_in_two_splits():
    df = read_manifest(MANIFEST)
    assert df.groupby("infant_id")["split"].nunique().max() == 1


@pytest.mark.skipif(not __import__("pathlib").Path(MANIFEST).exists(),
                    reason="run scripts/prepare_data.py first")
def test_manifest_clinical_is_finite_after_scaling():
    df = read_manifest(MANIFEST)
    sc = ClinicalScaler.fit(df[df.split == "train"])
    assert np.isfinite(sc.transform(df)).all()
