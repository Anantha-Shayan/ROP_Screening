import numpy as np
import pandas as pd
import pytest
from PIL import Image

from rop.prepare import LABELS

torch = pytest.importorskip("torch")
from rop.dataset import make_loader  # noqa: E402
from rop.train import build_training_data, fit, predict, select_best  # noqa: E402

SIZE = 64


def _manifest(tmp_path, per_split=8):
    rows = []
    i = 0
    for split in ("train", "val", "test"):
        for k in range(per_split):
            rel = f"{split}_{k}.jpg"
            arr = np.random.default_rng(i).integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8)
            Image.fromarray(arr).save(tmp_path / rel)
            rows.append({"image_path": rel, "infant_id": f"{i:05d}", "split": split,
                         "label": LABELS[k % len(LABELS)], "sex": "FM"[k % 2],
                         "ga_weeks": 26 + k, "bw_g": 800 + 100 * k})
            i += 1
    return pd.DataFrame(rows)


def test_select_best_ignores_later_worse_epochs():
    hist = [{"val_macro_f1": 0.1}, {"val_macro_f1": 0.7}, {"val_macro_f1": 0.3}]
    assert select_best(hist) == 1


def test_select_best_prefers_the_earlier_of_a_tie():
    hist = [{"val_macro_f1": 0.5}, {"val_macro_f1": 0.5}]
    assert select_best(hist) == 0


def test_select_best_rejects_empty_history():
    with pytest.raises(ValueError):
        select_best([])


def test_build_training_data_never_touches_the_test_split(tmp_path):
    df = _manifest(tmp_path)
    out = build_training_data(df, tmp_path, batch_size=4, num_workers=0, size=SIZE)
    assert out["splits_used"] == ["train", "val"]
    seen = set()
    for loader in (out["train_loader"], out["val_loader"]):
        seen |= set(loader.dataset.df["image_path"])
    assert not any(p.startswith("test_") for p in seen)
    assert len(seen) == 16


def test_build_training_data_errors_without_a_val_split(tmp_path):
    df = _manifest(tmp_path)
    with pytest.raises(ValueError):
        build_training_data(df[df.split == "train"], tmp_path, num_workers=0, size=SIZE)


def test_fit_smoke_runs_and_writes_checkpoint(tmp_path):
    from rop.model import RopNet

    df = _manifest(tmp_path)
    data = build_training_data(df, tmp_path, batch_size=4, num_workers=0, size=SIZE)
    net = RopNet(mode="fusion", pretrained=False)
    out = fit(net, data["train_loader"], data["val_loader"], tmp_path / "run",
              data["class_weights"], seed=42, epochs=2, stage_a_epochs=1,
              device=torch.device("cpu"))

    assert (tmp_path / "run" / "best.pt").exists()
    assert (tmp_path / "run" / "log.csv").exists()
    assert out["epochs_run"] == 2
    assert np.isfinite([h["train_loss"] for h in out["history"]]).all()
    log = pd.read_csv(tmp_path / "run" / "log.csv")
    assert list(log["stage"]) == ["A", "B"]


def test_predict_returns_probabilities_and_embeddings(tmp_path):
    from rop.model import RopNet

    df = _manifest(tmp_path)
    loader = make_loader(df[df.split == "val"], tmp_path, False, None, 4, 0, SIZE)
    net = RopNet(mode="image", pretrained=False)
    y, probs, emb = predict(net, loader, torch.device("cpu"), return_embeddings=True)

    assert y.shape == (8,)
    assert probs.shape == (8, 4)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert emb.shape[0] == 8
