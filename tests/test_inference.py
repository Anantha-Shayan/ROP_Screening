import json

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
from rop.dataset import ClinicalScaler  # noqa: E402
from rop.images import prepare_image, preprocess_image  # noqa: E402
from rop.inference import Guard, Predictor, adjust, best_run, measure  # noqa: E402
from rop.model import RopNet  # noqa: E402
from rop.prepare import LABELS  # noqa: E402

SIZE = 96


def make_run(folder, mode="image", score=0.5):
    folder.mkdir(parents=True)
    torch.manual_seed(0)
    net = RopNet(mode=mode, pretrained=False)
    # An untrained network in eval mode fades its signal to nothing. One pass with
    # momentum 1 gives batch-norm real statistics, so the feature maps are alive.
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.momentum = 1.0
    with torch.no_grad():
        net.train()(torch.randn(4, 3, SIZE, SIZE), torch.zeros(4, 3))
    torch.save({"model": net.state_dict(), "mode": mode, "epoch": 0}, folder / "best.pt")
    ClinicalScaler().save(folder / "scaler.json")
    (folder / "summary.json").write_text(json.dumps({"best_val_macro_f1": score}))
    return folder


def eye(size=SIZE, seed=0):
    """A noisy disc on black, shaped like a fundus photo."""
    rng = np.random.default_rng(seed)
    a = rng.integers(60, 200, (size, size, 3)).astype(np.uint8)
    y, x = np.mgrid[:size, :size] - size / 2
    a[x ** 2 + y ** 2 > (size / 2 - 1) ** 2] = 0
    return Image.fromarray(a)


def test_in_memory_preparation_matches_the_training_files(tmp_path):
    rng = np.random.default_rng(0)
    a = np.zeros((120, 200, 3), np.uint8)
    a[10:110, 40:160] = rng.integers(40, 255, (100, 120, 3))
    Image.fromarray(a).save(tmp_path / "in.png")
    preprocess_image(tmp_path / "in.png", tmp_path / "out.jpg", size=64)
    with Image.open(tmp_path / "out.jpg") as want:
        assert np.array_equal(np.array(want), np.array(prepare_image(Image.fromarray(a), 64)))


@pytest.mark.parametrize("mode", ["image", "fusion"])
def test_analyse_agrees_with_a_plain_forward_pass(tmp_path, mode):
    p = Predictor(make_run(tmp_path / f"{mode}_s1", mode), device="cpu", size=SIZE)
    a = p.analyse(eye())
    with torch.no_grad():
        logits, _ = p.net(p.tf(eye()).unsqueeze(0), torch.zeros(1, 3))
    assert np.allclose(a.probs, torch.softmax(logits, 1)[0].numpy(), atol=1e-5)
    assert a.target == a.probs.argmax()


def test_attention_stays_inside_the_retina_and_follows_the_target(tmp_path):
    p = Predictor(make_run(tmp_path / "image_s1"), device="cpu", size=SIZE)
    maps = [p.analyse(eye(), t).attention for t in range(len(LABELS))]
    for m in maps:
        assert m.shape == (SIZE, SIZE) and m.min() >= 0 and m.max() <= 1
        assert m[0, 0] == 0  # the black corner
    assert any(not np.allclose(maps[0], m) for m in maps[1:])


def test_best_run_uses_validation_score_and_mode(tmp_path):
    make_run(tmp_path / "image_s1", score=0.7)
    good = make_run(tmp_path / "image_s2", score=0.9)
    make_run(tmp_path / "fusion_s1", "fusion", score=0.99)
    assert best_run(tmp_path) == good
    with pytest.raises(FileNotFoundError):
        best_run(tmp_path / "nothing")


LIMITS = {"sharpness_min": 5, "brightness_min": 40, "brightness_max": 200,
          "coverage_min": 0.5, "distance_warn": 0.2, "distance_reject": 0.6}


def test_guard_passes_flags_and_rejects(tmp_path):
    ref = np.tile([1.0, 0, 0], (6, 1))
    g = Guard(LIMITS, ref)
    same, near, far = np.array([1.0, 0, 0]), np.array([1.0, 1, 0]), np.array([0, 0, 1.0])
    assert g.check(eye(), same)["status"] == "good"
    assert g.check(eye(), near)["status"] == "poor"
    assert g.check(eye(), far)["status"] == "reject"
    assert g.check(adjust(eye(), blur=6), same)["status"] == "poor"
    assert g.check(adjust(eye(), brightness=0.2), same)["status"] == "poor"
    g.save(tmp_path)
    assert Guard.load(tmp_path).check(eye(), far)["status"] == "reject"


def test_measure_survives_a_black_image():
    assert measure(Image.new("RGB", (32, 32))) == {"sharpness": 0, "brightness": 0, "coverage": 0}
