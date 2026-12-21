"""The demo API on a tiny fake dataset and an untrained network."""
import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

pytest.importorskip("torch")
testclient = pytest.importorskip("fastapi.testclient")
import demo.app as app_module  # noqa: E402
from rop.inference import Guard  # noqa: E402
from rop.prepare import LABELS  # noqa: E402
from test_inference import LIMITS, eye, make_run  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")
    run = make_run(root / "runs/image_s1")
    Guard(LIMITS | {"distance_warn": 3, "distance_reject": 4}, np.ones((6, 1280))).save(run)
    images = root / "data/processed/images"
    images.mkdir(parents=True)
    rows = []
    for i in range(12):
        name = f"sz_{i:04d}.jpg"
        eye(seed=i).save(images / name)
        rows.append({"image_path": f"data/processed/images/{name}", "infant_id": f"{i:05d}",
                     "label": LABELS[i % 4], "split": "train" if i >= 8 else "test",
                     "source_name": f"secret_{i}.jpg"})
    pd.DataFrame(rows).to_csv(root / "data/processed/manifest.csv", index=False)
    mp = pytest.MonkeyPatch()
    mp.setattr(app_module, "ROOT", root)
    yield testclient.TestClient(app_module.create_app())
    mp.undo()


def test_only_held_out_photos_are_offered_and_classes_are_balanced(client):
    ids = client.get("/api/photos").json()["photos"]
    assert sorted(ids) == [f"sz_{i:04d}" for i in range(8)]
    assert client.get("/api/photos/sz_0009.jpg").status_code == 404  # a training photo


def test_missing_external_set_gives_an_empty_list(client):
    assert client.get("/api/photos?source=india").json() == {"photos": []}


def test_analyse_library_photo_without_leaking_the_label(client):
    r = client.post("/api/analyse", data={"photo_id": "sz_0001", "target": "stage3"})
    body = r.json()
    assert r.status_code == 200 and body["target"] == "stage3"
    assert sum(body["probs"].values()) == pytest.approx(1, abs=1e-4)
    assert len(body["depths"]) == 3
    assert "secret" not in r.text and '"label"' not in r.text
    assert client.get("/api/photos/sz_0001/label").json()["label"] == "early"


def test_analyse_upload(client):
    buf = io.BytesIO()
    eye().save(buf, "PNG")
    r = client.post("/api/analyse", files={"file": ("x.png", buf.getvalue())})
    assert r.status_code == 200 and r.json()["predicted"] in LABELS


def test_bad_inputs_get_a_clear_message(client):
    r = client.post("/api/analyse", files={"file": ("x.png", b"not an image")})
    assert r.status_code == 415 and "JPG or PNG" in r.json()["detail"]
    assert client.post("/api/analyse", data={}).status_code == 404
    assert client.post("/api/analyse", data={"photo_id": "sz_0001", "target": "x"}).status_code == 422


def test_rejected_photo_gets_no_prediction(client, monkeypatch):
    monkeypatch.setattr(Guard, "distance", lambda self, f: 99.0)
    body = client.post("/api/analyse", data={"photo_id": "sz_0001"}).json()
    assert body["quality"]["status"] == "reject"
    assert "probs" not in body and "predicted" not in body


def test_fully_black_photo_does_not_crash(client):
    buf = io.BytesIO()
    Image.new("RGB", (50, 50)).save(buf, "PNG")
    r = client.post("/api/analyse", files={"file": ("x.png", buf.getvalue())})
    assert r.status_code == 200 and r.json()["quality"]["status"] == "poor"
