import numpy as np
import pandas as pd
import pytest
from PIL import Image

from rop.prepare import LABELS, assign_split, drop_duplicates, label_from_name


def test_label_mapping():
    assert label_from_name("Normal_12.jpg") == "normal"
    assert label_from_name("Stage_1_ROP_3.jpg") == "early"
    assert label_from_name("Stage_2_ROP_3.jpg") == "early"
    assert label_from_name("Stage_3_ROP_9.jpg") == "stage3"
    assert label_from_name("laser_scars_1.jpg") == "treated"
    with pytest.raises(ValueError):
        label_from_name("Mystery_1.jpg")


def _imgs(tmp_path, spec):
    """spec: list of (name, infant, label, pixel_value); equal pixel value = identical bytes."""
    rows = []
    for name, infant, label, v in spec:
        p = tmp_path / name
        Image.fromarray(np.full((8, 8, 3), v, dtype=np.uint8)).save(p)
        rows.append({"image_path": str(p), "img_name": name, "infant_id": infant, "label": label})
    return pd.DataFrame(rows)


def test_same_label_duplicate_keeps_one(tmp_path):
    df = _imgs(tmp_path, [("a.jpg", "1", "early", 10), ("b.jpg", "2", "early", 10), ("c.jpg", "3", "normal", 99)])
    kept, dropped = drop_duplicates(df)
    assert sorted(kept.img_name) == ["a.jpg", "c.jpg"]
    assert list(dropped.img_name) == ["b.jpg"]


def test_conflicting_duplicate_drops_both(tmp_path):
    df = _imgs(tmp_path, [("a.jpg", "1", "early", 10), ("b.jpg", "2", "stage3", 10), ("c.jpg", "3", "normal", 99)])
    kept, dropped = drop_duplicates(df)
    assert list(kept.img_name) == ["c.jpg"]
    assert sorted(dropped.img_name) == ["a.jpg", "b.jpg"]


def _synthetic(n_per_label=40, imgs_per_infant=3):
    rows, i = [], 0
    for label in LABELS:
        for _ in range(n_per_label):
            i += 1
            for k in range(imgs_per_infant):
                rows.append({"infant_id": f"{i:04d}", "label": label, "img_name": f"{i}_{k}.jpg"})
    return pd.DataFrame(rows)


def test_split_has_no_shared_infant():
    out = assign_split(_synthetic())
    assert out.groupby("infant_id").split.nunique().max() == 1


def test_every_split_has_every_label():
    out = assign_split(_synthetic())
    for s in ("train", "val", "test"):
        assert set(out[out.split == s].label) == set(LABELS)


def test_split_is_deterministic():
    a = assign_split(_synthetic()).split.tolist()
    assert a == assign_split(_synthetic()).split.tolist()


def test_read_manifest_keeps_leading_zeros(tmp_path):
    from rop.prepare import read_manifest
    p = tmp_path / "m.csv"
    pd.DataFrame({"infant_id": ["00095"], "label": ["normal"]}).to_csv(p, index=False)
    assert read_manifest(p).infant_id.iloc[0] == "00095"
