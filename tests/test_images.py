import numpy as np
import pandas as pd
from PIL import Image

from rop.images import preprocess_image
from rop.prepare import drop_duplicates, load_hvdropdb


def _save(path, arr):
    Image.fromarray(arr.astype(np.uint8)).save(path)


def test_crop_removes_black_border_and_output_is_square(tmp_path):
    a = np.zeros((100, 200, 3))
    a[:, 50:150] = 200  # bright block, black either side
    _save(tmp_path / "in.png", a)
    preprocess_image(tmp_path / "in.png", tmp_path / "out.jpg", size=64)
    out = np.array(Image.open(tmp_path / "out.jpg"))
    assert out.shape == (64, 64, 3)
    assert out.mean() > 150  # the black margins were cropped away


def test_all_black_image_does_not_crash(tmp_path):
    _save(tmp_path / "in.png", np.zeros((50, 60, 3)))
    preprocess_image(tmp_path / "in.png", tmp_path / "out.jpg", size=32)
    assert Image.open(tmp_path / "out.jpg").size == (32, 32)


def test_no_border_image_still_works(tmp_path):
    _save(tmp_path / "in.png", np.full((40, 40, 3), 120))
    preprocess_image(tmp_path / "in.png", tmp_path / "out.jpg", size=32)
    assert Image.open(tmp_path / "out.jpg").size == (32, 32)


def test_hvdropdb_conflict_dropped(tmp_path):
    for folder, name, v in [("RetCam_Normal", "1.png", 100), ("RetCam_ROP", "1.png", 100),
                            ("RetCam_ROP", "2.png", 50), ("Neo_Normal", "1.png", 20)]:
        d = tmp_path / folder
        d.mkdir(exist_ok=True)
        _save(d / name, np.full((8, 8, 3), v))
    df = load_hvdropdb(tmp_path)
    assert len(df) == 4 and set(df.camera) == {"retcam", "neo"}
    kept, dropped = drop_duplicates(df)
    assert len(kept) == 2 and len(dropped) == 2
