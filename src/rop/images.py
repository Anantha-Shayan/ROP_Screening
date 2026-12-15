"""Image preprocessing: crop the black border, pad to square, resize."""
from pathlib import Path

import numpy as np
from PIL import Image


def preprocess_image(src: Path, dst: Path, size: int = 384) -> None:
    im = Image.open(src).convert("RGB")
    a = np.asarray(im)
    ys, xs = np.where(a.max(axis=2) > 15)
    if len(ys):
        im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    w, h = im.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    canvas.paste(im, ((s - w) // 2, (s - h) // 2))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    canvas.resize((size, size), Image.LANCZOS).save(dst, quality=95)
