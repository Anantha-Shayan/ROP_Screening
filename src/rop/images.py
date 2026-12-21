"""Image preprocessing: crop the black border, pad to square, resize."""
import io
from pathlib import Path

import numpy as np
from PIL import Image

BLACK_LEVEL = 15  # a pixel this dark in every channel is camera border, not retina
JPEG_QUALITY = 95


def crop_square(im: Image.Image) -> Image.Image:
    """Cut away the black border and pad back to a square."""
    im = im.convert("RGB")
    ys, xs = np.where(np.asarray(im).max(axis=2) > BLACK_LEVEL)
    if len(ys):
        im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    w, h = im.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    canvas.paste(im, ((s - w) // 2, (s - h) // 2))
    return canvas


def prepare_image(im: Image.Image, size: int = 384) -> Image.Image:
    """In-memory twin of preprocess_image, including the JPEG round trip, so a photo
    uploaded to the demo reaches the model with the same pixels as a dataset photo."""
    buf = io.BytesIO()
    crop_square(im).resize((size, size), Image.LANCZOS).save(buf, "JPEG", quality=JPEG_QUALITY)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def preprocess_image(src: Path, dst: Path, size: int = 384) -> None:
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        crop_square(im).resize((size, size), Image.LANCZOS).save(dst, quality=JPEG_QUALITY)
