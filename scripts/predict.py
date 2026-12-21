"""Predict on one image, or a folder of them.

    python scripts/predict.py --image path/to/photo.jpg
    python scripts/predict.py --image photo.jpg --ga 29.5 --bw 1200 --sex F
    python scripts/predict.py --folder some/folder --csv out.csv

Any retinal photograph works, not only one from the dataset: the image goes through
exactly the same preparation as the training images (black border cropped, padded
square, resized), so what the model sees matches what it was trained on.
"""
import argparse
import tempfile
from pathlib import Path

import pandas as pd
import torch

from rop.dataset import ClinicalScaler, build_transform
from rop.images import preprocess_image
from rop.model import RopNet
from rop.prepare import LABELS

ROOT = Path(__file__).resolve().parents[1]

# What each class means in plain words, for the printed output.
MEANING = {
    "normal": "no ROP seen",
    "early": "ROP stage 1 or 2",
    "stage3": "ROP stage 3",
    "treated": "laser scars, already treated",
}


def load_model(run: Path):
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    net = RopNet(mode=ckpt["mode"], pretrained=False)
    net.load_state_dict(ckpt["model"])
    net.eval()
    return net, ckpt["mode"], ClinicalScaler.load(run / "scaler.json")


def prepare(path: Path, size: int) -> torch.Tensor:
    """Crop, square and resize exactly as Phase 1 did, then normalise as in training."""
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "prepared.jpg"
        preprocess_image(path, dst, size=size)
        from PIL import Image
        with Image.open(dst) as im:
            return build_transform(train=False, size=size)(im.convert("RGB"))


def clinical_vector(scaler: ClinicalScaler, ga, bw, sex) -> torch.Tensor:
    row = pd.DataFrame([{"ga_weeks": ga, "bw_g": bw, "sex": sex}])
    return torch.from_numpy(scaler.transform(row))


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="one image file")
    src.add_argument("--folder", help="a folder of images")
    ap.add_argument("--run", default="runs/image_s42", help="which trained model to use")
    ap.add_argument("--ga", type=float, help="gestational age in weeks (fusion model only)")
    ap.add_argument("--bw", type=float, help="birth weight in grams (fusion model only)")
    ap.add_argument("--sex", choices=["F", "M"], help="(fusion model only)")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--csv", help="also write the results to this CSV")
    args = ap.parse_args()

    run = ROOT / args.run if not Path(args.run).is_absolute() else Path(args.run)
    net, mode, scaler = load_model(run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net.to(device)

    if mode == "fusion" and args.ga is None:
        print(f"note: {run.name} is a fusion model and no --ga/--bw/--sex were given, "
              f"so the training median is used for the missing values.\n")
    if mode == "image" and args.ga is not None:
        print(f"note: {run.name} is the image-only model, so --ga/--bw/--sex are ignored.\n")

    files = ([Path(args.image)] if args.image
             else sorted(p for p in Path(args.folder).iterdir()
                         if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}))
    if not files:
        raise SystemExit("no images found")

    clin = clinical_vector(scaler, args.ga, args.bw, args.sex).to(device)
    rows = []
    for path in files:
        if not path.exists():
            print(f"{path}: not found")
            continue
        img = prepare(path, args.size).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, _ = net(img, clin)
            probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()

        top = int(probs.argmax())
        print(f"\n{path.name}")
        print(f"  prediction: {LABELS[top]}  ({MEANING[LABELS[top]]})")
        print(f"  confidence: {probs[top] * 100:.1f}%")
        print(f"  any ROP:    {(1 - probs[0]) * 100:.1f}%")
        for name, p in sorted(zip(LABELS, probs), key=lambda kv: -kv[1]):
            print(f"      {name:<9} {p * 100:5.1f}%  {'#' * round(p * 30)}")
        rows.append({"image": str(path), "predicted": LABELS[top],
                     "confidence": round(float(probs[top]), 4),
                     "any_rop": round(float(1 - probs[0]), 4),
                     **{f"p_{n}": round(float(p), 4) for n, p in zip(LABELS, probs)}})

    if args.csv and rows:
        pd.DataFrame(rows).to_csv(args.csv, index=False)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
