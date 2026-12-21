"""Everything the demo needs from a trained model: prediction, attention, input checks."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

from rop.dataset import ClinicalScaler, build_transform
from rop.images import BLACK_LEVEL
from rop.model import RopNet

# EfficientNet-B0 blocks shown in the "inside the network" view: early, middle, last.
DEPTHS = (("Edges and vessels", 2), ("Larger shapes", 4), ("Whole-eye patterns", 8))
NEIGHBOURS = 5


def load_model(run: Path):
    """Returns (net, mode, scaler) for a run folder."""
    ckpt = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=False)
    net = RopNet(mode=ckpt["mode"], pretrained=False)
    net.load_state_dict(ckpt["model"])
    net.eval()
    return net, ckpt["mode"], ClinicalScaler.load(Path(run) / "scaler.json")


def best_run(runs: Path, mode: str = "image") -> Path:
    """The run with the highest validation score. Test scores play no part in the choice."""
    found = [(json.loads(p.read_text(encoding="utf-8"))["best_val_macro_f1"], p.parent)
             for p in sorted(Path(runs).glob(f"{mode}_s*/summary.json"))
             if (p.parent / "best.pt").exists()]
    if not found:
        raise FileNotFoundError(f"no finished {mode} run in {runs}; run scripts/run_all.py first")
    return max(found, key=lambda t: t[0])[1]


def _unit(a: np.ndarray) -> np.ndarray:
    """Scale to 0-1; a flat map becomes all zeros rather than dividing by zero."""
    a = a - a.min()
    top = a.max()
    return a / top if top > 1e-12 else np.zeros_like(a)


def retina_mask(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB")).max(axis=2) > BLACK_LEVEL


@dataclass
class Analysis:
    probs: np.ndarray            # (4,)
    features: np.ndarray         # (1280,) pooled, used by the input guard
    attention: np.ndarray        # (H, W) in 0-1, Grad-CAM for `target`
    target: int
    depth_maps: list             # [(name, (H, W) in 0-1), ...]


class Predictor:
    def __init__(self, run: Path, device: str | None = None, size: int = 384):
        self.run = Path(run)
        self.net, self.mode, self.scaler = load_model(self.run)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net.to(self.device)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.size = size
        self.tf = build_transform(train=False, size=size)

    @torch.no_grad()
    def features(self, images: list[Image.Image], batch: int = 32) -> np.ndarray:
        """(n, 1280) pooled features, without the cost of heatmaps."""
        out = [self.net.pool(self.net.features(torch.stack([self.tf(im) for im in images[i:i + batch]])
                                               .to(self.device))).flatten(1).cpu().numpy()
               for i in range(0, len(images), batch)]
        return np.concatenate(out)

    def analyse(self, prepared: Image.Image, target: int | None = None) -> Analysis:
        """Predict, and explain `target` (default: the predicted class) with Grad-CAM."""
        x = self.tf(prepared).unsqueeze(0).to(self.device)
        maps = {}
        with torch.no_grad():
            h = x
            for i, block in enumerate(self.net.features):
                h = block(h)
                for name, idx in DEPTHS:
                    if i == idx:
                        maps[name] = h
        last = h.detach().requires_grad_(True)
        pooled = self.net.pool(last).flatten(1)
        emb = self.net.embed(pooled)
        if self.mode == "fusion":
            clin = torch.zeros(1, 3, device=self.device)  # training mean
            emb = torch.cat([emb, self.net.clinical(clin)], dim=1)
        logits = self.net.head(emb)
        probs = torch.softmax(logits.float(), dim=1)[0].detach().cpu().numpy()
        if target is None:
            target = int(probs.argmax())

        grad, = torch.autograd.grad(logits[0, target], last)
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * last).sum(dim=1, keepdim=True)).detach()

        mask = retina_mask(prepared.resize((self.size, self.size)))
        return Analysis(
            probs=probs,
            features=pooled[0].detach().cpu().numpy(),
            attention=self._upsample(cam, mask),
            target=target,
            depth_maps=[(n, self._upsample(maps[n].pow(2).mean(dim=1, keepdim=True).sqrt(), mask))
                        for n, _ in DEPTHS],
        )

    def _upsample(self, m: torch.Tensor, mask: np.ndarray) -> np.ndarray:
        up = torch.nn.functional.interpolate(m.float(), size=(self.size, self.size),
                                             mode="bilinear", align_corners=False)
        return _unit(up[0, 0].cpu().numpy() * mask)


def adjust(im: Image.Image, rotate: float = 0, brightness: float = 1, blur: float = 0) -> Image.Image:
    """The disturbances an evaluator can apply to a prepared photo."""
    if rotate:
        im = im.rotate(rotate, resample=Image.BICUBIC)
    if brightness != 1:
        im = ImageEnhance.Brightness(im).enhance(brightness)
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    return im


def measure(im: Image.Image) -> dict:
    """Sharpness, brightness and how much of the frame is retina, inside the retina only."""
    g = np.asarray(im.convert("L"), dtype=np.float32)
    mask = retina_mask(im)
    # Only pixels whose surroundings are all retina: the rim is a hard edge and would
    # make any photo look sharp.
    inner = mask.copy()
    for ax in (0, 1):
        for d in (-4, 4):
            inner &= np.roll(mask, d, axis=ax)
    lap = (np.roll(g, 1, 0) + np.roll(g, -1, 0) + np.roll(g, 1, 1) + np.roll(g, -1, 1) - 4 * g)
    return {
        "sharpness": float(lap[inner].std()) if inner.any() else 0.0,
        "brightness": float(g[mask].mean()) if mask.any() else 0.0,
        "coverage": float(mask.mean()),
    }


class Guard:
    """Decides whether a photo is something the model can be trusted to look at.

    Limits are percentiles of the training photos, not hand-picked. Familiarity is the
    cosine distance from a photo's features to its nearest training photos.
    """

    def __init__(self, limits: dict, reference: np.ndarray):
        self.limits = limits
        self.reference = self._norm(reference)

    @staticmethod
    def _norm(a):
        return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)

    @classmethod
    def load(cls, run: Path) -> "Guard":
        run = Path(run)
        return cls(json.loads((run / "guard.json").read_text()), np.load(run / "guard_ref.npy"))

    def save(self, run: Path) -> None:
        (Path(run) / "guard.json").write_text(json.dumps(self.limits, indent=2))
        np.save(Path(run) / "guard_ref.npy", self.reference.astype(np.float32))

    def distance(self, features: np.ndarray) -> float:
        sims = self.reference @ self._norm(features)
        return float(1 - np.sort(sims)[-NEIGHBOURS:].mean())

    def check(self, im: Image.Image, features: np.ndarray) -> dict:
        m, lim, d = measure(im), self.limits, self.distance(features)
        problems = []
        if m["sharpness"] < lim["sharpness_min"]:
            problems.append("The photo is blurrier than almost all training photos.")
        if m["brightness"] < lim["brightness_min"]:
            problems.append("The photo is darker than almost all training photos.")
        if m["brightness"] > lim["brightness_max"]:
            problems.append("The photo is brighter than almost all training photos.")
        if m["coverage"] < lim["coverage_min"]:
            problems.append("Too little of the retina is in the frame.")
        status = "poor" if problems else "good"
        if d > lim["distance_reject"]:
            status = "reject"
        elif d > lim["distance_warn"]:
            problems.append("This photo looks different from the training photos, "
                            "so treat the result with extra caution.")
            status = "poor"
        return {"status": status, "problems": problems, "distance": d, **m}
