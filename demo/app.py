"""Demo server for the computer vision model.

    python -m demo.app            then open http://127.0.0.1:8000

Runs entirely on this machine and needs no internet connection.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
import statistics
import threading
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from rop.images import prepare_image
from rop.inference import Guard, Predictor, adjust, best_run
from rop.prepare import LABELS, read_manifest

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 25 * 1024 * 1024
LOW_CONFIDENCE = 0.6


def _data_url(im: Image.Image, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    im.save(buf, fmt, **({"quality": 92} if fmt == "JPEG" else {}))
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"


def _ramp(v: np.ndarray) -> np.ndarray:
    """0-1 to RGB: deep blue, cyan, pale yellow. Blue-green is rare in retinas, so it shows."""
    stops = np.array([[10, 20, 90], [0, 190, 215], [255, 250, 170]], dtype=np.float32)
    return np.stack([np.interp(v, [0, .5, 1], stops[:, c]) for c in range(3)], axis=-1)


def _heat_overlay(v: np.ndarray) -> Image.Image:
    alpha = np.clip((v - 0.15) / 0.5, 0, 1) * 235
    return Image.fromarray(np.dstack([_ramp(v), alpha]).astype(np.uint8), "RGBA")


def _heat_map(v: np.ndarray) -> Image.Image:
    return Image.fromarray((_ramp(v) * np.clip(v * 4, 0, 1)[..., None]).astype(np.uint8))


class Library:
    """Photos the model never trained on: the Shenzhen test split and the HVDROPDB set."""

    def __init__(self):
        m = read_manifest(ROOT / "data/processed/manifest.csv")
        self.photos = {}
        for r in m[m["split"] == "test"].itertuples():
            self._add(r, "shenzhen", r.source_name)
        ext = ROOT / "data/processed/external.csv"
        if ext.exists():
            for r in read_manifest(ext).itertuples():
                self._add(r, "india", r.source_name)
        raw = ROOT / "data/raw"
        self._raw = {("shenzhen", p.name): p for p in (raw / "shenzhen").rglob("*.jpg")}
        self._raw |= {("india", f"{p.parent.name}/{p.name}"): p for p in (raw / "hvdropdb").rglob("*.png")}

    def _add(self, r, source, name):
        self.photos[Path(r.image_path).stem] = {
            "path": ROOT / r.image_path, "label": r.label, "source": source, "name": name}

    def original(self, pid: str) -> Path:
        p = self.photos[pid]
        return self._raw.get((p["source"], p["name"]), p["path"])

    def pick(self, source: str, seed: int, n: int = 8) -> list[str]:
        """A random draw with every label represented equally. Nothing is hand-picked."""
        groups: dict[str, list[str]] = {}
        for pid, p in self.photos.items():
            if p["source"] == source:
                groups.setdefault(p["label"], []).append(pid)
        if not groups:
            return []
        rng = random.Random(seed)
        out = [pid for g in groups.values() for pid in rng.sample(g, min(n // len(groups), len(g)))]
        rng.shuffle(out)
        return out


def _summary(runs: Path, run: Path) -> dict:
    """Scores for the results view, read from the files evaluate.py wrote."""
    all_runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(runs.glob("*/metrics.json"))]
    out = {"run": run.name, "labels": list(LABELS), "modes": {}, "external": {}, "confusion": None}
    for mode in ("image", "fusion"):
        rs = [r for r in all_runs if r["mode"] == mode]
        if not rs:
            continue
        out["modes"][mode] = {
            level: {k: [statistics.mean(r[f"test_{level}_level"][k] for r in rs),
                        min(r[f"test_{level}_level"][k] for r in rs),
                        max(r[f"test_{level}_level"][k] for r in rs)]
                    for k in ("accuracy", "macro_f1", "any_rop_auroc",
                              "any_rop_sensitivity", "any_rop_specificity")}
            for level in ("image", "infant")}
        out["modes"][mode]["runs"] = len(rs)
        ext = [r["external_hvdropdb"] for r in rs if isinstance(r.get("external_hvdropdb"), dict)]
        if ext:
            out["external"][mode] = {
                cam: {"n": ext[0][cam]["n"], "n_rop": ext[0][cam]["n_rop"],
                      **{k: [statistics.mean(e[cam][k] for e in ext), min(e[cam][k] for e in ext),
                             max(e[cam][k] for e in ext)] for k in ("sensitivity", "specificity", "auroc")}}
                for cam in ext[0]}
    mine = next((r for r in all_runs if r["run"] == run.name), None)
    if mine:
        out["confusion"] = mine["test_image_level"]["confusion"]
    return out


def create_app(run: Path | None = None) -> FastAPI:
    run = Path(run) if run else best_run(ROOT / "runs")
    predictor, guard, library = Predictor(run), Guard.load(run), Library()
    lock = threading.Lock()  # one GPU, one photo at a time
    app = FastAPI(title="ROP screening demo", docs_url=None, redoc_url=None)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/photos")
    def photos(source: str = "shenzhen", seed: int = 1):
        if source not in ("shenzhen", "india"):
            raise HTTPException(404, "Unknown photo source.")
        return {"photos": library.pick(source, seed)}

    @app.get("/api/photos/{pid}.jpg")
    def photo(pid: str):
        if pid not in library.photos:
            raise HTTPException(404, "Unknown photo.")
        return FileResponse(library.photos[pid]["path"])

    @app.get("/api/photos/{pid}/label")
    def label(pid: str):
        if pid not in library.photos:
            raise HTTPException(404, "Unknown photo.")
        p = library.photos[pid]
        return {"label": p["label"], "source": p["source"]}

    @app.get("/api/results")
    def results():
        return _summary(ROOT / "runs", run)

    @app.post("/api/analyse")
    def analyse(photo_id: str | None = Form(None), file: UploadFile | None = File(None),
                rotate: float = Form(0, ge=-180, le=180), brightness: float = Form(1, ge=0.1, le=3),
                blur: float = Form(0, ge=0, le=15), target: str | None = Form(None)):
        if target is not None and target not in LABELS:
            raise HTTPException(422, "Unknown class.")
        if file is not None:
            data = file.file.read(MAX_UPLOAD + 1)
            if len(data) > MAX_UPLOAD:
                raise HTTPException(413, "That file is over 25 MB. Choose a smaller photo.")
            try:
                with Image.open(io.BytesIO(data)) as im:
                    original = ImageOps.exif_transpose(im).convert("RGB")
            except (UnidentifiedImageError, OSError, ValueError, SyntaxError,
                    Image.DecompressionBombError):
                raise HTTPException(415, "That file can't be opened as a photo. Use a JPG or PNG.")
        elif photo_id in library.photos:
            with Image.open(library.original(photo_id)) as im:
                original = im.convert("RGB")
        else:
            raise HTTPException(404, "Choose a photo first.")

        prepared = adjust(prepare_image(original, predictor.size), rotate, brightness, blur)
        with lock:
            a = predictor.analyse(prepared, None if target is None else LABELS.index(target))
        quality = guard.check(prepared, a.features)

        shown = original.copy()
        shown.thumbnail((720, 720))
        out = {"quality": quality, "original": _data_url(shown), "prepared": _data_url(prepared),
               "original_size": list(original.size)}
        if quality["status"] == "reject":
            return out
        top = int(a.probs.argmax())
        return out | {
            "probs": {n: float(p) for n, p in zip(LABELS, a.probs)},
            "predicted": LABELS[top], "confidence": float(a.probs[top]),
            "low_confidence": bool(a.probs[top] < LOW_CONFIDENCE),
            "any_rop": float(1 - a.probs[0]),
            "target": LABELS[a.target],
            "attention": _data_url(_heat_overlay(a.attention), "PNG"),
            "depths": [{"name": n, "image": _data_url(_heat_map(m))} for n, m in a.depth_maps],
        }

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main() -> None:
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="default: best image run on validation")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    app = create_app(args.run)
    print(f"\n  Open http://127.0.0.1:{args.port}\n", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
