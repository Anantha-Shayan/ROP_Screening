"""Datasets and loaders for fine-tuning.

Clinical values are standardised with training-set statistics only, so val and test
tell the model nothing about themselves.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from rop.prepare import LABELS

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLINICAL_COLS = ("ga_weeks", "bw_g", "sex")


@dataclass
class ClinicalScaler:
    """Standardises gestational age and birth weight; encodes sex as 0/1."""

    ga_mean: float = 0.0
    ga_std: float = 1.0
    bw_mean: float = 0.0
    bw_std: float = 1.0
    ga_median: float = 0.0
    bw_median: float = 0.0
    sex_fill: float = 0.0

    @classmethod
    def fit(cls, train_df: pd.DataFrame) -> "ClinicalScaler":
        ga = pd.to_numeric(train_df["ga_weeks"], errors="coerce")
        bw = pd.to_numeric(train_df["bw_g"], errors="coerce")
        sex = train_df["sex"].map({"F": 0.0, "M": 1.0})
        ga_med, bw_med = float(ga.median()), float(bw.median())
        ga_f, bw_f = ga.fillna(ga_med), bw.fillna(bw_med)
        return cls(
            ga_mean=float(ga_f.mean()),
            ga_std=float(ga_f.std(ddof=0)) or 1.0,
            bw_mean=float(bw_f.mean()),
            bw_std=float(bw_f.std(ddof=0)) or 1.0,
            ga_median=ga_med,
            bw_median=bw_med,
            # Round so the fallback is a real category, not a halfway value.
            sex_fill=float(round(sex.mean())) if sex.notna().any() else 0.0,
        )

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        ga = pd.to_numeric(df["ga_weeks"], errors="coerce").fillna(self.ga_median)
        bw = pd.to_numeric(df["bw_g"], errors="coerce").fillna(self.bw_median)
        sex = df["sex"].map({"F": 0.0, "M": 1.0}).fillna(self.sex_fill)
        out = np.stack([
            (ga.to_numpy(float) - self.ga_mean) / self.ga_std,
            (bw.to_numpy(float) - self.bw_mean) / self.bw_std,
            sex.to_numpy(float),
        ], axis=1)
        if not np.isfinite(out).all():
            raise ValueError("clinical features contain NaN or inf after filling")
        return out.astype(np.float32)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ClinicalScaler":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def build_transform(train: bool, size: int = 384):
    if not train:
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        # Rotations are natural for fundus photos; colour is left mostly alone
        # because it differs between cameras and must not become a cue.
        transforms.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class RopDataset(Dataset):
    """Yields (image, clinical, label). Label is the index into rop.prepare.LABELS."""

    def __init__(self, df: pd.DataFrame, root: Path, train: bool,
                 scaler: ClinicalScaler | None = None, size: int = 384,
                 label_col: str = "label", labels: tuple[str, ...] = LABELS):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.tf = build_transform(train, size)
        self.labels = labels
        if scaler is None:
            self.clinical = np.zeros((len(self.df), 3), dtype=np.float32)
        else:
            self.clinical = scaler.transform(self.df)
        if label_col in self.df:
            self.y = self.df[label_col].map(lambda s: labels.index(s)).to_numpy(np.int64)
        else:
            self.y = np.full(len(self.df), -1, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        path = self.root / self.df.loc[i, "image_path"]
        with Image.open(path) as im:
            img = self.tf(im.convert("RGB"))
        return img, torch.from_numpy(self.clinical[i]), int(self.y[i])


def make_loader(df: pd.DataFrame, root: Path, train: bool, scaler: ClinicalScaler | None,
                batch_size: int = 16, num_workers: int = 4, size: int = 384) -> DataLoader:
    ds = RopDataset(df, root, train=train, scaler=scaler, size=size)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=num_workers > 0,
    )


def class_weights(train_df: pd.DataFrame) -> torch.Tensor:
    """Inverse-frequency weights, normalised to mean 1."""
    counts = train_df["label"].value_counts().reindex(list(LABELS)).fillna(0).to_numpy(float)
    w = np.where(counts > 0, counts.sum() / np.maximum(counts, 1), 0.0)
    w = w / w[w > 0].mean()
    return torch.tensor(w, dtype=torch.float32)
