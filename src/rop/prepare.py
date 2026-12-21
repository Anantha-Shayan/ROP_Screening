"""Build clean manifests from the raw Shenzhen and HVDROPDB downloads."""
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from rop.download import md5_of

LABELS = ("normal", "early", "stage3", "treated")
_PATTERNS = [
    (r"^Normal_\d+\.jpg$", "normal"),
    (r"^Stage_[12]_ROP_\d+\.jpg$", "early"),
    (r"^Stage_3_ROP_\d+\.jpg$", "stage3"),
    (r"^laser_scars_\d+\.jpg$", "treated"),
]


def label_from_name(img_name: str) -> str:
    for pat, label in _PATTERNS:
        if re.match(pat, img_name):
            return label
    raise ValueError(f"unknown image name: {img_name}")


def load_shenzhen(xlsx: Path, image_root: Path) -> pd.DataFrame:
    """Join the image sheet with the clinical sheet. image_root holds the class folders."""
    imgs = pd.read_excel(xlsx, sheet_name=0, dtype={"ID": str})
    clin = pd.read_excel(xlsx, sheet_name=1, dtype={"ID": str})
    clin = clin.rename(columns={
        "Gender": "sex",
        "Gestational age at birth(week)": "ga_w",
        "Gestational age at birth(day)": "ga_d",
        "Birth weight(g)": "bw_g",
    })
    df = imgs.merge(clin, on="ID", how="left", validate="many_to_one")
    paths = {p.name: p for p in Path(image_root).rglob("*.jpg")}
    df["image_path"] = df["img_name"].map(lambda n: str(paths[n]))
    df["label"] = df["img_name"].map(label_from_name)
    df["ga_weeks"] = df["ga_w"] + df["ga_d"] / 7
    # A birth weight of 0 g is the source sheet's way of saying "not recorded".
    # Left as 0 it reads as a real value nearly 1,200 g below the mean and drags
    # the training statistics with it, so it becomes missing here.
    df.loc[df["bw_g"] <= 0, "bw_g"] = pd.NA
    df["sex"] = df["sex"].map({"Female": "F", "Male": "M"})
    df = df.rename(columns={"ID": "infant_id"})
    return df[["image_path", "img_name", "infant_id", "eye", "label", "sex", "ga_weeks", "bw_g"]]


def drop_duplicates(df: pd.DataFrame):
    """Identical file bytes: keep the first by name if labels agree, drop all if they conflict.

    Returns (kept, dropped) where dropped has a 'reason' column.
    """
    df = df.copy()
    df["_md5"] = df["image_path"].map(lambda p: md5_of(Path(p)))
    keep_idx, drop_rows = [], []
    for _, g in df.sort_values("img_name").groupby("_md5", sort=False):
        if g["label"].nunique() > 1:
            drop_rows.append(g.assign(reason="conflicting labels for identical image"))
        else:
            keep_idx.append(g.index[0])
            if len(g) > 1:
                drop_rows.append(g.iloc[1:].assign(reason="exact duplicate"))
    kept = df.loc[sorted(keep_idx)].drop(columns="_md5").reset_index(drop=True)
    dropped = (pd.concat(drop_rows).drop(columns="_md5").reset_index(drop=True)
               if drop_rows else df.iloc[0:0].drop(columns="_md5").assign(reason=""))
    return kept, dropped


def assign_split(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Split by infant: 7 folds, fold 0 = test, fold 1 = val, rest = train."""
    out = df.copy().reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    out["split"] = "train"
    for fold, (_, idx) in enumerate(sgkf.split(out, out["label"], groups=out["infant_id"])):
        if fold == 0:
            out.loc[idx, "split"] = "test"
        elif fold == 1:
            out.loc[idx, "split"] = "val"
    return out


def load_hvdropdb(root: Path) -> pd.DataFrame:
    """External test set: folders like RetCam_Normal, Neo_ROP. No patient IDs."""
    rows = []
    for folder in sorted(Path(root).rglob("*_*")):
        m = re.match(r"^(RetCam|Neo)_(Normal|ROP)$", folder.name)
        if not (folder.is_dir() and m):
            continue
        for p in sorted(folder.glob("*.png")):
            rows.append({"image_path": str(p), "img_name": f"{folder.name}/{p.name}",
                         "label": m.group(2).lower(), "camera": m.group(1).lower()})
    return pd.DataFrame(rows)


def read_manifest(path: Path) -> pd.DataFrame:
    """Read a manifest CSV. Always use this: plain read_csv turns infant id 00095 into 95."""
    return pd.read_csv(path, dtype={"infant_id": str})
