"""Build data/processed/ from data/raw/. Safe to re-run."""
import shutil
from pathlib import Path

import pandas as pd

from rop.images import preprocess_image
from rop.prepare import LABELS, assign_split, drop_duplicates, load_hvdropdb, load_shenzhen

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"


def process(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()
    new = []
    for i, src in enumerate(df["image_path"], 1):
        rel = Path("data/processed/images") / f"{prefix}_{i:04d}.jpg"  # no label in the name
        preprocess_image(src, ROOT / rel)
        new.append(str(rel))
    df["source_name"] = df["img_name"]
    df["image_path"] = new
    return df.drop(columns="img_name")


def main() -> None:
    if (OUT / "images").exists():
        shutil.rmtree(OUT / "images")
    OUT.mkdir(parents=True, exist_ok=True)

    sz = load_shenzhen(RAW / "shenzhen/info.xlsx", RAW / "shenzhen/images")
    sz, sz_drop = drop_duplicates(sz)
    sz = assign_split(sz)
    sz = process(sz, "sz")
    sz.to_csv(OUT / "manifest.csv", index=False)

    # The external set is optional: it needs a local .rar that may not be on this machine.
    hv = load_hvdropdb(RAW / "hvdropdb")
    if len(hv):
        hv, hv_drop = drop_duplicates(hv)
        hv = process(hv, "hv")
        hv.to_csv(OUT / "external.csv", index=False)
        dropped = pd.concat([sz_drop.assign(dataset="shenzhen"), hv_drop.assign(dataset="hvdropdb")])
    else:
        print("no HVDROPDB images in data/raw/hvdropdb; external.csv not written")
        dropped = sz_drop.assign(dataset="shenzhen")
    dropped[["dataset", "img_name", "label", "reason"]].to_csv(OUT / "dropped.csv", index=False)

    lines = ["# Data report", "", "## Shenzhen (train / val / test)", ""]
    t = sz.pivot_table(index="label", columns="split", values="image_path", aggfunc="count", fill_value=0)
    t = t.reindex(list(LABELS))[["train", "val", "test"]]
    lines += ["Images per class and split:", "", "```", t.to_string(), "```", ""]
    inf = sz.groupby("split").infant_id.nunique()
    lines += [f"Infants: total {sz.infant_id.nunique()}, " + ", ".join(f"{s} {inf[s]}" for s in ['train', 'val', 'test']), ""]
    cl = sz.groupby("label").agg(images=("image_path", "count"), infants=("infant_id", "nunique"),
                                 mean_ga_weeks=("ga_weeks", "mean"), mean_bw_g=("bw_g", "mean")).reindex(list(LABELS)).round(1)
    lines += ["Per class:", "", "```", cl.to_string(), "```", ""]
    lines += [f"Missing birth weight: {int(sz.bw_g.isna().sum())} image(s); missing gestational age: {int(sz.ga_weeks.isna().sum())}", ""]
    lines += ["## HVDROPDB (external test)", ""]
    lines += (["```", hv.pivot_table(index="label", columns="camera", values="image_path",
                                     aggfunc="count", fill_value=0).to_string(), "```", ""]
              if len(hv) else ["Not available on this machine: the source .rar was not found.", ""])
    lines += ["## Dropped", "", "```", dropped.groupby(["dataset", "reason"]).size().to_string(), "```", ""]
    report = "\n".join(lines)
    (ROOT / "docs/data_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
