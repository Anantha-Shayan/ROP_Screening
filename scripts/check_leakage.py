"""Look for leakage that Phase 1's exact-duplicate removal would miss.

    python scripts/check_leakage.py

Phase 1 dropped images with identical bytes. Two near-identical frames of the same eye
landing in different splits would still inflate the score, so this compares every pair
with a difference hash, which survives small changes in brightness, crop and scale.

Exits non-zero if anything suspicious turns up, so it can gate a training run.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from rop.prepare import read_manifest

ROOT = Path(__file__).resolve().parents[1]


def dhash(path: Path, size: int = 16) -> np.ndarray:
    """A 256-bit perceptual hash: each bit says whether a pixel is brighter than its
    right-hand neighbour, which is stable under brightness and rescaling."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((size + 1, size), Image.LANCZOS), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    ap.add_argument("--max-distance", type=int, default=8,
                    help="Hamming distance under which two images count as near-identical")
    args = ap.parse_args()

    df = read_manifest(ROOT / args.manifest).reset_index(drop=True)
    hashes = np.stack([dhash(ROOT / p) for p in df["image_path"]])
    splits = df["split"].to_numpy()
    infants = df["infant_id"].to_numpy()
    print(f"hashed {len(df)} images")

    problems, within_infant = [], 0
    for i0 in range(0, len(df), 256):  # blocked, to keep the distance matrix small
        sl = slice(i0, min(i0 + 256, len(df)))
        dist = (hashes[sl, None, :] != hashes[None, :, :]).sum(axis=2)
        for bi, i in enumerate(range(sl.start, sl.stop)):
            for j in np.flatnonzero(dist[bi] <= args.max_distance):
                if j <= i:
                    continue
                if infants[i] == infants[j]:
                    within_infant += 1
                elif splits[i] != splits[j]:
                    problems.append((i, int(j), int(dist[bi][j])))

    shared = df.groupby("infant_id")["split"].nunique()
    n_shared = int((shared > 1).sum())

    print(f"infants appearing in more than one split: {n_shared}")
    print(f"near-duplicate pairs within one infant: {within_infant} (harmless: same split)")
    print(f"near-duplicate pairs across splits, different infants: {len(problems)}")
    for i, j, d in problems[:20]:
        print(f"  distance {d}: {splits[i]}/{infants[i]}/{df.loc[i, 'label']}"
              f"  <->  {splits[j]}/{infants[j]}/{df.loc[j, 'label']}")

    if n_shared or problems:
        print("\nLEAKAGE FOUND: fix the split before trusting any score.", file=sys.stderr)
        raise SystemExit(1)
    print("\nNo leakage found.")


if __name__ == "__main__":
    main()
