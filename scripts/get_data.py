"""Fetch the datasets into data/raw/ (git-ignored).

Shenzhen is downloaded from Figshare. HVDROPDB is unpacked from a local .rar if one is
present; it is the external test set only, so training works without it.
"""
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from rop.download import fetch

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SHENZHEN = RAW / "shenzhen"

SHENZHEN_FILES = [
    ("dataset.zip", 65156070, "a7ec637edf420aafbaaaee220282487f"),
    ("info.xlsx", 65156304, "beaf83075667f0929d46c3de2eaf454b"),
]

# Searched in order; override with ROP_HVDROPDB_RAR.
HVD_CANDIDATES = [
    Path.home() / "Desktop/ROP Mini Project/HVDROPDB_RetCam_Neo_Classification.rar",
    Path.home() / "OneDrive/Desktop/ROP Mini Project/HVDROPDB_RetCam_Neo_Classification.rar",
    Path.home() / "Downloads/HVDROPDB_RetCam_Neo_Classification.rar",
]


def _find_rar() -> Path | None:
    env = os.environ.get("ROP_HVDROPDB_RAR")
    if env:
        p = Path(env)
        return p if p.exists() else None
    return next((p for p in HVD_CANDIDATES if p.exists()), None)


def _extract_argv(rar: Path, dest: Path) -> list[str] | None:
    """The command that unpacks `rar` into `dest`, or None if no tool is installed."""
    if (exe := shutil.which("unar")):
        return [exe, "-q", "-o", str(dest), str(rar)]
    for cand in [shutil.which("7z"), r"C:\Program Files\7-Zip\7z.exe"]:
        if cand and Path(cand).exists():
            return [str(cand), "x", "-y", f"-o{dest}", str(rar)]  # 7-Zip joins -o to the path
    return None


def get_shenzhen() -> None:
    for name, fid, md5 in SHENZHEN_FILES:
        fetch(f"https://ndownloader.figshare.com/files/{fid}", SHENZHEN / name, md5)
    if not (SHENZHEN / "images").exists():
        with zipfile.ZipFile(SHENZHEN / "dataset.zip") as z:
            z.extractall(SHENZHEN / "images")
    print("shenzhen images:", len(list(SHENZHEN.rglob("*.jpg"))))


def get_hvdropdb() -> None:
    hvd = RAW / "hvdropdb"
    if hvd.exists():
        print("hvdropdb images:", len(list(hvd.rglob("*.png"))))
        return
    rar = _find_rar()
    if rar is None:
        print("hvdropdb: no .rar found, skipping the external test set.", file=sys.stderr)
        print("  Set ROP_HVDROPDB_RAR to its path and re-run to add it.", file=sys.stderr)
        return
    argv = _extract_argv(rar, hvd)
    if argv is None:
        print("hvdropdb: install unar or 7-Zip to unpack the .rar, skipping.", file=sys.stderr)
        return
    hvd.mkdir(parents=True)
    subprocess.run(argv, check=True)
    print("hvdropdb images:", len(list(hvd.rglob("*.png"))))


def main() -> None:
    get_shenzhen()
    get_hvdropdb()


if __name__ == "__main__":
    main()
