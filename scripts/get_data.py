"""Fetch the two datasets into data/raw/ (git-ignored)."""
import shutil
import subprocess
import zipfile
from pathlib import Path

from rop.download import fetch

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SHENZHEN = RAW / "shenzhen"
HVD_RAR = Path.home() / "Desktop/ROP Mini Project/HVDROPDB_RetCam_Neo_Classification.rar"
SCRATCH = Path("/tmp/claude-1000/s/334190412749/scratchpad/dl/sz")  # optional local copies


def main() -> None:
    for name, fid, md5 in [
        ("dataset.zip", 65156070, "a7ec637edf420aafbaaaee220282487f"),
        ("info.xlsx", 65156304, "beaf83075667f0929d46c3de2eaf454b"),
    ]:
        url = f"https://ndownloader.figshare.com/files/{fid}"
        local = SCRATCH / ("ds.zip" if name == "dataset.zip" else name)
        # reuse a local copy if it has the right checksum, else download
        src = local.as_uri() if local.exists() else url
        try:
            fetch(src, SHENZHEN / name, md5)
        except ValueError:
            fetch(url, SHENZHEN / name, md5)
    if not (SHENZHEN / "images").exists():
        with zipfile.ZipFile(SHENZHEN / "dataset.zip") as z:
            z.extractall(SHENZHEN / "images")
    hvd = RAW / "hvdropdb"
    if not hvd.exists():
        hvd.mkdir(parents=True)
        subprocess.run(["unar", "-q", "-o", str(hvd), str(HVD_RAR)], check=True)
    print("shenzhen images:", len(list(SHENZHEN.rglob("*.jpg"))))
    print("hvdropdb images:", len(list(hvd.rglob("*.png"))))


if __name__ == "__main__":
    main()
