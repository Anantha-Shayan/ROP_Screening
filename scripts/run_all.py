"""Train and evaluate every (mode, seed) combination, then write the report.

    python scripts/run_all.py --seeds 42 43 44

Skips a run that already has metrics.json, so it is safe to re-run after an
interruption. Pass --force to redo them.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(argv: list[str]) -> None:
    print("+", " ".join(argv[1:]), flush=True)
    subprocess.run(argv, check=True, cwd=ROOT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--modes", nargs="+", default=["image", "fusion"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    for seed in args.seeds:
        for mode in args.modes:
            run_dir = ROOT / "runs" / f"{mode}_s{seed}"
            if (run_dir / "metrics.json").exists() and not args.force:
                print(f"skipping {run_dir.name}, already evaluated", flush=True)
                continue
            if not (run_dir / "best.pt").exists() or args.force:
                run([PY, "-u", "scripts/train.py", "--mode", mode, "--seed", str(seed),
                     "--batch-size", str(args.batch_size), "--workers", str(args.workers)])
            run([PY, "-u", "scripts/evaluate.py", "--run", str(run_dir),
                 "--batch-size", str(args.batch_size), "--workers", str(args.workers),
                 "--bootstrap", str(args.bootstrap)])

    run([PY, "-u", "scripts/report.py"])
    print(f"all runs done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
