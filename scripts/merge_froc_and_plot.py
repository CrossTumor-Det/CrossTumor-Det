#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge directional FROC CSVs under canonical labels and plot Figure 3.")
    parser.add_argument("--b2f-csv", type=Path, required=True)
    parser.add_argument("--f2b-csv", type=Path, required=True)
    parser.add_argument("--b2f-base", default="yolo11n")
    parser.add_argument("--f2b-base", default="yolo11n")
    parser.add_argument("--ours", default="crosstumor_det")
    parser.add_argument("--merged-csv", type=Path, required=True)
    parser.add_argument("--out-pdf", type=Path, required=True)
    parser.add_argument("--out-png", type=Path)
    parser.add_argument("--max-fp", type=float, default=4.0)
    args = parser.parse_args()

    mapping = {
        ("B2F", args.b2f_base): "yolo11n",
        ("B2F", args.ours): "crosstumor_det",
        ("F2B", args.f2b_base): "yolo11n",
        ("F2B", args.ours): "crosstumor_det",
    }
    rows = []
    for src_csv, direction in ((args.b2f_csv, "B2F"), (args.f2b_csv, "F2B")):
        with src_csv.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                canon = mapping.get((direction, row["config"]))
                if canon and row["direction"] == direction:
                    row["config"] = canon
                    rows.append(row)
    if not rows:
        raise ValueError("No matching FROC rows found")
    args.merged_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.merged_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config", "direction", "fp_per_slice", "sens_mean", "sens_std"])
        writer.writeheader()
        writer.writerows(rows)

    cmd = [
        sys.executable, "-B", str(CODE_DIR / "scripts" / "plot_froc.py"),
        "--curves", str(args.merged_csv),
        "--out-pdf", str(args.out_pdf),
        "--configs", "yolo11n", "crosstumor_det",
        "--max-fp", str(args.max_fp),
    ]
    if args.out_png is not None:
        cmd.extend(["--out-png", str(args.out_png)])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
