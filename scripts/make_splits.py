#!/usr/bin/env python3
"""Materialize the train/val/test splits declared in a YOLO data YAML.

The data YAML may reference splits as directories, lists of directories, or
.txt files. This script resolves them to sorted image-path lists and writes one
file per split under ``--out``.

Usage:
    python scripts/make_splits.py --data configs/figshare.yaml --out splits --name figshare
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect(root: Path, entry) -> list[str]:
    """Resolve a YAML split entry to a sorted list of image paths (relative to root when possible)."""
    if isinstance(entry, str):
        entry = [entry]
    paths: list[str] = []
    for item in entry:
        p = Path(item)
        if not p.is_absolute():
            p = root / p
        if p.is_dir():
            for x in sorted(p.rglob("*")):
                if x.suffix.lower() in IMG_EXTS:
                    paths.append(str(x.relative_to(root)) if x.is_relative_to(root) else str(x))
        elif p.suffix == ".txt":
            paths.extend(line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
        else:
            paths.append(str(p.relative_to(root)) if p.is_relative_to(root) else str(p))
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="YOLO data YAML")
    ap.add_argument("--out", default="splits", help="output directory")
    ap.add_argument("--name", required=True, help="dataset name, used as file prefix")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    root = Path(cfg.get("path", ".")).expanduser().resolve()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        if split not in cfg or cfg[split] is None:
            continue
        paths = collect(root, cfg[split])
        dst = out / f"{args.name}_{split}.txt"
        dst.write_text("\n".join(paths) + ("\n" if paths else ""), encoding="utf-8")
        print(f"{split}: {len(paths)} images -> {dst}")


if __name__ == "__main__":
    main()
