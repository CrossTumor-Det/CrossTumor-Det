#!/usr/bin/env python3
"""Perceptual-hash leakage audit across two image lists.

Computes a 64-bit difference hash (dHash) for every image and reports pairs
whose Hamming distance is at most ``--thr``. Use it to check that no
near-duplicate slice appears in both a training and an evaluation split,
within or across datasets.

Usage:
    python scripts/leak_audit.py --a splits/br35h_train.txt --b splits/br35h_val.txt --thr 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def dhash(path: str, size: int = 8) -> int:
    """Compute a 64-bit difference hash for an image."""
    im = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def load(paths_file: str, root: str) -> tuple[list[str], np.ndarray]:
    raw = [p.strip() for p in Path(paths_file).read_text(encoding="utf-8").splitlines() if p.strip()]
    paths = [p if Path(p).is_absolute() else str(Path(root) / p) for p in raw]
    hashes = np.array([dhash(p) for p in paths], dtype=np.uint64)
    return paths, hashes


def popcount(x: np.ndarray) -> np.ndarray:
    """Vectorized popcount for a uint64 array."""
    c = np.zeros(x.shape, dtype=np.uint8)
    for i in range(64):
        c += ((x >> np.uint64(i)) & np.uint64(1)).astype(np.uint8)
    return c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True, help="first image list (.txt)")
    ap.add_argument("--b", required=True, help="second image list (.txt)")
    ap.add_argument("--root", default=None, help="root used to resolve relative paths in both lists")
    ap.add_argument("--root-a", default=None, help="root for list A (overrides --root)")
    ap.add_argument("--root-b", default=None, help="root for list B (overrides --root)")
    ap.add_argument("--thr", type=int, default=4, help="Hamming-distance threshold")
    args = ap.parse_args()

    root_a = args.root_a or args.root or "."
    root_b = args.root_b or args.root or "."
    pa, ha = load(args.a, root_a)
    pb, hb = load(args.b, root_b)
    if len(ha) == 0 or len(hb) == 0:
        print(f"A={len(pa)} B={len(pb)}: empty list, nothing to check")
        return

    dist = popcount(ha[:, None] ^ hb[None, :])
    hits = np.argwhere(dist <= args.thr)
    print(f"A={len(pa)} B={len(pb)} thr={args.thr} near-duplicates={len(hits)}")
    for i, j in hits[:20]:
        print(f"  h={int(dist[i, j])} {Path(pa[i]).name} <-> {Path(pb[j]).name}")


if __name__ == "__main__":
    main()
