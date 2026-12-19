#!/usr/bin/env python3
"""Convert YOLO segmentation labels (polygons) to YOLO detection labels (boxes).

Each polygon is reduced to its tight axis-aligned bounding box. Labels that are
already in box format (4 coordinates) are copied through. Boxes with width or
height below ``--min-size`` (in normalized units) are dropped.

Usage:
    python scripts/convert_seg_to_det.py --src labels_seg --dst labels_det --min-px 4 --imgsz 512
"""

from __future__ import annotations

import argparse
from pathlib import Path


def polygon_to_box(coords: list[float]) -> tuple[float, float, float, float]:
    """Convert a normalized polygon (x1, y1, x2, y2, ...) to a normalized xywh box."""
    xs, ys = coords[0::2], coords[1::2]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0


def convert_line(line: str, min_norm: float) -> str | None:
    parts = line.split()
    if len(parts) < 5:
        return None
    cls, coords = parts[0], [float(v) for v in parts[1:]]
    if len(coords) == 4:
        x, y, w, h = coords
    else:
        x, y, w, h = polygon_to_box(coords)
    if w < min_norm or h < min_norm:
        return None
    return f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="directory with segmentation .txt labels")
    ap.add_argument("--dst", required=True, help="output directory for detection labels")
    ap.add_argument("--min-px", type=float, default=4.0, help="drop boxes smaller than this (pixels)")
    ap.add_argument("--imgsz", type=float, default=512.0, help="image size used to convert min-px to normalized units")
    args = ap.parse_args()

    min_norm = args.min_px / args.imgsz
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    n_in = n_out = n_drop = 0
    for f in sorted(src.rglob("*.txt")):
        out_lines = []
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            n_in += 1
            converted = convert_line(line, min_norm)
            if converted is None:
                n_drop += 1
            else:
                out_lines.append(converted)
                n_out += 1
        target = dst / f.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")

    print(f"labels in={n_in} out={n_out} dropped={n_drop} (min_px={args.min_px}, imgsz={args.imgsz})")


if __name__ == "__main__":
    main()
