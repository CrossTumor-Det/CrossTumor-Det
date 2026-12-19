from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

LABELS = {
    "yolo11n": "YOLO11n",
    "crosstumor_det": "CrossTumor-Det",
    "yolo11n_sdff": "YOLO11n + SDFF",
    "yolo11n_dr_fgc": "YOLO11n + DR + FGC",
    "yolov8n": "YOLOv8n",
    "yolov8n_dr_fgc": "YOLOv8n + DR + FGC",
}
COLORS = ("#225B89", "#BC4428", "#087F71", "#80529B", "#5F6870", "#AA7000", "#C05C96", "#418FC2")
STYLES = ("-", "-", "--", "-.", ":", "--", "-.", ":")


def read_curves(path, configs):
    curves = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            config, direction = row["config"], row["direction"]
            if configs and config not in configs:
                continue
            fp, sens = float(row["fp_per_slice"]), float(row["sens_mean"])
            std = float(row["sens_std"]) if row["sens_std"] != "n/a" else np.nan
            if direction not in ("B2F", "F2B") or not (0 <= sens <= 1 and 0 <= fp < math.inf):
                raise ValueError(f"Invalid FROC point: {row}")
            if not np.isnan(std) and not 0 <= std < math.inf:
                raise ValueError(f"Invalid FROC SD: {row}")
            curves[config, direction].append((fp, sens, std))
    names = {key[0] for key in curves}
    order = configs or [name for name in LABELS if name in names] + sorted(names.difference(LABELS))
    if not order:
        raise ValueError("No FROC curves found")
    for config in order:
        for direction in ("B2F", "F2B"):
            if not curves[config, direction]:
                raise ValueError(f"Missing {direction} curve for {config}")
    return order, curves


def plot(curves, order, max_fp):
    ncols = min(3, len(order))
    legend_rows = math.ceil(len(order) / ncols)
    height = 2.97 + legend_rows * 0.21
    fig = Figure(figsize=(7.25, height))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.083, right=0.982, top=1 - 0.32 / height,
                        bottom=(0.58 + 0.21 * legend_rows) / height, wspace=0.105)
    for ax, direction, title in zip(axes, ("B2F", "F2B"),
                                    (r"(a) Br35H $\rightarrow$ Figshare", r"(b) Figshare $\rightarrow$ Br35H")):
        for i, config in enumerate(order):
            fp, mean, sd = np.asarray(sorted(curves[config, direction])).T
            if np.any(np.diff(fp) <= 0) or np.any(np.diff(mean) < -1e-10):
                raise ValueError(f"Nonmonotone curve for {config} {direction}")
            if fp[-1] < max_fp:
                fp, mean, sd = np.r_[fp, max_fp], np.r_[mean, mean[-1]], np.r_[sd, sd[-1]]
            color = COLORS[i % len(COLORS)]
            if not np.isnan(sd).all():
                if np.isnan(sd).any():
                    raise ValueError(f"Incomplete standard deviations for {config} {direction}")
                ax.fill_between(fp, np.maximum(mean - sd, 0), np.minimum(mean + sd, 1),
                                color=color, alpha=0.14, linewidth=0, step="post")
            ax.step(fp, mean, where="post", color=color, linestyle=STYLES[(i + i // len(COLORS)) % len(STYLES)],
                    linewidth=1.6 if config == "crosstumor_det" else 1.15,
                    label=LABELS.get(config, config.replace("_", " ")), zorder=4 if config == "crosstumor_det" else 3)
        ax.set_title(title, pad=7)
        ax.set_xlim(0, max_fp)
        ax.set_ylim(0, 1.01)
        ax.set_yticks(np.linspace(0, 1, 6))
        if max_fp == 4:
            ax.set_xticks([0, 0.5, 1, 2, 3, 4], ["0", "0.5", "1", "2", "3", "4"])
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.set_xlabel("False positives per slice")
        ax.set_axisbelow(True)
        ax.grid(color="#D9DFE4", linewidth=0.45)
        ax.tick_params(width=0.65, length=3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Sensitivity")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=ncols, frameon=False,
               borderaxespad=0.35, handlelength=2.2, columnspacing=1.5, handletextpad=0.55)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description="Draw bidirectional FROC curves with one sample SD across seeds.")
    parser.add_argument("--curves", required=True, type=Path)
    parser.add_argument("--out-pdf", required=True, type=Path)
    parser.add_argument("--out-png", type=Path)
    parser.add_argument("--configs", nargs="+", help="Select models in legend order.")
    parser.add_argument("--max-fp", type=float, default=4.0)
    args = parser.parse_args(argv)
    if not 0 < args.max_fp < math.inf:
        parser.error("--max-fp must be finite and positive")
    order, curves = read_curves(args.curves, args.configs)
    with mpl.rc_context({"font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "mathtext.fontset": "dejavuserif", "axes.linewidth": 0.65, "pdf.fonttype": 42}):
        fig = plot(curves, order, args.max_fp)
        for path, fmt in ((args.out_pdf, "pdf"), (args.out_png, "png")):
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(path, format=fmt, dpi=450, bbox_inches="tight", pad_inches=0.06)


if __name__ == "__main__":
    main()
