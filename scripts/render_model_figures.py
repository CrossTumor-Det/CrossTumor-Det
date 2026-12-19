#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image, ImageOps

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE_DIR), str(CODE_DIR / "ultralytics")]


def _load_image_and_boxes(img_path: Path, lbl_path: Path, size: int = 384) -> tuple[np.ndarray, list[list[float]]]:
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB").resize((size, size), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    boxes = []
    if lbl_path.is_file():
        for ln in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) == 5:
                _, cx, cy, bw, bh = map(float, parts)
                boxes.append([(cx - bw / 2) * size, (cy - bh / 2) * size, (cx + bw / 2) * size, (cy + bh / 2) * size])
    return arr, boxes


def _iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-9)


def _predict_all(yolo_cls, weights: Path, img_dir: Path, device: str, imgsz: int, size: int, conf: float = 0.05) -> dict[str, list[list[float]]]:
    model = yolo_cls(str(weights))
    out: dict[str, list[list[float]]] = {}
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        with Image.open(p) as im:
            im_t = ImageOps.exif_transpose(im)
            ow, oh = im_t.size
        res = model.predict(str(p), imgsz=imgsz, conf=conf, iou=0.7, device=device, verbose=False, save=False)[0]
        preds = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            scores = res.boxes.conf.cpu().numpy()
            sx, sy = size / float(ow), size / float(oh)
            for box, sc in zip(xyxy, scores):
                preds.append([box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy, float(sc)])
            preds.sort(key=lambda r: -r[4])
        out[p.stem] = preds
    return out


def _draw_box(ax, box, color, label=None, ls="-", lw=1.6, size=384):
    x1, y1, x2, y2 = box[:4]
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=lw, linestyle=ls))
    if label:
        ty = y1 - 4 if y1 > 22 else y2 + 4
        va = "bottom" if y1 > 22 else "top"
        tx = min(max(x1, 4), size - 6)
        ha = "left" if tx < size - 80 else "right"
        ax.text(
            tx, ty, label, fontsize=6.4, color="white", fontweight="bold", ha=ha, va=va,
            bbox=dict(boxstyle="square,pad=0.14", facecolor=color, edgecolor="none", alpha=0.88),
        )


def _select_qual(stems, gts, base_p, ctd_p, k=3, vis_conf=0.25):
    scored = []
    for s in stems:
        if not gts[s]:
            continue
        gt = gts[s][0]
        b_vis = [p for p in base_p.get(s, []) if p[4] >= vis_conf]
        c_vis = [p for p in ctd_p.get(s, []) if p[4] >= vis_conf]
        b_best = max((_iou(gt, p) for p in b_vis), default=0.0)
        c_best = max((_iou(gt, p) for p in c_vis), default=0.0)
        c_fp = sum(1 for p in c_vis if _iou(gt, p) < 0.3)
        margin_ok = gt[1] > 18 and gt[3] < 366
        if c_best >= 0.60 and c_fp == 0 and margin_ok:
            miss_bonus = 1.0 if b_best < 0.5 else 0.0
            scored.append((miss_bonus, c_best - b_best, c_best, s))
    scored.sort(reverse=True)
    return [x[3] for x in scored[:k]]


def _select_failures(stems, gts, ctd_p, k_fp=3, k_fn=3, vis_conf=0.25):
    fps, fns = [], []
    for s in stems:
        gt_list = gts[s]
        if not gt_list:
            continue
        c_vis = [p for p in ctd_p.get(s, []) if p[4] >= vis_conf]
        unmatched_fp = [p for p in c_vis if max(_iou(g, p) for g in gt_list) < 0.2]
        if unmatched_fp:
            fps.append((unmatched_fp[0][4], s, unmatched_fp[0]))
        best_iou = max((_iou(g, p) for g in gt_list for p in c_vis), default=0.0)
        if best_iou < 0.5:
            area = (gt_list[0][2] - gt_list[0][0]) * (gt_list[0][3] - gt_list[0][1])
            fns.append((1.0 - best_iou, -area, s))
    fps.sort(reverse=True)
    fns.sort(reverse=True)
    return [(x[1], x[2]) for x in fps[:k_fp]], [x[2] for x in fns[:k_fn]]


def _save(fig, pdf_path: Path, png_path: Path | None, dpi: int = 350):
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format="pdf", dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.05)


def _render_qualitative(b2f_pack, f2b_pack, out_dir: Path, png_dir: Path | None, size: int, vis_conf: float):
    fig = Figure(figsize=(7.25, 3.85))
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 6)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.87, bottom=0.06, wspace=0.04, hspace=0.06)
    cols = ["GT", "YOLO11n", "CrossTumor-Det"]
    for bi, (title, stems, imgs, gts, bp, cp) in enumerate((
        ("Br35H → Figshare", *b2f_pack),
        ("Figshare → Br35H", *f2b_pack),
    )):
        off = bi * 3
        fig.text(0.275 if bi == 0 else 0.755, 0.945, title, ha="center", va="center", fontsize=8.8, fontweight="bold")
        for r, s in enumerate(stems):
            arr = imgs[s]
            for c in range(3):
                ax = axes[r, off + c]
                ax.imshow(arr)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor("#CBD5E1")
                    sp.set_linewidth(0.55)
                if r == 0:
                    ax.set_title(cols[c], fontsize=7.6, pad=4, fontweight="bold")
                if c == 0:
                    for g in gts[s]:
                        _draw_box(ax, g, "#16A34A", "GT", lw=1.6, size=size)
                    ax.set_ylabel(f"Case {r + 1}" if bi == 0 else "", fontsize=7.5, labelpad=4)
                elif c == 1:
                    vis = [p for p in bp.get(s, []) if p[4] >= vis_conf][:3]
                    for p in vis:
                        _draw_box(ax, p, "#2563EB", f"{p[4]:.2f}", lw=1.5, size=size)
                    if not vis:
                        ax.text(0.5, 0.06, "No detection", transform=ax.transAxes, ha="center", va="bottom",
                                fontsize=6.2, color="#F8FAFC", bbox=dict(facecolor="#334155", alpha=0.72, edgecolor="none", pad=1.4))
                else:
                    vis = [p for p in cp.get(s, []) if p[4] >= vis_conf][:3]
                    for p in vis:
                        _draw_box(ax, p, "#DC2626", f"{p[4]:.2f}", lw=1.5, size=size)
                    if not vis:
                        ax.text(0.5, 0.06, "No detection", transform=ax.transAxes, ha="center", va="bottom",
                                fontsize=6.2, color="#F8FAFC", bbox=dict(facecolor="#334155", alpha=0.72, edgecolor="none", pad=1.4))
    handles = [
        Line2D([0], [0], color="#16A34A", lw=1.6, label="Ground Truth"),
        Line2D([0], [0], color="#2563EB", lw=1.5, label="YOLO11n (conf ≥ 0.25)"),
        Line2D([0], [0], color="#DC2626", lw=1.5, label="CrossTumor-Det (conf ≥ 0.25)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.3, bbox_to_anchor=(0.51, 0.00))
    _save(fig, out_dir / "fig_qualitative.pdf", png_dir / "fig_qualitative.png" if png_dir else None)


def _render_failures(fp_items, fn_items, imgs, gts, ctd_p, out_dir: Path, png_dir: Path | None, size: int, vis_conf: float):
    fig = Figure(figsize=(5.6, 3.85))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.90, bottom=0.10, wspace=0.06, hspace=0.18)
    for c, (s, fp_box) in enumerate(fp_items):
        ax = axes[0, c]
        ax.imshow(imgs[s])
        ax.set_xticks([]); ax.set_yticks([])
        for g in gts[s]:
            _draw_box(ax, g, "#16A34A", None, lw=1.5, size=size)
        _draw_box(ax, fp_box, "#DC2626", f"FP {fp_box[4]:.2f}", ls="--", lw=1.5, size=size)
        ax.set_title(f"Br35H → Figshare (conf={fp_box[4]:.2f})", fontsize=6.9, pad=3)
        if c == 0:
            ax.set_ylabel("(a) False Positives", fontsize=7.8, fontweight="bold", labelpad=5)
    for c, s in enumerate(fn_items):
        ax = axes[1, c]
        ax.imshow(imgs[s])
        ax.set_xticks([]); ax.set_yticks([])
        for g in gts[s]:
            _draw_box(ax, g, "#F59E0B", "Missed", ls="--", lw=1.6, size=size)
        for p in [x for x in ctd_p.get(s, []) if x[4] >= vis_conf][:2]:
            _draw_box(ax, p, "#DC2626", f"{p[4]:.2f}", ls="--", lw=1.2, size=size)
        ax.set_title("Br35H → Figshare (1 missed)", fontsize=6.9, pad=3)
        if c == 0:
            ax.set_ylabel("(b) False Negatives", fontsize=7.8, fontweight="bold", labelpad=5)
    handles = [
        Line2D([0], [0], color="#16A34A", lw=1.5, label="Ground Truth"),
        Line2D([0], [0], color="#DC2626", lw=1.5, ls="--", label="False Positive"),
        Line2D([0], [0], color="#F59E0B", lw=1.6, ls="--", label="Missed (FN)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.4, bbox_to_anchor=(0.52, 0.01))
    _save(fig, out_dir / "fig_failure_cases.pdf", png_dir / "fig_failure_cases.png" if png_dir else None)


def _detect_p3_layer(net) -> int:
    src = net.model[-1].f
    return int(src[0] if isinstance(src, (list, tuple)) else src)


def _extract_p3_features(yolo_cls, weights: Path, layer_idx: int | None, img_paths: list[Path], lbl_dir: Path, device: str, imgsz: int) -> np.ndarray:
    model = yolo_cls(str(weights))
    net = model.model.to(device).float().eval()
    if layer_idx is None:
        layer_idx = _detect_p3_layer(net)
    buf: list[torch.Tensor] = []
    handle = net.model[layer_idx].register_forward_hook(lambda _m, _i, o: buf.append(o.detach().float()))
    feats = []
    try:
        with torch.no_grad():
            for p in img_paths:
                with Image.open(p) as im:
                    arr = np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((imgsz, imgsz), Image.BILINEAR), dtype=np.float32) / 255.0
                t = torch.from_numpy(arr.transpose(2, 0, 1))[None].to(device)
                buf.clear()
                _ = net(t)
                fmap = buf[0][0]
                _, hf, wf = fmap.shape
                lp = lbl_dir / (p.stem + ".txt")
                if lp.is_file():
                    lines = [ln.strip().split() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
                else:
                    lines = []
                if lines:
                    _, cx, cy, bw, bh = map(float, lines[0])
                    x1 = max(0, int((cx - bw / 2) * wf))
                    y1 = max(0, int((cy - bh / 2) * hf))
                    x2 = min(wf, max(x1 + 1, int(np.ceil((cx + bw / 2) * wf))))
                    y2 = min(hf, max(y1 + 1, int(np.ceil((cy + bh / 2) * hf))))
                    vec = fmap[:, y1:y2, x1:x2].mean(dim=(1, 2)).cpu().numpy()
                    feats.append(vec)
    finally:
        handle.remove()
    return np.asarray(feats, dtype=np.float32)


def _render_tsne(yolo_cls, ckpts: list[tuple[str, Path, int | None]], src_dir: Path, src_lbl: Path, tgt_dir: Path, tgt_lbl: Path,
                 out_dir: Path, png_dir: Path | None, device: str, imgsz: int, max_n: int = 180):
    from sklearn.manifold import TSNE

    src_imgs = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:max_n]
    tgt_imgs = sorted(p for p in tgt_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:max_n]
    fig = Figure(figsize=(7.25, 2.25))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(ckpts))
    fig.subplots_adjust(left=0.02, right=0.99, top=0.84, bottom=0.18, wspace=0.08)
    for ax, (title, wpath, lidx) in zip(axes, ckpts):
        fs = _extract_p3_features(yolo_cls, wpath, lidx, src_imgs, src_lbl, device, imgsz)
        ft = _extract_p3_features(yolo_cls, wpath, lidx, tgt_imgs, tgt_lbl, device, imgsz)
        x = np.concatenate([fs, ft], axis=0)
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
        perp = min(30, max(5, len(x) // 10))
        emb = TSNE(n_components=2, perplexity=perp, random_state=0, init="pca", learning_rate="auto").fit_transform(x)
        ax.scatter(emb[: len(fs), 0], emb[: len(fs), 1], s=9, c="#2563EB", alpha=0.58, edgecolors="none", label="Source (Br35H)")
        ax.scatter(emb[len(fs) :, 0], emb[len(fs) :, 1], s=9, c="#DC2626", alpha=0.58, edgecolors="none", label="Target (Figshare)")
        ax.set_title(title, fontsize=8.0, fontweight="bold", pad=5)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.7)
    handles = [
        Patch(facecolor="#2563EB", alpha=0.7, label="Source (Br35H)"),
        Patch(facecolor="#DC2626", alpha=0.7, label="Target (Figshare)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7.8, bbox_to_anchor=(0.505, 0.01))
    _save(fig, out_dir / "fig_tsne.pdf", png_dir / "fig_tsne.png" if png_dir else None)


def _gradcam_map(yolo_cls, weights: Path, layer_idx: int | None, img_arr: np.ndarray, device: str, imgsz: int) -> np.ndarray:
    model = yolo_cls(str(weights))
    net = model.model.to(device).float().eval()
    if layer_idx is None:
        layer_idx = _detect_p3_layer(net)
    for p in net.parameters():
        p.requires_grad_(True)
    acts: list[torch.Tensor] = []
    grads: list[torch.Tensor] = []
    h_f = net.model[layer_idx].register_forward_hook(lambda _m, _i, o: acts.append(o))
    h_b = net.model[layer_idx].register_full_backward_hook(lambda _m, _gi, go: grads.append(go[0]))
    try:
        im = Image.fromarray((img_arr * 255).astype(np.uint8)).resize((imgsz, imgsz), Image.BILINEAR)
        t = torch.from_numpy(np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0)[None].to(device)
        net.zero_grad(set_to_none=True)
        out = net(t)
        preds = out[0] if isinstance(out, tuple) else out
        scores = preds[0, 4, :]
        top_score = scores.topk(min(10, scores.numel())).values.sum()
        top_score.backward()
        a = acts[0][0].detach()
        g = grads[0][0].detach()
        w = g.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((w * a).sum(dim=0, keepdim=True))[None]
        cam = F.avg_pool2d(cam, kernel_size=5, stride=1, padding=2)
        cam = F.interpolate(cam, size=img_arr.shape[:2], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        cam = cam - cam.min()
        cam = cam / max(float(cam.max()), 1e-6)
        return cam
    finally:
        h_f.remove()
        h_b.remove()


def _render_gradcam(yolo_cls, rows_spec, base_b2f, ctd_b2f, base_f2b, ctd_f2b, out_dir: Path, png_dir: Path | None, device: str, imgsz: int, size: int):
    n = len(rows_spec)
    fig = Figure(figsize=(4.45, 1.38 * n + 0.45))
    FigureCanvasAgg(fig)
    axes = fig.subplots(n, 3)
    fig.subplots_adjust(left=0.14, right=0.88, top=0.92, bottom=0.04, wspace=0.05, hspace=0.06)
    cmap = mpl.colormaps["inferno"]
    titles = ["(a) MRI + GT", "(b) YOLO11n", "(c) CrossTumor-Det"]
    for r, (row_lbl, direction, arr, gt_list) in enumerate(rows_spec):
        bw, cw = (base_b2f, ctd_b2f) if direction == "B2F" else (base_f2b, ctd_f2b)
        cb = _gradcam_map(yolo_cls, bw, None, arr, device, imgsz)
        cc = _gradcam_map(yolo_cls, cw, None, arr, device, imgsz)
        gray = arr.mean(axis=2, keepdims=True)
        gray_rgb = np.repeat(gray, 3, axis=2)
        for c, mode in enumerate(("gt", "b", "c")):
            ax = axes[r, c]
            if mode == "gt":
                ax.imshow(arr)
                for g in gt_list:
                    _draw_box(ax, g, "#22C55E", None, lw=1.5, size=size)
            elif mode == "b":
                ov = 0.55 * gray_rgb + 0.45 * cmap(cb)[..., :3]
                ax.imshow(np.clip(ov, 0, 1))
                for g in gt_list:
                    _draw_box(ax, g, "#22C55E", None, ls="--", lw=1.0, size=size)
            else:
                ov = 0.55 * gray_rgb + 0.45 * cmap(cc)[..., :3]
                ax.imshow(np.clip(ov, 0, 1))
                for g in gt_list:
                    _draw_box(ax, g, "#22C55E", None, ls="--", lw=1.0, size=size)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=7.8, fontweight="bold", pad=4)
            if c == 0:
                ax.set_ylabel(row_lbl, fontsize=7.0, fontweight="bold", labelpad=5)
    cax = fig.add_axes([0.905, 0.14, 0.025, 0.70])
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(0, 1))
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Normalized activation", fontsize=7.0)
    cbar.ax.tick_params(labelsize=6.4)
    _save(fig, out_dir / "fig_gradcam.pdf", png_dir / "fig_gradcam.png" if png_dir else None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render qualitative, failure, t-SNE, and Grad-CAM figures from SWA weights.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--base-b2f", type=Path, required=True)
    parser.add_argument("--ctd-b2f", type=Path, required=True)
    parser.add_argument("--dr-b2f", type=Path, required=True)
    parser.add_argument("--drfgc-b2f", type=Path, required=True)
    parser.add_argument("--base-f2b", type=Path, required=True)
    parser.add_argument("--ctd-f2b", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--png-dir", type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--panel-size", type=int, default=384)
    parser.add_argument("--vis-conf", type=float, default=0.25)
    args = parser.parse_args()

    from ultralytics import YOLO

    fg_img = args.data_root / "BrainTumor_detection/images/test"
    fg_lbl = args.data_root / "BrainTumor_detection/labels/test"
    br_img = args.data_root / "br35h-simple/images/val"
    br_lbl = args.data_root / "br35h-simple/labels/val"
    br_tr_img = args.data_root / "br35h-simple/images/train"
    br_tr_lbl = args.data_root / "br35h-simple/labels/train"

    sz = args.panel_size
    fg_imgs, fg_gts = {}, {}
    for p in sorted(fg_img.iterdir()):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            fg_imgs[p.stem], fg_gts[p.stem] = _load_image_and_boxes(p, fg_lbl / (p.stem + ".txt"), sz)
    br_imgs, br_gts = {}, {}
    for p in sorted(br_img.iterdir()):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            br_imgs[p.stem], br_gts[p.stem] = _load_image_and_boxes(p, br_lbl / (p.stem + ".txt"), sz)

    bp_b2f = _predict_all(YOLO, args.base_b2f, fg_img, args.device, args.imgsz, sz)
    cp_b2f = _predict_all(YOLO, args.ctd_b2f, fg_img, args.device, args.imgsz, sz)
    bp_f2b = _predict_all(YOLO, args.base_f2b, br_img, args.device, args.imgsz, sz)
    cp_f2b = _predict_all(YOLO, args.ctd_f2b, br_img, args.device, args.imgsz, sz)

    with mpl.rc_context({"font.family": "serif", "font.size": 8.0, "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42}):
        q_b2f = _select_qual(sorted(fg_imgs), fg_gts, bp_b2f, cp_b2f, 3, args.vis_conf)
        q_f2b = _select_qual(sorted(br_imgs), br_gts, bp_f2b, cp_f2b, 3, args.vis_conf)
        _render_qualitative((q_b2f, fg_imgs, fg_gts, bp_b2f, cp_b2f), (q_f2b, br_imgs, br_gts, bp_f2b, cp_f2b), args.out_dir, args.png_dir, sz, args.vis_conf)
        print("QUAL:", q_b2f, q_f2b, flush=True)

        fps, fns = _select_failures(sorted(fg_imgs), fg_gts, cp_b2f, 3, 3, args.vis_conf)
        _render_failures(fps, fns, fg_imgs, fg_gts, cp_b2f, args.out_dir, args.png_dir, sz, args.vis_conf)
        print("FAIL:", [x[0] for x in fps], fns, flush=True)

        _render_tsne(
            YOLO,
            [
                ("(a) Source-only", args.base_b2f, None),
                ("(b) +DR", args.dr_b2f, None),
                ("(c) +DR+FGC", args.drfgc_b2f, None),
                ("(d) CrossTumor-Det", args.ctd_b2f, None),
            ],
            br_tr_img, br_tr_lbl, fg_img, fg_lbl, args.out_dir, args.png_dir,
            "cuda:0" if args.device.isdigit() else args.device, args.imgsz,
        )
        print("TSNE_OK", flush=True)

        rows_spec = [
            ("B→F #1", "B2F", fg_imgs[q_b2f[0]], fg_gts[q_b2f[0]]),
            ("B→F #2", "B2F", fg_imgs[q_b2f[1]], fg_gts[q_b2f[1]]),
            ("F→B #1", "F2B", br_imgs[q_f2b[0]], br_gts[q_f2b[0]]),
            ("F→B #2", "F2B", br_imgs[q_f2b[1]], br_gts[q_f2b[1]]),
        ]
        _render_gradcam(
            YOLO, rows_spec, args.base_b2f, args.ctd_b2f, args.base_f2b, args.ctd_f2b,
            args.out_dir, args.png_dir, "cuda:0" if args.device.isdigit() else args.device, args.imgsz, sz,
        )
        print("GRADCAM_OK", flush=True)


if __name__ == "__main__":
    main()
