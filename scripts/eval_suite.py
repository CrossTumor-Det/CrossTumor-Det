from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import NamedTuple

import numpy as np

CODE = Path(__file__).resolve().parents[1]
CORE = ("yolo11n", "yolo11n_sdff", "yolo11n_dr_fgc", "crosstumor_det", "yolov8n", "yolov8n_dr_fgc")
TIERS = ("small", "medium", "large")
BUDGETS = (0.5, 1.0, 2.0, 4.0)
METRICS = {"map50_95": "map50_95", "map50": "map50", "p": "precision", "r": "recall"}


class Matches(NamedTuple):
    scores: np.ndarray
    tp_flags: np.ndarray
    n_gt: int
    n_images: int


def _boxes(rows, columns):
    data = np.asarray(rows, dtype=float)
    if data.size == 0:
        return np.empty((0, columns))
    if data.ndim != 2 or data.shape[1] != columns or not np.isfinite(data).all():
        raise ValueError(f"Expected finite N x {columns} coordinates")
    size = data[:, 2:4] - data[:, :2]
    if (size < 0).any() or (columns == 4 and (size == 0).any()):
        raise ValueError("Invalid xyxy extents")
    return data


def _images(preds_by_img, gts_by_img):
    for key in dict.fromkeys((*gts_by_img, *preds_by_img)):
        pred = _boxes(preds_by_img.get(key, []), 5)
        gt = _boxes(gts_by_img.get(key, []), 4)
        left = np.maximum(gt[:, None, :2], pred[:, :2])
        right = np.minimum(gt[:, None, 2:], pred[:, 2:4])
        inter = np.maximum(right - left, 0).prod(axis=2)
        area_gt = (gt[:, 2:] - gt[:, :2]).prod(axis=1)
        area_pred = (pred[:, 2:4] - pred[:, :2]).prod(axis=1)
        iou = inter / (area_gt[:, None] + area_pred - inter)
        yield key, pred[:, 4], iou, area_gt, area_pred


def _assign(scores, iou, threshold, ignored):
    matched = np.full(len(scores), -1, dtype=int)
    available = np.ones(len(ignored), dtype=bool)
    for j in np.argsort(-scores, kind="stable"):
        if not available.any():
            break
        candidates = np.flatnonzero(available & (iou[:, j] >= threshold))
        if candidates.size:
            regular = candidates[~ignored[candidates]]
            if regular.size:
                candidates = regular
            index = candidates[iou[candidates, j].argmax()]
            available[index] = False
            matched[j] = index
    return matched


def _ultralytics_tp(iou, threshold):
    pairs = np.argwhere(iou >= threshold)
    if len(pairs) > 1:
        pairs = pairs[iou[pairs[:, 0], pairs[:, 1]].argsort()[::-1]]
        pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
        pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
    result = np.zeros(iou.shape[1], dtype=bool)
    result[pairs[:, 1]] = True
    return result


def match_detections_greedy(preds_by_img, gts_by_img, iou_thr=0.5, mode="conf") -> Matches:
    if mode not in ("conf", "iou") or not 0 < iou_thr <= 1:
        raise ValueError("Expected conf or iou matching and 0 < iou_thr <= 1")
    scores, tp = [], []
    n_images = n_gt = 0
    for _, conf, iou, areas, _ in _images(preds_by_img, gts_by_img):
        n_images += 1
        n_gt += len(areas)
        if mode == "iou":
            flags = _ultralytics_tp(iou, iou_thr)
        else:
            flags = _assign(conf, iou, iou_thr, np.zeros(len(areas), dtype=bool)) >= 0
        scores.extend(conf)
        tp.extend(flags)
    return Matches(*_rank(scores, tp), n_gt, n_images)


def _rank(scores, tp_flags):
    scores = np.asarray(scores, dtype=float)
    flags = np.asarray(tp_flags, dtype=bool)
    if scores.ndim != 1 or flags.shape != scores.shape or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Scores and flags must be parallel vectors with scores in [0, 1]")
    order = np.argsort(-scores, kind="stable")
    return scores[order], flags[order]


def compute_ap_all_point(scores, tp_flags, n_gt) -> float:
    if n_gt == 0:
        return float("nan")
    _, tp = _rank(scores, tp_flags)
    if not 0 <= tp.sum() <= n_gt:
        raise ValueError("Invalid ground-truth count")
    precision = tp.cumsum() / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(envelope[tp].sum() / n_gt)


def _at_budget(fp, sens, budgets):
    idx = np.searchsorted(fp, budgets, side="right")
    return np.r_[0.0, sens][idx]


def compute_froc(scores, tp_flags, n_gt, n_images, budgets=BUDGETS) -> dict:
    scores, tp = _rank(scores, tp_flags)
    if n_images <= 0 or n_gt <= 0 or tp.sum() > n_gt:
        raise ValueError("FROC needs a nonempty split with positive GT count and TP <= GT")
    ends = np.flatnonzero(np.diff(scores, append=-1))
    fp = (~tp).cumsum()[ends] / n_images
    sens = tp.cumsum()[ends] / n_gt
    peak = int(np.argmax(np.r_[0.0, sens]))
    return {
        "curve": list(zip(fp.tolist(), sens.tolist(), scores[ends].tolist())),
        "at_budget": dict(zip(budgets, _at_budget(fp, sens, budgets).tolist())),
        "peak": {"sensitivity": float(np.r_[0.0, sens][peak]), "fp_per_slice": float(np.r_[0.0, fp][peak])},
    }


def compute_ece(scores, tp_flags, n_bins=10, conf_thr=0.001) -> float:
    if n_bins < 1 or not 0 <= conf_thr <= 1:
        raise ValueError("Invalid ECE bins or threshold")
    scores, tp = _rank(scores, tp_flags)
    keep = scores >= conf_thr
    if not keep.any():
        return 0.0
    bins = np.minimum((scores[keep] * n_bins).astype(int), n_bins - 1)
    residuals = np.bincount(bins, weights=tp[keep] - scores[keep])
    return float(np.abs(residuals).sum() / keep.sum())


def _tier(areas):
    for boundary in (1024, 9216):
        areas[np.isclose(areas, boundary, rtol=1e-12, atol=0)] = boundary
    return np.searchsorted([1024, 9216], areas, side="right")


def compute_size_stratified_ap50(preds_by_img, gts_by_img, img_sizes, imgsz=640, iou_thr=0.5) -> dict:
    counts = dict.fromkeys(TIERS, 0)
    scores = {tier: [] for tier in TIERS}
    tp = {tier: [] for tier in TIERS}
    for key, conf, iou, area_gt, area_pred in _images(preds_by_img, gts_by_img):
        width, height = img_sizes[key]
        scale = imgsz**2 / (width * height)
        gt_tier, pred_tier = _tier(area_gt * scale), _tier(area_pred * scale)
        for i, tier in enumerate(TIERS):
            ignored = gt_tier != i
            counts[tier] += int((~ignored).sum())
            matched = _assign(conf, iou, iou_thr, ignored)
            positive = matched >= 0
            keep = (pred_tier == i) & ~positive
            keep[positive] = ~ignored[matched[positive]]
            scores[tier].extend(conf[keep])
            tp[tier].extend(positive[keep])
    return {
        tier: {"n_gt": n, "ap50": compute_ap_all_point(scores[tier], tp[tier], n) if n else None}
        for tier, n in counts.items()
    }


def _mean_std(values):
    if len(values) == 0:
        return None, None
    if not np.isfinite(values).all():
        raise ValueError("Non-finite seed metric")
    if np.ptp(values) == 0:
        return float(values[0]), 0.0 if len(values) > 1 else None
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else None


@lru_cache(maxsize=1)
def _quadrature():
    nodes, weights = np.polynomial.legendre.leggauss(96)
    z = (1 - nodes) / 2
    x = 1 - z**2
    return x**4, weights * x**3 * 2 * z


def _student_tail(statistic, df):
    if find_spec("scipy") is not None:
        from scipy.stats import t

        return float(t.sf(abs(statistic), df))
    theta = math.atan2(math.sqrt(df), abs(statistic))
    x, weights = _quadrature()
    density = np.sin(theta * x) ** (df - 1)
    norm = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
    return float(2 * theta * norm * np.dot(weights, density))


@lru_cache(maxsize=None)
def _critical(df):
    if find_spec("scipy") is not None:
        from scipy.stats import t

        return float(t.ppf(0.975, df))
    low, high = 0.0, 13.0
    for _ in range(50):
        mid = (low + high) / 2
        if _student_tail(mid, df) > 0.025:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def _ci95(mean, std, n):
    if std is None:
        return None, None
    half = _critical(n - 1) * std / math.sqrt(n)
    return mean - half, mean + half


def welch_ttest_summary(a, b) -> dict:
    na, nb = len(a), len(b)
    if min(na, nb) == 0:
        raise ValueError("Welch comparison needs nonempty groups")
    ma, sa = _mean_std(a)
    mb, sb = _mean_std(b)
    diff = ma - mb
    t_stat = df = p_value = d = None
    if min(na, nb) >= 2 and (sa or sb):
        va, vb = sa**2 / na, sb**2 / nb
        t_stat = diff / math.sqrt(va + vb)
        df = (va + vb) ** 2 / (va**2 / (na - 1) + vb**2 / (nb - 1))
        pooled = ((na - 1) * sa**2 + (nb - 1) * sb**2) / (na + nb - 2)
        d = diff / math.sqrt(pooled)
        p_value = min(1.0, 2 * _student_tail(t_stat, df))
    return {
        "n_a": na, "n_b": nb, "mean_a": ma, "std_a": sa, "mean_b": mb, "std_b": sb, "diff": diff,
        "t_stat": t_stat, "df": df, "p_value": p_value, "cohens_d": d,
        "ci95_a": _ci95(ma, sa, na), "ci95_b": _ci95(mb, sb, nb),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all():
        raise ValueError("Invalid p-values")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return adjusted.clip(0, 1).tolist()


def load_targets(root, split):
    from PIL import Image, ImageOps

    images = root / "images" / split
    labels = root / "labels" / split
    if not labels.is_dir():
        raise FileNotFoundError(labels)
    gts, sizes = {}, {}
    for path in sorted(images.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
            continue
        stem = path.stem
        if stem in sizes:
            raise ValueError(f"Duplicate image stem in {images}: {stem}")
        with Image.open(path) as im:
            width, height = ImageOps.exif_transpose(im).size
        sizes[stem] = width, height
        gts[stem] = []
        label = labels / (stem + ".txt")
        if not label.is_file():
            continue
        for line in label.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls, cx, cy, w, h = map(float, line.split())
            if cls != 0 or not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError(f"Invalid single-class YOLO label in {label}: {line}")
            gts[stem].append([
                (cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height
            ])
    if not any(gts.values()):
        raise ValueError(f"No GT objects in {images}")
    return gts, sizes


def load_predictions(path, sizes, conf_thr):
    aliases = defaultdict(list)
    for stem in sizes:
        aliases[str(int(stem)) if stem.isnumeric() else stem].append(stem)
    preds = defaultdict(list)
    detections = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(detections, list):
        raise ValueError(f"Expected a COCO detection list in {path}")
    for det in detections:
        image_id = str(det["image_id"])
        candidates = aliases.get(str(int(image_id)) if image_id.isnumeric() else image_id, [])
        if "file_name" in det:
            candidates = [stem for stem in candidates if stem == Path(det["file_name"]).stem]
        if len(candidates) != 1:
            raise ValueError(f"Unknown or ambiguous image_id {image_id!r} in {path}")
        score = float(det["score"])
        if not 0 <= score <= 1:
            raise ValueError(f"Invalid detection score in {path}")
        if score >= conf_thr:
            x, y, w, h = map(float, det["bbox"])
            preds[candidates[0]].append([x, y, x + w, y + h, score])
    return preds


def _target(args, direction):
    if direction == "B2F":
        folder, split = args.figshare_dir or Path("BrainTumor_detection"), "test"
    elif direction == "F2B":
        folder, split = args.br35h_dir or Path("br35h-simple"), "val"
    else:
        raise ValueError(f"Unknown transfer direction: {direction}")
    return (args.data_root.expanduser() / folder.expanduser()).resolve(), split


def _artifact(run, declared, default):
    if not declared:
        return run / default
    path = Path(declared).expanduser()
    if not path.is_absolute() and (run / path).is_file():
        return run / path
    for i in range(2, len(path.parts)):
        if path.parts[i - 2:i + 1] == run.parts[-3:]:
            local = run.joinpath(*path.parts[i + 1:])
            if local.is_file():
                return local
    return path.resolve()


def _infer(args, run, summary, root, split):
    weight_key = "swa_weights" if getattr(args, "swa", False) else "best_weights"
    weight_default = "weights/swa.pt" if getattr(args, "swa", False) else "weights/best.pt"
    weights = _artifact(run, summary.get(weight_key), weight_default)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    from ultralytics import YOLO

    manifest = run / "manifest.json"
    protocol = json.loads(manifest.read_text(encoding="utf-8")).get("resolved_args", {}) if manifest.exists() else {}
    dest = args.out_dir.resolve() / "inference" / run.relative_to(args.runs_root)
    dest.mkdir(parents=True, exist_ok=True)
    data = dest / "dataset.yaml"
    data.write_text(json.dumps({
        "path": str(root), "train": "images/train", "val": f"images/{split}",
        "test": f"images/{split}", "names": ["tumor"],
    }), encoding="utf-8")
    model = YOLO(str(weights))
    counts = []
    model.add_callback("on_val_end", lambda validator: counts.append(len(validator.jdict)))
    result = model.val(
        data=str(data), split=split, device=args.device, imgsz=args.imgsz, conf=args.conf_thr,
        batch=protocol.get("eval_batch", protocol.get("batch", 16)), iou=protocol.get("eval_iou", 0.7),
        rect=False, project=str(dest.parent), name=dest.name, exist_ok=True, plots=False, save_json=True, workers=0,
    )
    pred_path = Path(result.save_dir) / "predictions.json"
    if counts == [0]:
        pred_path.write_text("[]", encoding="utf-8")
    return pred_path, dict(zip(METRICS.values(), [result.box.map, result.box.map50, result.box.mp, result.box.mr]))


def _metrics(data):
    values = {key: float(data[key]) for key in METRICS.values()}
    if not all(0 <= v <= 1 for v in values.values()):
        raise ValueError(f"Invalid detection metrics: {values}")
    return values


def evaluate_runs(args):
    if args.run_inference:
        sys.path[:0] = [str(CODE), str(CODE / "ultralytics")]
    use_swa = bool(getattr(args, "swa", False))
    allowed_configs = set(args.configs) if getattr(args, "configs", None) else None
    allowed_dirs = set(args.directions) if getattr(args, "directions", None) else None
    summary_name = "swa_summary.json" if use_swa else "summary.json"
    default_pred = "swa_target_eval/predictions.json" if use_swa else "target_eval/predictions.json"
    targets = {}
    results, excluded = [], []
    for path in sorted(args.runs_root.glob(f"*/*/seed_*/{summary_name}")):
        run = path.parent
        config, direction, seed_dir = run.parts[-3:]
        if allowed_configs is not None and config not in allowed_configs:
            continue
        if allowed_dirs is not None and direction not in allowed_dirs:
            continue
        info = json.loads(path.read_text(encoding="utf-8"))
        if info["status"] not in {"completed", "success", "succeeded"}:
            excluded.append({"summary": str(path), "status": info["status"]})
            continue
        seed = int(info["seed"])
        if (config, direction, seed_dir) != (info["config_name"], info["direction"], f"seed_{seed}"):
            raise ValueError(f"Summary identity disagrees with directory: {path}")
        root, split = _target(args, direction)
        if direction not in targets:
            targets[direction] = load_targets(root, split)
        gts, sizes = targets[direction]
        target = info.get("target_test") or {}
        declared = target.get("predictions_json")
        predictions = _artifact(run, declared, default_pred)
        if not declared and not predictions.exists():
            predictions = run / "predictions.json"
        if not predictions.is_file() or not target:
            if not args.run_inference:
                raise FileNotFoundError(f"Missing target metrics or predictions for {run}. Use --run-inference.")
            predictions, target = _infer(args, run, info, root, split)
        preds = load_predictions(predictions, sizes, args.conf_thr)
        matches = match_detections_greedy(preds, gts, args.iou_thr)
        results.append({
            "config": config, "direction": direction, "seed": seed,
            "source_val": _metrics(info["source_val"]), "target_test": _metrics(target),
            "predictions_json": str(predictions), "n_images": matches.n_images, "n_gt": matches.n_gt,
            "n_detections": len(matches.scores), "ap_all_point": compute_ap_all_point(*matches[:3]),
            "froc": compute_froc(*matches, budgets=args.fp_budgets),
            "ece": compute_ece(matches.scores, matches.tp_flags, args.ece_bins, args.conf_thr),
            "sizes": compute_size_stratified_ap50(preds, gts, sizes, args.imgsz, args.iou_thr),
        })
    if not results:
        raise ValueError(f"No completed run summaries in {args.runs_root}")
    return results, excluded


def _metric_row(ident, runs, split):
    row = ident.copy()
    for label, key in METRICS.items():
        row[label + "_mean"], row[label + "_std"] = _mean_std([run[split][key] for run in runs])
    return row


def _map_values(runs):
    return [run["target_test"]["map50_95"] for run in runs]


def _curve_rows(config, direction, runs, budgets):
    curves = [np.asarray(run["froc"]["curve"]).reshape(-1, 3) for run in runs]
    grid = np.unique(np.concatenate([[0, *budgets]] + [curve[:, 0] for curve in curves]))
    matrix = np.stack([_at_budget(curve[:, 0], curve[:, 1], grid) for curve in curves])
    means = matrix.mean(axis=0)
    stds = matrix.std(axis=0, ddof=1) if len(matrix) > 1 else [None] * len(grid)
    for x, mean, std in zip(grid, means, stds):
        yield {"config": config, "direction": direction, "fp_per_slice": float(x),
               "sens_mean": float(mean), "sens_std": None if std is None else float(std)}


def _clinical_row(ident, runs, budgets):
    row = ident.copy()
    metrics = {f"sens_at_{b}": [run["froc"]["at_budget"][b] for run in runs] for b in budgets}
    metrics["peak_sensitivity"] = [run["froc"]["peak"]["sensitivity"] for run in runs]
    metrics["peak_fp_per_slice"] = [run["froc"]["peak"]["fp_per_slice"] for run in runs]
    metrics["ece"] = [run["ece"] for run in runs]
    metrics["map50_95"] = _map_values(runs)
    for label, values in metrics.items():
        row[label + "_mean"], row[label + "_std"] = _mean_std(values)
    row["ci95_lo"], row["ci95_hi"] = _ci95(row["map50_95_mean"], row["map50_95_std"], len(runs))
    return row


def _size_row(ident, runs):
    row = ident.copy()
    for tier in TIERS:
        count = runs[0]["sizes"][tier]["n_gt"]
        row[tier + "_n_gt"] = count
        values = [r["sizes"][tier]["ap50"] for r in runs] if count else []
        row[tier + "_ap50_mean"], row[tier + "_ap50_std"] = _mean_std(values)
    return row


def _comparisons(groups, pairs):
    tests = []
    for pair in pairs:
        a, b = pair.split(":")
        for direction in ("B2F", "F2B"):
            if (a, direction) not in groups or (b, direction) not in groups:
                continue
            stats = welch_ttest_summary(_map_values(groups[a, direction]), _map_values(groups[b, direction]))
            row = {"pair": pair, "direction": direction, "p_raw": stats.pop("p_value"), "p_holm": None}
            for key in ("ci95_a", "ci95_b"):
                row[key + "_lo"], row[key + "_hi"] = stats.pop(key)
            tests.append({**row, **stats})
    valid = [test for test in tests if test["p_raw"] is not None]
    for test, adjusted in zip(valid, holm_bonferroni([r["p_raw"] for r in valid])):
        test["p_holm"] = adjusted
    return tests


def aggregate(results, args):
    groups = defaultdict(list)
    for result in results:
        groups[result["config"], result["direction"]].append(result)
    tables = {key: [] for key in ("main_core", "samedomain", "ablation", "clinical", "sizestrat")}
    curves = []
    core = set(CORE) | {args.baseline, args.ours} | set(getattr(args, "core", None) or ())
    for (config, direction), runs in groups.items():
        ident = {"config": config, "direction": direction, "n_seeds": len(runs)}
        target = _metric_row(ident, runs, "target_test")
        baseline = groups.get((args.baseline, direction))
        base_mean = np.mean(_map_values(baseline)) if baseline else None
        target["delta_pct"] = float(100 * (target["map50_95_mean"] / base_mean - 1)) if base_mean else None
        if config in core:
            tables["main_core"].append(target)
        if config not in core or config in {args.baseline, args.ours, "yolo11n_sdff", "yolo11n_dr_fgc"}:
            tables["ablation"].append(target)
        tables["samedomain"].append(_metric_row(ident, runs, "source_val"))
        tables["clinical"].append(_clinical_row(ident, runs, args.fp_budgets))
        tables["sizestrat"].append(_size_row(ident, runs))
        curves.extend(_curve_rows(config, direction, runs, args.fp_budgets))
    return tables, curves, _comparisons(groups, args.comparisons)


def _write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "n/a" if value is None else value for key, value in row.items()})


def _escape(text):
    special = {"\\": r"\textbackslash{}", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}
    return "".join(special.get(c, "\\" + c if c in "&%$#_{}" else c) for c in text)


def _tex_number(value):
    if value is None:
        return "n/a"
    return str(value) if isinstance(value, int) else f"{value:.4f}"


def _tex_cell(row, key):
    if key in ("config", "direction", "pair"):
        return _escape(row[key])
    if key in row:
        return _tex_number(row[key])
    if key.startswith("ci95"):
        lo, hi = row[key + "_lo"], row[key + "_hi"]
        return f"[{lo:.4f}, {hi:.4f}]" if lo is not None else "n/a"
    mean, std = row[key + "_mean"], row[key + "_std"]
    if std is None:
        return _tex_number(mean)
    return "$" + _tex_number(mean) + r" \pm " + _tex_number(std) + "$"


def _latex(tables, tests, budgets, iou_thr=0.5):
    header = {"config": "Model", "direction": "Transfer", "n_seeds": "Seeds"}
    main = {"map50_95": "mAP", "map50": "AP50", "p": "Precision", "r": "Recall"}
    delta = {"delta_pct": r"$\Delta$ (\%)"}
    clinical = {f"sens_at_{b}": f"S@{b:g}" for b in budgets}
    clinical.update({"peak_sensitivity": "Peak S", "peak_fp_per_slice": "FP/slice", "ece": "ECE",
                     "map50_95": "mAP", "ci95": r"95\% CI"})
    ap_label = f"AP{int(round(iou_thr * 100))}"
    size = {}
    for tier in TIERS:
        size[tier + "_n_gt"] = tier.title() + " GT"
        size[tier + "_ap50"] = f"{tier.title()} {ap_label}"
    comparisons = {"pair": "Pair", "direction": "Transfer", "t_stat": "$t$", "df": "df", "p_raw": "$p$",
                   "p_holm": "$p_{\\mathrm{Holm}}$", "cohens_d": "$d$", "ci95_a": "CI A", "ci95_b": "CI B"}
    layouts = [
        ("Target test performance", tables["main_core"], {**header, **main, **delta}),
        ("Source validation performance", tables["samedomain"], {**header, **main}),
        ("Target test ablations", tables["ablation"], {**header, **main, **delta}),
        ("Sensitivity at FP budgets per slice and calibration", tables["clinical"], {**header, **clinical}),
        (f"Size-stratified target {ap_label}", tables["sizestrat"], {**header, **size}),
        ("Welch tests of target mAP", tests, comparisons),
    ]
    lines = []
    for title, rows, columns in layouts:
        if not rows:
            continue
        lines.extend([r"\begin{table*}[t]", r"\centering", r"\caption{" + title + "}",
                      r"\resizebox{\linewidth}{!}{", r"\begin{tabular}{ll" + "r" * (len(columns) - 2) + "}",
                      r"\hline", " & ".join(columns.values()) + r" \\", r"\hline"])
        for row in rows:
            lines.append(" & ".join(_tex_cell(row, key) for key in columns) + r" \\")
        lines.extend([r"\hline", r"\end{tabular}}", r"\end{table*}", ""])
    return "\n".join(lines)


def write_results(args, results, excluded):
    tables, curves, tests = aggregate(results, args)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    main_fields = ["config", "direction", "n_seeds", "map50_95_mean", "map50_95_std", "delta_pct",
                   "map50_mean", "map50_std", "p_mean", "p_std", "r_mean", "r_std"]
    for name, rows in tables.items():
        fields = main_fields if name in {"main_core", "ablation"} else list(rows[0])
        _write_csv(out / f"table_{name}.csv", rows, fields)
    _write_csv(out / "froc_curves.csv", curves, ["config", "direction", "fp_per_slice", "sens_mean", "sens_std"])
    _write_csv(out / "stats_tests.csv", tests, [
        "pair", "direction", "t_stat", "df", "p_raw", "p_holm", "cohens_d",
        "ci95_a_lo", "ci95_a_hi", "ci95_b_lo", "ci95_b_hi", "n_a", "n_b", "mean_a", "mean_b", "std_a", "std_b", "diff",
    ])
    payload = {
        "settings": vars(args),
        "protocol": {
            "main_metrics": "Ultralytics validation results (101-point interpolated AP)",
            "ap_all_point": "Continuous precision envelope with descending confidence matching",
            "froc": "Last operating point within budget. Equal scores enter together. Peak uses minimum FP/slice.",
            "curve_columns": ["fp_per_slice", "sensitivity", "score"],
            "statistics": "Sample SD and two-sided Student t CI across seeds. Holm across all estimable pair/direction tests.",
            "delta_pct": "Relative target mAP change from the directional baseline, in percent",
        },
        "runs": results, "excluded": excluded, "tables": tables, "stats_tests": tests,
    }
    (out / "eval_results.json").write_text(json.dumps(payload, default=str, allow_nan=False, indent=2), encoding="utf-8")
    (out / "tables_generated.tex").write_text(_latex(tables, tests, args.fp_budgets, args.iou_thr), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Aggregate single-class target detection runs and source validation.")
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--baseline", default="yolo11n")
    parser.add_argument("--ours", default="crosstumor_det")
    parser.add_argument("--run-inference", action="store_true", help="Generate missing target predictions from best.pt.")
    parser.add_argument("--device", default="0")
    parser.add_argument("--fp-budgets", type=float, nargs="+", default=list(BUDGETS))
    parser.add_argument("--ece-bins", type=int, default=10)
    parser.add_argument("--conf-thr", type=float, default=0.001)
    parser.add_argument("--iou-thr", type=float, default=0.5, help="Matching IoU, independent of validation NMS.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--br35h-dir", type=Path, help="Absolute directory or child of --data-root.")
    parser.add_argument("--figshare-dir", type=Path, help="Absolute directory or child of --data-root.")
    parser.add_argument("--comparisons", nargs="+", default=[], metavar="A:B",
                        help="Additional target mAP comparisons alongside --ours:--baseline.")
    parser.add_argument("--swa", action="store_true", help="Read swa_summary.json and swa_target_eval predictions.")
    parser.add_argument("--configs", nargs="+", help="Restrict evaluation to the named config directories.")
    parser.add_argument("--directions", nargs="+", choices=("B2F", "F2B"), help="Restrict to selected directions.")
    parser.add_argument("--core", nargs="+", help="Additional config names to include in table_main_core.csv.")
    args = parser.parse_args(argv)
    if any(b < 0 or not math.isfinite(b) for b in args.fp_budgets) or len(set(args.fp_budgets)) != len(args.fp_budgets):
        parser.error("FP budgets must be finite, nonnegative and distinct")
    if not (0 < args.iou_thr <= 1 and 0 <= args.conf_thr <= 1 and args.imgsz > 0 and args.ece_bins > 0):
        parser.error("Invalid confidence, IoU, image size or bin count")
    args.comparisons = list(dict.fromkeys([f"{args.ours}:{args.baseline}", *args.comparisons]))
    for pair in args.comparisons:
        names = pair.split(":")
        if len(names) != 2 or not all(names) or names[0] == names[1]:
            parser.error(f"Invalid comparison: {pair}")
    results, excluded = evaluate_runs(args)
    write_results(args, results, excluded)
    print(f"Evaluated {len(results)} runs, excluded {len(excluded)} unfinished runs. Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
