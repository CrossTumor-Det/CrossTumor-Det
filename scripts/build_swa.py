#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import sys
import tempfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import torch

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE_DIR), str(CODE_DIR / "ultralytics")]


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    try:
        with tmp:
            tmp.write(text)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _select_checkpoints(wdir: Path, epochs: int, start_frac: float) -> tuple[int, list[Path]]:
    start_epoch = int(math.ceil(epochs * start_frac - 1e-9))
    eps = sorted(
        (int(p.stem[5:]), p) for p in wdir.glob("epoch*.pt") if p.stem.startswith("epoch") and p.stem[5:].isdigit()
    )
    pts = [p for ep, p in eps if ep >= start_epoch]
    last = wdir / "last.pt"
    if last.is_file() and last.name not in {p.name for p in pts}:
        pts.append(last)
    return start_epoch, pts


def _average_checkpoints(paths: list[Path], out_path: Path) -> None:
    if len(paths) < 2:
        raise ValueError(f"Expected at least 2 checkpoints for SWA, got {len(paths)}")
    ckpts = [torch.load(str(p), map_location="cpu", weights_only=False) for p in paths]
    base = deepcopy(ckpts[-1])
    models = [(c.get("ema") or c["model"]) for c in ckpts]
    ref_sd = models[0].state_dict()
    avg_sd = {k: v.float().clone() for k, v in ref_sd.items()}
    for mod in models[1:]:
        msd = mod.state_dict()
        for k, v in msd.items():
            if v.is_floating_point():
                avg_sd[k] += v.float()
    last_sd = models[-1].state_dict()
    for k in avg_sd:
        if ref_sd[k].is_floating_point():
            avg_sd[k] /= float(len(models))
        else:
            avg_sd[k] = last_sd[k]
    target_mod = base.get("ema") or base["model"]
    target_sd = target_mod.state_dict()
    target_mod.load_state_dict({k: v.to(target_sd[k].dtype) for k, v in avg_sd.items()})
    base["model"] = deepcopy(target_mod).half()
    base["ema"] = None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".pt.tmp")
    try:
        torch.save(base, str(tmp_path))
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _record_empty(validator) -> None:
    if validator.jdict == []:
        _atomic_write(Path(validator.save_dir) / "predictions.json", "[]\n")


def _write_data_yaml(path: Path, root: Path, val_split: str, test_split: str) -> str:
    payload = (
        f"path: {root}\n"
        "train: images/train\n"
        f"val: images/{val_split}\n"
        f"test: images/{test_split}\n"
        "names:\n"
        "  0: tumor\n"
    )
    _atomic_write(path, payload)
    return str(path)


def _eval_split(
    yolo_cls,
    weights: Path,
    data_yaml: str,
    split: str,
    project: Path,
    name: str,
    args: argparse.Namespace,
    save_json: bool,
) -> tuple[dict[str, float], list[str], Path]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        detector = yolo_cls(str(weights))
        if save_json:
            detector.add_callback("on_val_end", _record_empty)
        res = detector.val(
            data=data_yaml,
            split=split,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            conf=args.conf,
            iou=args.iou,
            rect=False,
            plots=False,
            save_json=save_json,
            exist_ok=True,
            verbose=False,
            workers=0,
            project=str(project),
            name=name,
        )
    warnings = [
        line.strip()
        for line in buf.getvalue().splitlines()
        if "NMS" in line or "time limit" in line.lower()
    ]
    metrics = {
        "map50_95": float(res.box.map),
        "map50": float(res.box.map50),
        "precision": float(res.box.mp),
        "recall": float(res.box.mr),
    }
    if not all(math.isfinite(v) for v in metrics.values()):
        raise ValueError(f"Non-finite metrics for {project / name}: {metrics}")
    return metrics, warnings, Path(res.save_dir) / "predictions.json"


def _resolve_dir(base: Path, child: Path) -> Path:
    return child.expanduser().resolve() if child.is_absolute() else (base.expanduser() / child).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build SWA(start_frac*E..E) weights and evaluate on source and target.")
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--br35h-dir", type=Path, default=Path("br35h-simple"))
    parser.add_argument("--figshare-dir", type=Path, default=Path("BrainTumor_detection"))
    parser.add_argument("--configs", nargs="+")
    parser.add_argument("--directions", nargs="+", choices=("B2F", "F2B"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--start-frac", type=float, default=0.5)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--eval-source-test", action="store_true")
    args = parser.parse_args(argv)

    if not 0.0 <= args.start_frac < 1.0:
        parser.error("--start-frac must lie in [0, 1)")

    br35h = _resolve_dir(args.data_root, args.br35h_dir)
    figshare = _resolve_dir(args.data_root, args.figshare_dir)
    allowed_configs = set(args.configs) if args.configs else None
    allowed_dirs = set(args.directions) if args.directions else None

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from ultralytics import YOLO

    built = 0
    skipped = 0
    total_warns = 0
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        br_yaml = _write_data_yaml(tmp_dir / "br35h.yaml", br35h, "val", "val")
        fg_yaml = _write_data_yaml(tmp_dir / "figshare.yaml", figshare, "val", "test")

        for summary_path in sorted(args.runs_root.expanduser().glob("*/*/seed_*/summary.json")):
            run = summary_path.parent
            config, direction, seed_dir = run.parts[-3:]
            if allowed_configs is not None and config not in allowed_configs:
                continue
            if allowed_dirs is not None and direction not in allowed_dirs:
                continue
            info = json.loads(summary_path.read_text(encoding="utf-8"))
            if info.get("status") not in {"completed", "success", "succeeded"}:
                continue
            seed = int(info["seed"])
            if (config, direction, seed_dir) != (info["config_name"], info["direction"], f"seed_{seed}"):
                raise ValueError(f"Summary identity mismatch in {summary_path}")

            swa_summary_path = run / "swa_summary.json"
            swa_weights = run / "weights" / "swa.pt"
            swa_preds = run / "swa_target_eval" / "predictions.json"
            if args.skip_existing and swa_summary_path.is_file() and swa_weights.is_file() and swa_preds.is_file():
                prev = json.loads(swa_summary_path.read_text(encoding="utf-8"))
                if prev.get("status") == "completed" and (not args.eval_source_test or direction != "F2B" or prev.get("source_test")):
                    skipped += 1
                    continue

            manifest_path = run / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
            resolved = manifest.get("resolved_args") or {}
            epochs = int(resolved.get("epochs", 150 if direction == "B2F" else 100))
            start_epoch, ckpts = _select_checkpoints(run / "weights", epochs, args.start_frac)
            _average_checkpoints(ckpts, swa_weights)

            src_yaml, tgt_yaml = (br_yaml, fg_yaml) if direction == "B2F" else (fg_yaml, br_yaml)
            tgt_split = "test" if direction == "B2F" else "val"

            all_warnings: list[str] = []
            src_val, w_sv, _ = _eval_split(YOLO, swa_weights, src_yaml, "val", run, "swa_source_val", args, False)
            all_warnings.extend(f"source_val: {w}" for w in w_sv)

            src_test = None
            if args.eval_source_test and direction == "F2B" and (figshare / "images" / "test").is_dir():
                src_test, w_st, _ = _eval_split(YOLO, swa_weights, src_yaml, "test", run, "swa_source_test", args, False)
                all_warnings.extend(f"source_test: {w}" for w in w_st)

            tgt_metrics, w_t, pred_path = _eval_split(
                YOLO, swa_weights, tgt_yaml, tgt_split, run, "swa_target_eval", args, True
            )
            all_warnings.extend(f"target_eval: {w}" for w in w_t)
            if not pred_path.is_file():
                raise FileNotFoundError(pred_path)

            payload = {
                "config_name": config,
                "direction": direction,
                "seed": seed,
                "status": "completed",
                "swa_weights": str(swa_weights),
                "start_frac": args.start_frac,
                "start_epoch": start_epoch,
                "epochs": epochs,
                "checkpoints": [p.name for p in ckpts],
                "eval_args": {"imgsz": args.imgsz, "batch": args.batch, "conf": args.conf, "iou": args.iou, "rect": False},
                "source_val": src_val,
                "source_test": src_test,
                "target_test": {**tgt_metrics, "predictions_json": str(pred_path)},
                "warnings": all_warnings,
                "built_at": datetime.now(timezone.utc).isoformat(),
            }
            _atomic_write(swa_summary_path, json.dumps(payload, indent=2, allow_nan=False) + "\n")
            built += 1
            total_warns += len(all_warnings)
            tag = f"{config}/{direction}/seed_{seed}"
            print(
                f"SWA {tag:42s} k={len(ckpts)} src={src_val['map50_95']:.4f} "
                f"tgt={tgt_metrics['map50_95']:.4f}/{tgt_metrics['map50']:.4f} warn={len(all_warnings)}",
                flush=True,
            )
            for w in all_warnings:
                print(f"WARN {tag}: {w}", flush=True)

    print(f"DONE built={built} skipped={skipped} warns={total_warns}", flush=True)


if __name__ == "__main__":
    main()
