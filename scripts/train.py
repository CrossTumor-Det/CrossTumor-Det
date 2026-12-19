#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

if "--dry-run" in sys.argv:
    sys.dont_write_bytecode = True

import yaml

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE_DIR), str(CODE_DIR / "ultralytics")]
DEFAULT_PROTOCOL = CODE_DIR / "configs/protocol_default.yaml"
DOMAINS = {"B2F": ("br35h", "figshare"), "F2B": ("figshare", "br35h")}
CHOICES = {
    "fgc_mode": ("cls_box", "cls_only", "box_only", "none"),
    "fgc_scope": ("fg", "all"),
    "fgc_reduction": ("mean", "sum"),
    "fgc_variant": ("v1", "v2"),
    "dr_mode": ("v1", "v2"),
    "dr_single_view": ("weak", "strong", "mixed"),
    "wo_dr_mode": ("hsv_jitter", "brightness_jitter", "identical"),
}


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    try:
        with tmp:
            tmp.write(content)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    atomic_write(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


@lru_cache(maxsize=None)
def read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        values = yaml.safe_load(file)
    if not isinstance(values, dict):
        raise ValueError(f"{path} must contain a mapping")
    return values


def cache_mode(value: str):
    modes = {"ram": "ram", "disk": "disk", "true": True, "false": False}
    if value.lower() not in modes:
        raise argparse.ArgumentTypeError("cache must be ram, disk, true or false")
    return modes[value.lower()]


@lru_cache(maxsize=1)
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a source-domain detector and validate best.pt.", allow_abbrev=False)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--model", default="configs/crosstumor_det_sdff.yaml")
    parser.add_argument("--data", required=True)
    parser.add_argument("--target-data")
    parser.add_argument("--eval-target", action="store_true", help="Evaluate the target test split after source validation.")
    parser.add_argument("--config-name")
    parser.add_argument("--direction", choices=DOMAINS)
    parser.add_argument("--source-dataset")
    parser.add_argument("--target-dataset")
    parser.add_argument("--project", type=Path, help="Parent of the run directory (default runs/CONFIG/DIRECTION).")
    parser.add_argument("--name", help="Run directory name (default seed_K).")
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true", help="Resume from --model CHECKPOINT.pt or this run's weights/last.pt.")
    parser.add_argument("--dry-run", action="store_true")
    for key, default in read_yaml(DEFAULT_PROTOCOL).items():
        if key in {"pretrained", "deterministic", "seeds"}:
            continue
        flag = "--" + key.replace("_", "-")
        if isinstance(default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
        else:
            converter = cache_mode if key == "cache" else type(default)
            parser.add_argument(flag, type=converter, choices=CHOICES.get(key), default=argparse.SUPPRESS)
    parser.add_argument("--no-dr", dest="dr_enabled", action="store_false", default=argparse.SUPPRESS)
    return parser


def validate_protocol(values: dict) -> None:
    defaults = read_yaml(DEFAULT_PROTOCOL)
    for key, value in values.items():
        if key not in defaults:
            raise ValueError(f"unknown protocol field {key!r}")
        if key == "cache":
            if type(value) is not bool and value not in ("ram", "disk"):
                raise ValueError("cache must be ram, disk, true or false")
        elif isinstance(defaults[key], float):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
        elif type(value) is not type(defaults[key]):
            raise ValueError(f"invalid type for {key}")
        if key in CHOICES and value not in CHOICES[key]:
            raise ValueError(f"{key} must be one of {CHOICES[key]}")
    if values["pretrained"] or not values["deterministic"]:
        raise ValueError("the training protocol requires pretrained=false and deterministic=true")
    if not values["seeds"] or any(type(seed) is not int or seed < 0 for seed in values["seeds"]):
        raise ValueError("seeds must be a nonempty list of nonnegative integers")
    for key in ("epochs", "imgsz", "batch", "nbs", "eval_batch", "tal_topk"):
        if values[key] < 1:
            raise ValueError(f"{key} must be positive")
    for key in (
        "workers", "fgc_lambda_box", "fgc_cls_gain", "fgc_box_gain", "fgc_strong_det_weight",
        "fgc_bg_topk", "fgc_bg_weight",
        "warmup_epochs", "close_mosaic", "weight_decay", "scale", "degrees", "translate", "hsv_h", "hsv_s", "hsv_v",
    ):
        if values[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    for key in (
        "mixup", "cutmix", "mosaic", "flipud", "eval_conf", "eval_iou",
        "dr_fov_pad_p", "dr_d4_p", "dr_gin_p", "dr_bias_p", "dr_window_p", "dr_bezier_p",
    ):
        if not 0 <= values[key] <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    if not 0.1 <= values["dr_fov_scale_min"] <= values["dr_fov_scale_max"] <= 1.0:
        raise ValueError("dr_fov_scale bounds must satisfy 0.1 <= min <= max <= 1.0")
    if not 0.05 <= values["dr_contrast_min"] <= values["dr_contrast_max"] <= 10.0:
        raise ValueError("dr_contrast bounds must satisfy 0.05 <= min <= max <= 10.0")


def resolve_args(argv=None) -> dict:
    parser = build_parser()
    args = vars(parser.parse_args(argv))
    protocol = args["protocol"].expanduser().resolve()
    try:
        values = {**read_yaml(DEFAULT_PROTOCOL), **read_yaml(protocol)}
        values.update({key: args.pop(key) for key in read_yaml(DEFAULT_PROTOCOL) if key in args})
        validate_protocol(values)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if args["eval_target"] and not args["target_data"]:
        parser.error("--eval-target requires --target-data")
    model = Path(args["model"]).expanduser()
    if model.suffix == ".pt" and not args["resume"]:
        parser.error("--model .pt is only allowed with --resume")
    if model.suffix not in {".yaml", ".yml", ".pt"}:
        parser.error("--model must be a model YAML or a .pt checkpoint for --resume")
    if (CODE_DIR / model).is_file():
        model = (CODE_DIR / model).resolve()
    elif model.suffix == ".pt":
        model = model.resolve()
    if model.suffix == ".pt" and model.parent.name == "weights":
        run = model.parent.parent
        args["project"] = args["project"] or run.parent
        args["name"] = args["name"] or run.name
        if run.parent.name in DOMAINS and run.name.startswith("seed_") and run.name[5:].isdigit():
            args["config_name"] = args["config_name"] or run.parent.parent.name
            args["direction"] = args["direction"] or run.parent.name
            if args["seed"] is None:
                args["seed"] = int(run.name[5:])
    source_name = args["source_dataset"] or Path(args["data"]).stem
    direction = args["direction"] or ("F2B" if source_name.lower() == "figshare" else "B2F")
    source, target = DOMAINS[direction]
    seed = args["seed"] if args["seed"] is not None else values["seeds"][0]
    config = args["config_name"] or model.stem
    project = args["project"] or Path("runs") / config / direction
    name = args["name"] or f"seed_{seed}"
    if seed < 0 or any(Path(part).name != part or part in {"", ".", ".."} for part in (name, config)):
        parser.error("use a nonnegative seed and a single directory component for each name")
    project = project.expanduser().resolve()
    if name == "model":
        parser.error("Ultralytics reserves the run name 'model'")
    if args["resume"] and model.suffix != ".pt":
        model = project / name / "weights/last.pt"
    return {
        **values, **args, "protocol": str(protocol), "model": str(model),
        "seed": seed, "config_name": config, "direction": direction,
        "source_dataset": args["source_dataset"] or source, "target_dataset": args["target_dataset"] or target,
        "project": str(project), "name": name, "save_dir": str(project / name),
        "exist_ok": True, "save": True,
    }


def git_commit() -> str | None:
    if not shutil.which("git"):
        return None
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=CODE_DIR, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def record_empty_predictions(validator) -> None:
    if validator.jdict == []:
        write_json(validator.save_dir / "predictions.json", [])


def check_resume(saved: dict, args: dict, original: dict) -> None:
    for key in ("save_dir", "data"):
        if Path(saved[key]).resolve() != Path(args[key]).resolve():
            raise ValueError(f"resume requires the original {key} ({saved[key]})")
    if saved["seed"] != args["seed"] or saved["pretrained"] is not False:
        raise ValueError("resume requires the original seed and a from-scratch checkpoint")
    fixed = set(read_yaml(DEFAULT_PROTOCOL)) - {
        "imgsz", "batch", "close_mosaic", "seeds", "eval_iou", "eval_conf", "eval_rect", "eval_batch", "save_period"
    }
    fixed.update(("config_name", "direction", "source_dataset"))
    previous = {**saved, **original}
    changed = sorted(key for key in fixed.intersection(previous) if previous[key] != args[key])
    if changed:
        raise ValueError(f"checkpoint settings differ from requested protocol: {changed}")


def validate(args: dict, weights: Path, data: str, split: str, name: str) -> dict:
    from ultralytics import YOLO

    detector = YOLO(str(weights))
    detector.add_callback("on_val_end", record_empty_predictions)
    metrics = detector.val(
        data=data, split=split, imgsz=args["imgsz"], batch=args["eval_batch"], device=args["device"],
        conf=args["eval_conf"], iou=args["eval_iou"], rect=args["eval_rect"], save_json=True, plots=False,
        project=args["save_dir"], name=name, exist_ok=True,
    )
    values = {
        "map50_95": float(metrics.box.map), "map50": float(metrics.box.map50),
        "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
    }
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError(f"non-finite metrics for {name}")
    return values


def train(args: dict) -> None:
    save_dir = Path(args["save_dir"])
    manifest_path = save_dir / "manifest.json"
    summary_path = save_dir / "summary.json"
    best = save_dir / "weights/best.pt"
    last = save_dir / "weights/last.pt"
    started = time.monotonic()
    identity = {key: args[key] for key in ("config_name", "direction", "seed")}
    manifest = {
        **identity, "status": "running", "model": args["model"], "source_dataset": args["source_dataset"],
        "target_dataset": args["target_dataset"], "git_commit": None, "hostname": platform.node(),
        "gpu_name": None, "python_version": platform.python_version(), "torch_version": None,
        "ultralytics_version": None, "resolved_args": args, "started_at": timestamp(),
        "finished_at": None, "duration_sec": None, "error": None,
    }
    summary = {
        **identity, "best_weights": str(best), "last_weights": str(last),
        "source_val": None, "target_test": None,
    }
    try:
        original = {}
        if args["resume"] and manifest_path.is_file():
            original = json.loads(manifest_path.read_text(encoding="utf-8"))["resolved_args"]
            manifest["resolved_args"] = original
        manifest["git_commit"] = git_commit()
        write_json(manifest_path, manifest)
        summary_path.unlink(missing_ok=True)
        if args["resume"] and not Path(args["model"]).is_file():
            raise FileNotFoundError(args["model"])
        import torch

        manifest["torch_version"] = torch.__version__
        import ultralytics

        manifest["ultralytics_version"] = ultralytics.__version__
        from crosstumor import CrosstumorTrainer

        def record_device(trainer):
            if trainer.device.type == "cuda":
                manifest["gpu_name"] = torch.cuda.get_device_name(trainer.device)
            write_json(manifest_path, manifest)

        model = ultralytics.YOLO(args["model"])
        model.add_callback("on_pretrain_routine_start", record_device)
        if args["resume"]:
            check_resume(model.ckpt["train_args"], args, original)
            manifest["resolved_args"] = args
        keys = set(read_yaml(DEFAULT_PROTOCOL)) - {"eval_conf", "eval_iou", "eval_rect", "eval_batch", "seeds"}
        keys.update(("data", "device", "seed", "project", "name", "exist_ok", "save", "resume"))
        model.train(trainer=CrosstumorTrainer, **{key: args[key] for key in keys})
        del model
        for checkpoint in (best, last):
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
        summary["source_val"] = validate(args, best, args["data"], "val", "source_val")
        if args["eval_target"]:
            scores = validate(args, best, args["target_data"], "test", "target_eval")
            predictions = save_dir / "target_eval/predictions.json"
            if not predictions.is_file():
                raise FileNotFoundError(predictions)
            summary["target_test"] = {**scores, "predictions_json": str(predictions)}
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest.update(finished_at=timestamp(), duration_sec=time.monotonic() - started)
        summary.update({key: manifest[key] for key in ("status", "duration_sec", "error")})
        write_json(manifest_path, manifest)
        write_json(summary_path, summary)


def main() -> None:
    args = resolve_args()
    if args["dry_run"]:
        print(json.dumps(args, indent=2, allow_nan=False))
    else:
        train(args)


if __name__ == "__main__":
    main()
