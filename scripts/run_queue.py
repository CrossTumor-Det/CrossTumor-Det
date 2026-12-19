#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

if "--dry-run" in sys.argv:
    sys.dont_write_bytecode = True

import yaml

if __package__:
    from . import train
else:
    import train

TRAIN_PY = Path(__file__).resolve().with_name("train.py")
DATASETS = {"br35h": "br35h-simple", "figshare": "BrainTumor_detection"}


def shard(value: str) -> tuple[int, int]:
    try:
        index, count = map(int, value.split("/"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a zero-based shard k/n") from error
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError("expected 0 <= k < n")
    return index, count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a CrossTumor-Det experiment suite.", allow_abbrev=False)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    for dataset in DATASETS:
        parser.add_argument(f"--{dataset}-dir", type=Path, help="Absolute directory or child of --data-root.")
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--device", default="0")
    for kind in ("configs", "dirs", "seeds", "group"):
        parser.add_argument(f"--filter-{kind}", nargs="+", action="extend", help="Space- or comma-separated values.")
    parser.add_argument("--shard", type=shard, default=(0, 1), help="Zero-based k/n after filtering.")
    parser.add_argument("--max-runs", type=int, help="Limit the number of processes started, excluding skips.")
    parser.add_argument("--eval-target", action="store_true", help="Enable target test evaluation explicitly.")
    parser.add_argument("--force", action="store_true", help="Run completed jobs again.")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--extra-arg", action="append", default=[], help="Repeatable, e.g. --extra-arg=--lr0=0.01.")
    return parser


def dataset_configs(args: argparse.Namespace) -> dict:
    configs = {}
    for dataset, default in DATASETS.items():
        root = getattr(args, f"{dataset}_dir") or Path(default)
        path = os.path.abspath(args.data_root.expanduser() / root.expanduser())
        template = train.read_yaml(train.CODE_DIR / "configs" / f"{dataset}.yaml")
        configs[dataset] = {**template, "path": path}
    return configs


def select(values, filters, label: str) -> list:
    values = list(values)
    if not filters:
        return values
    requested = {item.strip() for group in filters for item in group.split(",")}
    unknown = requested.difference(map(str, values))
    if unknown:
        raise ValueError(f"unknown {label}: {sorted(unknown)}")
    return [value for value in values if str(value) in requested]


def extra_options(args: argparse.Namespace) -> list[str]:
    extra = [token for arg in args.extra_arg for token in shlex.split(arg)]
    protected = {
        "--protocol", "--model", "--data", "--target-data", "--eval-target", "--config-name",
        "--direction", "--source-dataset", "--target-dataset", "--project", "--name", "--seed",
        "--device", "--dry-run", "--help", "-h",
    }
    for token in extra:
        if token.partition("=")[0] in protected:
            raise ValueError(f"{token} is managed by the queue and cannot be an --extra-arg")
    return extra


def override_options(overrides: dict) -> list[str]:
    options = []
    for key, value in overrides.items():
        flag = key.replace("_", "-")
        if isinstance(value, bool) and key != "cache":
            if key == "dr_enabled" and not value:
                options.append("--no-dr")
            else:
                options.append(f"--{flag}" if value else f"--no-{flag}")
        else:
            options.extend([f"--{flag}", str(value)])
    return options


def is_completed(path: Path) -> bool:
    summary = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or "status" not in summary:
        raise ValueError(f"invalid run summary: {path}")
    return summary["status"] == "completed"


def build_tasks(args: argparse.Namespace) -> list[dict]:
    suite_path = args.suite.expanduser().resolve()
    suite = train.read_yaml(suite_path)
    protocol = (suite_path.parent / suite["base_protocol"]).resolve()
    experiments = suite["experiments"]
    if not isinstance(experiments, dict) or not experiments:
        raise ValueError("experiments must be a nonempty mapping keyed by config name")
    defaults = train.read_yaml(train.DEFAULT_PROTOCOL)
    train.validate_protocol({**defaults, **train.read_yaml(protocol)})
    configs = select(experiments, args.filter_configs, "config")
    groups = select({str(item["gpu_group"]) for item in experiments.values()}, args.filter_group, "group")
    configs = [name for name in configs if str(experiments[name]["gpu_group"]) in groups]
    directions = select(suite["directions"], args.filter_dirs, "direction")
    seeds = select(suite["seeds"], args.filter_seeds, "seed")
    if any(direction not in train.DOMAINS for direction in directions) or any(type(k) is not int or k < 0 for k in seeds):
        raise ValueError("expected B2F/F2B directions and nonnegative integer seeds")
    if len(set(directions)) != len(directions) or len(set(seeds)) != len(seeds):
        raise ValueError("duplicate direction or seed in suite")
    if args.max_runs is not None and args.max_runs < 1:
        raise ValueError("--max-runs must be positive")
    index, count = args.shard
    extra = extra_options(args)
    data_dir = args.runs_root / "_data_configs"
    tasks = []
    pending = 0
    for i, (config, direction, seed) in enumerate(itertools.product(configs, directions, seeds)):
        if i % count != index:
            continue
        experiment = experiments[config]
        overrides = experiment["overrides"]
        if not isinstance(overrides, dict) or not set(overrides) <= set(defaults) - {"seeds", "deterministic", "pretrained"}:
            raise ValueError(f"invalid protocol overrides in {config}: {overrides}")
        train.validate_protocol({**defaults, **overrides})
        source, target = train.DOMAINS[direction]
        project = args.runs_root / config / direction
        name = f"seed_{seed}"
        options = [
            "--protocol", str(protocol), "--model", experiment["model"],
            "--config-name", config, "--direction", direction, "--seed", str(seed),
            "--source-dataset", source, "--target-dataset", target,
            "--data", str(data_dir / f"{source}.yaml"), "--target-data", str(data_dir / f"{target}.yaml"),
            "--project", str(project), "--name", name, "--device", args.device,
        ]
        options.extend(override_options(overrides))
        if args.eval_target:
            options.append("--eval-target")
        options.extend(extra)
        resolved = train.resolve_args(options)
        summary = project / name / "summary.json"
        skip = not args.force and summary.is_file() and is_completed(summary)
        tasks.append({
            "config_name": config, "direction": direction, "seed": seed, "gpu_group": str(experiment["gpu_group"]),
            "save_dir": str(project / name), "skipped": skip, "command": [sys.executable, str(TRAIN_PY), *options],
            "resolved_args": resolved,
        })
        pending += int(not skip)
        if pending == args.max_runs:
            break
    return tasks


def counts(tasks: list[dict]) -> dict:
    skipped = sum(job["skipped"] for job in tasks)
    return {"total": len(tasks), "completed": 0, "failed": 0, "skipped": skipped, "pending": len(tasks) - skipped}


def run_queue(args: argparse.Namespace, tasks: list[dict], datasets: dict) -> int:
    for dataset, values in datasets.items():
        path = args.runs_root / "_data_configs" / f"{dataset}.yaml"
        train.atomic_write(path, yaml.safe_dump(values, sort_keys=False))
    status = counts(tasks)
    started = time.monotonic()

    def update(current=None) -> None:
        elapsed = time.monotonic() - started
        finished = status["completed"] + status["failed"]
        remaining = status["pending"] + int(current is not None)
        eta = elapsed / finished * remaining if finished else (None if remaining else 0.0)
        status.update(current=current, elapsed_sec=elapsed, eta_sec=eta, updated_at=train.timestamp())
        train.write_json(args.runs_root / "queue_status.json", status)

    update()
    for job in tasks:
        if job["skipped"]:
            continue
        status["pending"] -= 1
        update({key: job[key] for key in ("config_name", "direction", "seed", "save_dir")})
        print(shlex.join(job["command"]), flush=True)
        success = False
        try:
            result = subprocess.run(job["command"], env={**os.environ, "PYTHONUNBUFFERED": "1"})
            if result.returncode == 0:
                summary = Path(job["save_dir"]) / "summary.json"
                success = is_completed(summary)
                if not success:
                    print(f"Run did not complete: {summary}", file=sys.stderr)
            else:
                print(f"Training process exited with {result.returncode}: {job['save_dir']}", file=sys.stderr)
        except (OSError, ValueError) as exc:
            print(f"{job['save_dir']}: {exc}", file=sys.stderr)
        finally:
            status["completed" if success else "failed"] += 1
            update()
        if not success and not args.continue_on_error:
            break
    print(json.dumps(status, indent=2))
    return int(status["failed"] > 0)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.runs_root = args.runs_root.expanduser().resolve()
    try:
        datasets = dataset_configs(args)
        tasks = build_tasks(args)
    except (KeyError, OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps({**counts(tasks), "datasets": datasets, "tasks": tasks}, indent=2))
        return 0
    return run_queue(args, tasks, datasets)


if __name__ == "__main__":
    sys.exit(main())
