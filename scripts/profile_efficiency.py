from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "ultralytics")]

MODELS = {
    "yolo11n": "yolo11n.yaml",
    "crosstumor_det": str(CODE / "configs" / "crosstumor_det_sdff.yaml"),
    "yolov8n": "yolov8n.yaml",
}


def _flops(model, imgsz):
    if find_spec("thop") is None:
        return None, "GFLOPs unavailable. Install ultralytics-thop for MAC counts."
    import thop
    import torch

    sample = torch.zeros(1, 3, imgsz, imgsz)
    macs, _ = thop.profile(deepcopy(model), inputs=(sample,), verbose=False)
    if macs <= 0:
        raise RuntimeError("THOP returned an invalid MAC count")
    return float(2 * macs / 1e9), "Unfused GFLOPs use twice the THOP MAC count at full input size."


def profile(name, cfg, device, args):
    import torch
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import get_num_params

    cuda = device.type == "cuda"
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    torch.manual_seed(0)
    model = DetectionModel(cfg=cfg, ch=3, nc=1, verbose=False).eval()
    params = get_num_params(model)
    gflops, info = _flops(model, args.imgsz)
    dtype = torch.float16 if args.precision == "fp16" else torch.float32
    model = model.fuse(verbose=False).to(device=device, dtype=dtype)
    params_fused = get_num_params(model)
    sample = torch.rand(1, 3, args.imgsz, args.imgsz, device=device, dtype=dtype)
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(sample)
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(args.iters):
            model(sample)
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    note = [
        info, "SDFFResidual uses standard convolution and depthwise operations with no FFT layers.",
        "Timing measures fused forward passes only, excluding preprocessing and NMS.",
        "CUDA memory is in decimal GB. Process memory is peak PyTorch allocator reservation, excluding driver context."
        if cuda else "CPU run. CUDA memory and GPU name are not applicable.",
    ]
    return {
        "config": name, "nc": 1, "imgsz": args.imgsz, "batch": 1, "params": params,
        "params_fused": params_fused, "gflops": gflops,
        "peak_tensor_mem_gb": torch.cuda.max_memory_allocated(device) / 1e9 if cuda else None,
        "total_process_mem_gb": torch.cuda.max_memory_reserved(device) / 1e9 if cuda else None,
        "fps": args.iters / elapsed, "latency_ms": elapsed * 1000 / args.iters,
        "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if cuda else None,
        "torch_version": str(torch.__version__), "precision": args.precision,
        "warmup": args.warmup, "iters": args.iters, "note": " ".join(note),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure single-image inference for one-class YOLO detectors.")
    parser.add_argument("--device", default="0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS))
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.iters <= 0 or args.imgsz < 32 or args.imgsz % 32:
        parser.error("Expected nonnegative warmup, positive iters and an image size divisible by 32")
    if not (args.device.isdigit() or args.device == "cpu"):
        parser.error("Specify a single GPU index or cpu")
    if args.device == "cpu" and args.precision == "fp16":
        parser.error("FP16 profiling requires CUDA")
    from ultralytics.utils.torch_utils import select_device

    device = select_device(args.device)
    selected = args.models or list(MODELS)
    rows = [profile(name, MODELS[name], device, args) for name in selected]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "table_efficiency.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = json.dumps(rows, indent=2, allow_nan=False)
    (args.out_dir / "efficiency.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
