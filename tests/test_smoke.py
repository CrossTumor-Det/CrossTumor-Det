from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from copy import deepcopy
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "ultralytics")]
CTD = str(CODE / "configs" / "crosstumor_det.yaml")


def check_schedule():
    from crosstumor import compute_fgc_scale

    for epoch, expected in [(0, 0.0), (9, 0.0), (10, 0.1), (14, 0.5), (19, 1.0), (20, 1.0)]:
        assert compute_fgc_scale(epoch, 1.0, 10, 20) == expected, epoch
    assert compute_fgc_scale(10, 0.5, 10, 10) == 0.5
    assert compute_fgc_scale(10, 0.5, 10, 9) == 0.5
    assert compute_fgc_scale(25, -1) == compute_fgc_scale(25, 0) == 0


def _bounded(x):
    assert torch.isfinite(x).all() and x.min() >= 0 and x.max() <= 1


def check_dr(device):
    from crosstumor import DRConfig, apply_strong, apply_weak, compute_image_cdf, hist_match_cdf

    x = torch.rand(3, 32, 32, device=device)
    x[:, 0, 0] = x[:, 0, 1] = 0.5
    ref = torch.rand_like(x).square()
    cdf = compute_image_cdf(ref)
    _bounded(cdf)
    assert (cdf[:, 1:] >= cdf[:, :-1]).all() and (cdf[:, -1] == 1).all()
    mapped = hist_match_cdf(x, cdf)
    _bounded(mapped)
    assert torch.equal(mapped[:, 0, 0], mapped[:, 0, 1])
    disabled = DRConfig(enabled=False)
    assert torch.equal(apply_weak(x, cfg=disabled), x)
    assert torch.equal(apply_strong(x, ref, cfg=disabled), x)
    _bounded(apply_weak(x))
    _bounded(apply_strong(x, ref))
    unit = (1.0, 1.0)
    cfg = DRConfig(
        hist_match=False, gaussian_noise=False, poisson_noise=False, gaussian_blur=False,
        weak_brightness=unit, weak_contrast=unit, weak_gamma=unit, weak_noise_sigma=(0.01, 0.01),
        strong_brightness=unit, strong_contrast=unit, strong_gamma=unit, strong_noise_sigma=(0.04, 0.04),
        hist_match_p=1.0, poisson_p=1.0, blur_p=1.0,
    )
    torch.testing.assert_close(apply_weak(x, cfg=cfg), x)
    torch.testing.assert_close(apply_strong(x, cfg=cfg, ref_cdf=cdf), x)
    for key in ("hist_match", "gaussian_noise", "poisson_noise", "gaussian_blur"):
        enabled = replace(cfg, **{key: True})
        out = apply_strong(x, cfg=enabled, ref_cdf=cdf)
        _bounded(out)
        assert not torch.allclose(out, x), key
        if key == "hist_match":
            torch.testing.assert_close(out, apply_strong(x, ref=ref, cfg=enabled))
        if key == "gaussian_noise":
            weak = apply_weak(x, cfg=enabled)
            _bounded(weak)
            assert not torch.allclose(weak, x)


def _batch(device, empty=False):
    n = 0 if empty else 2
    return {
        "img": torch.rand(2, 3, 128, 128, device=device),
        "img_strong": torch.rand(2, 3, 128, 128, device=device),
        "batch_idx": torch.arange(n, device=device),
        "cls": torch.zeros(n, 1, device=device),
        "bboxes": torch.tensor([[0.5, 0.5, 0.6, 0.6]], device=device).repeat(n, 1),
    }


def check_fgc(model, device):
    from crosstumor import FGCConfig, FGCLoss

    head = model.model[-1]
    shapes = [(2, head.no, 128 // int(s), 128 // int(s)) for s in head.stride]
    weak = [torch.randn(shape, device=device, requires_grad=True) for shape in shapes]
    strong = [torch.randn_like(feat, requires_grad=True) for feat in weak]
    modes = ("cls_box", "cls_only", "box_only", "none")
    for empty, scope in product((False, True), ("fg", "all")):
        batch = _batch(device, empty)
        values = {}
        for reduction, mode in product(("mean", "sum"), modes):
            cfg = FGCConfig(mode=mode, scope=scope, reduction=reduction)
            loss = FGCLoss(model, cfg=cfg)(weak, strong, batch)
            assert loss.ndim == 0 and torch.isfinite(loss), (cfg, empty)
            zero = mode == "none" or (empty and scope == "fg")
            assert (loss.item() == 0) if zero else (loss.item() > 0), (cfg, empty)
            values[reduction, mode] = loss.detach()
            loss.backward()
            assert all(feat.grad is None for feat in weak), cfg
            assert all(feat.grad is not None and torch.isfinite(feat.grad).all() for feat in strong), cfg
            assert any(feat.grad.count_nonzero() for feat in strong) == (not zero), cfg
            for feat in strong:
                feat.grad = None
        for reduction in ("mean", "sum"):
            torch.testing.assert_close(values[reduction, "cls_box"],
                                       values[reduction, "cls_only"] + values[reduction, "box_only"])
        if scope == "all":
            n_anchors = sum(bs * h * w for bs, _, h, w in shapes)
            for mode in modes:
                torch.testing.assert_close(values["sum", mode], values["mean", mode] * n_anchors)


def _model(device, mode="cls_box"):
    from crosstumor import CrosstumorDetectionModel, FGCConfig
    from ultralytics.cfg import get_cfg

    model = CrosstumorDetectionModel(CTD, nc=1, verbose=False, fgc_cfg=FGCConfig(mode=mode))
    model.args = get_cfg()
    return model.to(device)


def _check_backward(model, loss):
    loss.sum().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    model.zero_grad(set_to_none=True)


def check_model(model, device):
    from crosstumor import FGCConfig, FGCLoss
    from ultralytics.utils.loss import v8DetectionLoss

    batch = _batch(device)
    bs = len(batch["img"])
    for net, scale in [(model, 0.0), (_model(device, "none"), 1.0)]:
        net.train()
        loss, items = net({**batch, "fgc_scale": scale})
        assert loss.shape == items.shape == (4,) and not items.requires_grad
        assert loss[3] == items[3] == 0
        torch.testing.assert_close(loss.detach(), items * bs)
        _check_backward(net, loss)
    model.train()
    batch["fgc_scale"] = 0.7
    preds = model(batch["img"])
    with torch.no_grad():
        det_loss, det_items = v8DetectionLoss(model, tal_topk=10)(preds, batch)
        strong = model(batch["img_strong"])
        weighted = FGCLoss(model, cfg=FGCConfig())(preds, strong, batch) * batch["fgc_scale"]
    assert weighted > 0
    loss, items = model.loss(batch, preds)
    assert loss.shape == items.shape == (4,) and not items.requires_grad
    torch.testing.assert_close(items[:3], det_items)
    torch.testing.assert_close(loss[:3], det_loss)
    torch.testing.assert_close(items[3], weighted)
    torch.testing.assert_close(loss[3], weighted * bs)
    torch.testing.assert_close(loss.sum(), det_loss.sum() + weighted * bs)
    _check_backward(model, loss)
    if device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            loss, items = model(batch)
        assert torch.isfinite(loss).all() and torch.isfinite(items).all()
        _check_backward(model, loss)
    model.eval()
    with torch.no_grad():
        det_loss, det_items = model.loss(batch, model(batch["img"]))
        assert det_loss.shape == det_items.shape == (3,)
        assert torch.isfinite(det_loss).all() and torch.isfinite(det_items).all()


def _fresh_predict(path):
    program = """
import sys
sys.path[:0] = sys.argv[1:3]
import torch
from ultralytics import YOLO
ckpt = torch.load(sys.argv[3], map_location="cpu", weights_only=False)
assert ckpt["model"].model[-1].nc == 1
model = YOLO(sys.argv[3])
results = model.predict(torch.rand(1, 3, 128, 128), imgsz=128, device="cpu", verbose=False, save=False)
assert len(results) == 1 and torch.isfinite(results[0].boxes.data).all()
"""
    subprocess.run(
        [sys.executable, "-c", program, str(CODE), str(CODE / "ultralytics"), str(path)],
        check=True, cwd=path.parent,
    )


def check_counts_and_checkpoint(device, tmp):
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import get_num_params

    p_y11 = get_num_params(DetectionModel("yolo11n.yaml", nc=1, verbose=False))
    model = _model(device)
    p_ctd = get_num_params(model)
    assert 2_500_000 < p_y11 < 2_610_000 and p_y11 != 2_624_080, p_y11
    assert 3_000_000 < p_ctd < 3_150_000 and p_ctd != 2_624_080, p_ctd
    print(f"YOLO11n {p_y11:,} parameters, CrossTumor-Det {p_ctd:,} parameters")
    check_fgc(model, device)
    check_model(model, device)
    ckpt = tmp / "smoke.pt"
    torch.save({"model": deepcopy(model).cpu(), "train_args": {"task": "detect"}}, ckpt)
    _fresh_predict(ckpt)


def _synthetic_data(root):
    from PIL import Image

    images, labels = root / "images", root / "labels"
    images.mkdir()
    labels.mkdir()
    rng = np.random.default_rng(7)
    for i in range(4):
        pixels = rng.integers(0, 100, (128, 128, 3), dtype=np.uint8)
        pixels[32:96, 32:96] += 140
        Image.fromarray(pixels).save(images / f"{i}.png")
        (labels / f"{i}.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    data = root / "synthetic.yaml"
    data.write_text(json.dumps({"path": str(root), "train": "images", "val": "images", "names": ["tumor"]}),
                    encoding="utf-8")
    return data


def _stop_after_two(trainer):
    if trainer.epoch == 1:
        trainer.stop = True


def _check_log(path, epochs):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    assert [int(row["epoch"]) for row in rows] == list(range(1, epochs + 1)), rows
    fgc = [float(row["train/fgc_loss"]) for row in rows]
    assert fgc[0] == 0 and all(math.isfinite(loss) and loss > 0 for loss in fgc[1:]), fgc


def check_training(tmp, device):
    from crosstumor import CrosstumorTrainer
    from ultralytics import YOLO

    data = _synthetic_data(tmp)
    settings = dict(
        data=str(data), device=device, project=str(tmp), name="training", epochs=3, batch=2,
        imgsz=128, workers=0, cache=False, plots=False, pretrained=False, amp=False, save_period=1,
        fgc_warmup_start=1, fgc_warmup_end=2, mosaic=0.0, close_mosaic=0, exist_ok=True,
    )
    trainer = CrosstumorTrainer(overrides={"model": CTD, **settings})
    trainer.add_callback("on_model_save", _stop_after_two)
    trainer.train()
    _check_log(trainer.csv, 2)
    _fresh_predict(trainer.best)
    checkpoint = trainer.wdir / "epoch1.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["epoch"] == 1 and state["optimizer"] is not None and state["updates"] > 0
    resumed = YOLO(str(checkpoint))
    resumed.train(trainer=CrosstumorTrainer, resume=True, **settings)
    assert resumed.trainer.start_epoch == 2 and resumed.trainer.epoch == 2
    assert resumed.trainer.csv == trainer.csv
    _check_log(trainer.csv, 3)
    _fresh_predict(resumed.trainer.best)


def check_v2(device, tmp):
    from crosstumor import (
        CrosstumorDetectionModel,
        DRConfig,
        FGCConfig,
        apply_d4_batch,
        apply_fov_pad_batch,
        apply_strong_batch,
        invert_d4_feats,
    )
    from torch.nn.modules.batchnorm import _BatchNorm
    from ultralytics.cfg import get_cfg
    from ultralytics.utils.torch_utils import get_num_params

    for name in ("crosstumor_det_sdff.yaml",):
        cfg_path = str(CODE / "configs" / name)
        m = CrosstumorDetectionModel(cfg_path, nc=1, verbose=False).to(device).eval()
        p = get_num_params(m)
        assert 2_580_000 < p < 2_660_000, (name, p)
        x = torch.rand(1, 3, 128, 128, device=device)
        with torch.no_grad():
            y_single = m(x)
            y_batch = m(torch.cat([x, torch.rand_like(x)], dim=0))
            y_zero = m(torch.zeros_like(x))
        for a, b in zip(y_single[1], y_batch[1]):
            torch.testing.assert_close(a[0], b[0], rtol=1e-4, atol=1e-5)
        assert all(torch.isfinite(t).all() for t in y_zero[1]), name
        fused = deepcopy(m).fuse().eval()
        with torch.no_grad():
            yf = fused(x)
        for a, b in zip(y_single[1], yf[1]):
            torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-3)
        ckpt = tmp / f"{Path(name).stem}.pt"
        torch.save({"model": deepcopy(fused).cpu(), "train_args": {"task": "detect"}}, ckpt)
        _fresh_predict(ckpt)

    v2 = CrosstumorDetectionModel(str(CODE / "configs/crosstumor_det_sdff.yaml"), nc=1, verbose=False).to(device).eval()
    taps = {}
    hooks = [v2.model[i].register_forward_hook(lambda _m, _i, o, idx=i: taps.__setitem__(idx, o)) for i in (16, 17, 18)]
    with torch.no_grad():
        out640 = v2(torch.rand(1, 3, 640, 640, device=device))
    for h in hooks:
        h.remove()
    assert taps[16].shape == (1, 64, 80, 80) and taps[17].shape == (1, 16, 80, 80) and taps[18].shape == (1, 64, 80, 80)
    assert [f.shape[1] for f in out640[1]] == [65, 65, 65]
    with torch.no_grad():
        v2.model[18].proj.bn.weight.zero_()
        v2.model[18].proj.bn.bias.zero_()
        hooks = [v2.model[i].register_forward_hook(lambda _m, _i, o, idx=i: taps.__setitem__(idx, o)) for i in (16, 18)]
        v2(torch.rand(1, 3, 128, 128, device=device))
        for h in hooks:
            h.remove()
    torch.testing.assert_close(taps[18], taps[16])

    g1 = torch.Generator(device=device).manual_seed(42)
    g2 = torch.Generator(device=device).manual_seed(42)
    imgs = torch.rand(4, 3, 64, 64, device=device)
    s1 = apply_strong_batch(imgs, DRConfig(mode="v2"), generator=g1)
    s2 = apply_strong_batch(imgs, DRConfig(mode="v2"), generator=g2)
    _bounded(s1)
    assert s1.shape == imgs.shape and not torch.allclose(s1, imgs)
    torch.testing.assert_close(s1, s2)
    b_empty = _batch(device, empty=True)
    assert apply_fov_pad_batch(b_empty, 1.0, 0.5, 0.5)["bboxes"].numel() == 0
    b_fov = apply_fov_pad_batch(_batch(device, empty=False), 1.0, 0.5, 0.5)
    assert torch.allclose(b_fov["bboxes"][:, 2:], torch.full((2, 2), 0.3, device=device), atol=1e-4)
    canvas = torch.zeros(1, 3, 64, 64, device=device)
    canvas[:, :, 40:56, 12:20] = 1.0
    d4_in = {
        "img": canvas,
        "batch_idx": torch.zeros(1, device=device, dtype=torch.long),
        "cls": torch.zeros(1, 1, device=device),
        "bboxes": torch.tensor([[16.0 / 64.0, 48.0 / 64.0, 8.0 / 64.0, 16.0 / 64.0]], device=device),
    }
    for s in range(16):
        out_d4 = apply_d4_batch(d4_in, 1.0, generator=torch.Generator(device=device).manual_seed(s))
        cx, cy, bw, bh = out_d4["bboxes"][0].tolist()
        assert out_d4["img"][0, 0, int(cy * 64), int(cx * 64)].item() == 1.0, s
        x1, x2 = round((cx - bw / 2) * 64), round((cx + bw / 2) * 64)
        y1, y2 = round((cy - bh / 2) * 64), round((cy + bh / 2) * 64)
        assert out_d4["img"][0, 0, y1:y2, x1:x2].sum().item() == 128.0, s
    assert apply_d4_batch(b_empty, 1.0)["bboxes"].numel() == 0
    s_gin = apply_strong_batch(imgs, DRConfig(mode="v2", gin_p=1.0), generator=torch.Generator(device=device).manual_seed(9))
    _bounded(s_gin)

    cfg_v2 = FGCConfig(variant="v2", mode="cls_box")
    base_state = deepcopy(
        CrosstumorDetectionModel(
            str(CODE / "configs/crosstumor_det_sdff.yaml"),
            nc=1,
            verbose=False,
            fgc_cfg=cfg_v2,
            strong_det_weight=0.5,
            bn_isolate=True,
        )
        .to(device)
        .state_dict()
    )
    m_weak = CrosstumorDetectionModel(
        str(CODE / "configs/crosstumor_det_sdff.yaml"), nc=1, verbose=False, fgc_cfg=cfg_v2, bn_isolate=True
    ).to(device)
    m_weak.load_state_dict(base_state)
    m_weak.args = get_cfg()
    m_iso = CrosstumorDetectionModel(
        str(CODE / "configs/crosstumor_det_sdff.yaml"),
        nc=1,
        verbose=False,
        fgc_cfg=cfg_v2,
        strong_det_weight=0.5,
        bn_isolate=True,
    ).to(device)
    m_iso.load_state_dict(base_state)
    m_iso.args = get_cfg()
    m_weak.train()
    m_iso.train()
    batch = _batch(device)
    m_weak({**batch, "fgc_scale": 0.0, "strong_det_scale": 0.0})
    loss, items = m_iso({**batch, "fgc_scale": 0.3, "strong_det_scale": 0.5})
    assert loss.shape == items.shape == (4,) and torch.isfinite(loss).all() and items[3] > 0
    for bw, bi in zip(
        [mod for mod in m_weak.modules() if isinstance(mod, _BatchNorm)],
        [mod for mod in m_iso.modules() if isinstance(mod, _BatchNorm)],
    ):
        assert bi.track_running_stats is True
        torch.testing.assert_close(bw.running_mean, bi.running_mean)
        torch.testing.assert_close(bw.running_var, bi.running_var)
        assert bw.num_batches_tracked.item() == bi.num_batches_tracked.item() == 1
    loss.sum().backward()
    assert m_iso.model[0].conv.weight.grad is not None and torch.isfinite(m_iso.model[0].conv.weight.grad).all()
    assert m_iso.model[17].conv.conv.weight.grad.abs().sum() > 0
    assert m_iso.model[18].proj.conv.weight.grad.abs().sum() > 0
    m_iso.zero_grad(set_to_none=True)
    loss_nofgc, items_nofgc = m_iso({**batch, "fgc_scale": 0.0, "strong_det_scale": 0.5})
    assert items_nofgc[3] == 0 and torch.isfinite(loss_nofgc).all()
    _check_backward(m_iso, loss_nofgc)
    if device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            loss_amp, items_amp = m_iso({**batch, "fgc_scale": 0.3, "strong_det_scale": 0.5})
        assert torch.isfinite(loss_amp).all() and torch.isfinite(items_amp).all()
        _check_backward(m_iso, loss_amp)
    reg_max = 16
    for k in range(4):
        for vf in (False, True):
            fmap = torch.zeros(1, 4 * reg_max + 2, 8, 8, device=device)
            ay, ax = 2, 5
            edges = (1, 2, 3, 4)
            for side, val in enumerate(edges):
                fmap[0, side * reg_max + val, ay, ax] = 20.0
            fmap[0, 4 * reg_max, ay, ax] = 3.5
            fmap[0, 4 * reg_max + 1, ay, ax] = -1.25
            rot = fmap.clone()
            f_edges = list(edges)
            if k:
                rot = torch.rot90(rot, k, dims=(2, 3))
                for _ in range(k):
                    f_edges = [f_edges[1], f_edges[2], f_edges[3], f_edges[0]]
            if vf:
                rot = torch.flip(rot, dims=(2,))
                f_edges = [f_edges[0], f_edges[3], f_edges[2], f_edges[1]]
            ny, nx = ay, ax
            for _ in range(k):
                ny, nx = 7 - nx, ny
            if vf:
                ny = 7 - ny
            rot[:, : 4 * reg_max] = 0.0
            for side, val in enumerate(f_edges):
                rot[0, side * reg_max + val, ny, nx] = 20.0
            inv = invert_d4_feats([rot], [(k, vf)], reg_max)[0]
            torch.testing.assert_close(inv, fmap, rtol=0.0, atol=0.0)
    m_sdff = CrosstumorDetectionModel(
        str(CODE / "configs/crosstumor_det_sdff.yaml"),
        nc=1,
        verbose=False,
        fgc_cfg=FGCConfig(variant="v2", bg_topk=16, bg_weight=0.5),
        strong_det_weight=0.5,
    ).to(device)
    m_sdff.args = m_iso.args
    loss_sdff, items_sdff = m_sdff({**batch, "fgc_scale": 0.3, "strong_det_scale": 0.5, "strong_d4_ops": [(1, False), (3, True)]})
    assert torch.isfinite(loss_sdff).all() and torch.isfinite(items_sdff).all()
    _check_backward(m_sdff, loss_sdff)
    print("v2 architecture/DR/FGC/BN-isolation checks passed")


def main():
    parser = argparse.ArgumentParser(description="Check DR, FGC, detector losses and checkpoint portability.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--full", action="store_true", help="Train two synthetic epochs, then resume for epoch three.")
    args = parser.parse_args()
    if args.device != "cpu" and not args.device.isdigit():
        parser.error("Specify cpu or one GPU index")
    if not __debug__:
        parser.error("Run without Python optimization so assertions are enabled")
    with tempfile.TemporaryDirectory(prefix="crosstumor-smoke-") as folder:
        tmp = Path(folder)
        os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(tmp))
        from ultralytics.utils.torch_utils import select_device

        device = select_device(args.device)
        random.seed(7)
        torch.manual_seed(7)
        check_schedule()
        check_dr(device)
        check_counts_and_checkpoint(device, tmp)
        check_v2(device, tmp)
        if args.full:
            with patch("ultralytics.data.utils.check_font"):
                check_training(tmp, args.device)
    print(f"Smoke checks passed on {device} (full={args.full})")


if __name__ == "__main__":
    main()
