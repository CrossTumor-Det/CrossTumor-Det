from __future__ import annotations

import random
from copy import copy
from os.path import realpath

import numpy as np
import torch
from PIL import Image
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils import DEFAULT_CFG, RANK

from .dr import DRConfig, apply_d4_batch, apply_fov_pad_batch, apply_strong, apply_strong_batch, apply_weak
from .fgc import FGCConfig
from .model import CrosstumorDetectionModel

__all__ = ("CrosstumorTrainer", "compute_fgc_scale")

_LOSS_NAMES = ("box_loss", "cls_loss", "dfl_loss", "fgc_loss")


def compute_fgc_scale(epoch: int, weight: float, warmup_start: int = 10, warmup_end: int = 20) -> float:
    if weight <= 0.0 or epoch < warmup_start:
        return 0.0
    if warmup_end <= warmup_start or epoch >= warmup_end:
        return float(weight)
    return float(weight) * float(epoch - warmup_start + 1) / float(warmup_end - warmup_start)


class _CrosstumorValidator(DetectionValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        if self.training:
            self.loss = self.loss[:3]


class CrosstumorTrainer(DetectionTrainer):
    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        overrides = dict(overrides or {})
        self.fgc_weight = float(overrides.pop("fgc_weight", 1.0))
        self.fgc_warmup_start = int(overrides.pop("fgc_warmup_start", 10))
        self.fgc_warmup_end = int(overrides.pop("fgc_warmup_end", 20))
        self.tal_topk = int(overrides.pop("tal_topk", 10))
        self.fgc_strong_det_weight = float(overrides.pop("fgc_strong_det_weight", 0.0))
        self.fgc_strong_det_warmup = bool(overrides.pop("fgc_strong_det_warmup", False))
        self.fgc_bn_isolate = bool(overrides.pop("fgc_bn_isolate", False))
        self.fgc_d4_equiv = bool(overrides.pop("fgc_d4_equiv", False))
        self.fgc_cfg = FGCConfig(
            mode=overrides.pop("fgc_mode", "cls_box"),
            scope=overrides.pop("fgc_scope", "fg"),
            lambda_box=float(overrides.pop("fgc_lambda_box", 1.0)),
            tal_topk=self.tal_topk,
            reduction=overrides.pop("fgc_reduction", "mean"),
            variant=overrides.pop("fgc_variant", "v1"),
            cls_gain=float(overrides.pop("fgc_cls_gain", 0.5)),
            box_gain=float(overrides.pop("fgc_box_gain", 7.5)),
            bg_topk=int(overrides.pop("fgc_bg_topk", 0)),
            bg_weight=float(overrides.pop("fgc_bg_weight", 0.0)),
        )
        self.dr_cfg = DRConfig(
            enabled=overrides.pop("dr_enabled", True),
            hist_match=overrides.pop("dr_hist_match", True),
            gaussian_noise=overrides.pop("dr_gaussian_noise", True),
            poisson_noise=overrides.pop("dr_poisson_noise", True),
            gaussian_blur=overrides.pop("dr_gaussian_blur", True),
            mode=overrides.pop("dr_mode", "v1"),
            fov_pad_p=float(overrides.pop("dr_fov_pad_p", 0.0)),
            fov_scale_min=float(overrides.pop("dr_fov_scale_min", 0.45)),
            fov_scale_max=float(overrides.pop("dr_fov_scale_max", 0.85)),
            d4_p=float(overrides.pop("dr_d4_p", 0.0)),
            gin_p=float(overrides.pop("dr_gin_p", 0.0)),
            contrast_min=float(overrides.pop("dr_contrast_min", 0.25)),
            contrast_max=float(overrides.pop("dr_contrast_max", 2.2)),
            bias_p=float(overrides.pop("dr_bias_p", 0.35)),
            window_p=float(overrides.pop("dr_window_p", 0.80)),
            bezier_p=float(overrides.pop("dr_bezier_p", 0.30)),
        )
        self.dr_single_view = overrides.pop("dr_single_view", "weak")
        self.wo_dr_mode = overrides.pop("wo_dr_mode", "hsv_jitter")
        if self.dr_single_view not in ("weak", "strong", "mixed"):
            raise ValueError("dr_single_view must be weak, strong or mixed")
        if self.wo_dr_mode not in ("hsv_jitter", "brightness_jitter", "identical"):
            raise ValueError("wo_dr_mode must be hsv_jitter, brightness_jitter or identical")
        self._ref_files = None
        self._ref_cdfs = None
        self._dr_epoch = -1
        self._dr_step = 0
        super().__init__(cfg, overrides, _callbacks)
        self.loss_names = _LOSS_NAMES

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = CrosstumorDetectionModel(
            cfg,
            nc=self.data["nc"],
            ch=self.data["channels"],
            verbose=verbose and RANK == -1,
            fgc_cfg=self.fgc_cfg,
            tal_topk=self.tal_topk,
            strong_det_weight=self.fgc_strong_det_weight,
            bn_isolate=self.fgc_bn_isolate,
        )
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        self.loss_names = _LOSS_NAMES
        return _CrosstumorValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )

    def label_loss_items(self, loss_items=None, prefix="train"):
        names = _LOSS_NAMES[:3] if prefix == "val" else _LOSS_NAMES
        keys = [f"{prefix}/{name}" for name in names]
        if loss_items is None:
            return keys
        return {key: round(float(value), 5) for key, value in zip(keys, loss_items)}

    def _build_ref_pool(self, channels: int):
        if channels not in (1, 3):
            raise ValueError("Histogram matching requires grayscale or RGB images")
        files = list(dict.fromkeys(realpath(path) for path in self.train_loader.dataset.im_files))
        cdfs = np.empty((len(files), channels, 256), dtype=np.float32)
        for i, path in enumerate(files):
            with Image.open(path) as image:
                mode = "L" if channels == 1 or image.mode == "L" else "RGB"
                pixels = np.asarray(image.convert(mode), dtype=np.uint8)
            planes = pixels[None] if pixels.ndim == 2 else pixels.transpose(2, 0, 1)
            for c, plane in enumerate(planes):
                counts = np.bincount(plane.ravel(), minlength=256)
                cdfs[i, c] = counts.cumsum() / plane.size
            if len(planes) == 1 and channels == 3:
                cdfs[i, 1:] = cdfs[i, 0]
        self._ref_files = files
        self._ref_index = {path: i for i, path in enumerate(files)}
        self._ref_cdfs = torch.from_numpy(cdfs)

    def _sample_ref_cdf(self, path, channels: int):
        if self._ref_cdfs is None:
            self._build_ref_pool(channels)
        n = len(self._ref_files)
        if n <= 1:
            return None
        excluded = self._ref_index.get(str(path))
        if excluded is None:
            excluded = self._ref_index.get(realpath(path))
        idx = random.randrange(n if excluded is None else n - 1)
        if excluded is not None and idx >= excluded:
            idx += 1
        return self._ref_cdfs[idx]

    def _strong_view(self, x, batch, k):
        ref_cdf = None
        if self.dr_cfg.hist_match:
            ref_cdf = self._sample_ref_cdf(batch["im_file"][k], x.shape[0])
            if ref_cdf is not None:
                ref_cdf = ref_cdf.to(x.device)
        return apply_strong(x, cfg=self.dr_cfg, ref_cdf=ref_cdf)

    def _batch_generator(self, device: torch.device, epoch: int) -> torch.Generator:
        if epoch != self._dr_epoch:
            self._dr_epoch = epoch
            self._dr_step = 0
        seed = int(getattr(self.args, "seed", 0))
        mixed = (seed * 1000003 + max(epoch, 0) * 10007 + self._dr_step * 97 + 17) & 0x7FFFFFFF
        self._dr_step += 1
        gen = torch.Generator(device=device)
        gen.manual_seed(mixed)
        return gen

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if self.model is None or not self.model.training:
            return batch

        epoch = getattr(self, "epoch", 0)
        fgc_scale = compute_fgc_scale(epoch, self.fgc_weight, self.fgc_warmup_start, self.fgc_warmup_end)
        ramp = compute_fgc_scale(epoch, 1.0, self.fgc_warmup_start, self.fgc_warmup_end) if self.fgc_strong_det_warmup else 1.0
        strong_det_scale = self.fgc_strong_det_weight * ramp
        need_strong = (self.fgc_cfg.mode != "none" and fgc_scale > 0.0) or strong_det_scale > 0.0
        need_gen = self.dr_cfg.mode == "v2" or self.dr_cfg.fov_pad_p > 0.0 or self.dr_cfg.d4_p > 0.0 or self.fgc_d4_equiv
        gen = self._batch_generator(batch["img"].device, epoch) if need_gen else None
        if self.dr_cfg.d4_p > 0.0:
            batch = apply_d4_batch(batch, self.dr_cfg.d4_p, generator=gen)
        if self.dr_cfg.fov_pad_p > 0.0:
            batch = apply_fov_pad_batch(
                batch, self.dr_cfg.fov_pad_p, self.dr_cfg.fov_scale_min, self.dr_cfg.fov_scale_max, generator=gen
            )
        img_orig = batch["img"]
        if self.dr_cfg.enabled:
            if self.dr_cfg.mode == "v2":
                if need_strong:
                    batch["img_strong"] = apply_strong_batch(img_orig, self.dr_cfg, generator=gen)
                elif self.fgc_cfg.mode == "none" and self.dr_single_view != "weak":
                    strong_all = apply_strong_batch(img_orig, self.dr_cfg, generator=gen)
                    if self.dr_single_view == "strong":
                        batch["img"] = strong_all
                    else:
                        mask = torch.rand((img_orig.shape[0], 1, 1, 1), device=img_orig.device, generator=gen) < 0.5
                        batch["img"] = torch.where(mask, strong_all, img_orig)
            elif self.fgc_cfg.mode == "none" and not need_strong:
                views = []
                for k, x in enumerate(img_orig):
                    strong = self.dr_single_view == "strong" or (
                        self.dr_single_view == "mixed" and random.random() < 0.5
                    )
                    views.append(self._strong_view(x, batch, k) if strong else apply_weak(x, self.dr_cfg))
                batch["img"] = torch.stack(views)
            else:
                batch["img"] = torch.stack([apply_weak(x, self.dr_cfg) for x in img_orig])
                if need_strong:
                    batch["img_strong"] = torch.stack([self._strong_view(x, batch, k) for k, x in enumerate(img_orig)])
        elif need_strong:
            if self.wo_dr_mode in ("hsv_jitter", "brightness_jitter"):
                gains = img_orig.new_tensor([random.uniform(0.9, 1.1) for _ in range(len(img_orig))])
                batch["img_strong"] = (img_orig * gains[:, None, None, None]).clamp_(0, 1)
            else:
                batch["img_strong"] = img_orig.clone()
        if self.fgc_d4_equiv and "img_strong" in batch and batch["img_strong"].shape[0] > 0:
            strong = batch["img_strong"]
            bs, _, sh, sw = strong.shape
            codes = torch.randint(1, 8 if sh == sw else 4, (bs,), device=strong.device, generator=gen).tolist()
            ops = []
            tiles = []
            for idx, code in enumerate(codes):
                if sh == sw:
                    k, vf = int(code % 4), bool(code >= 4)
                else:
                    k, vf = int((code % 2) * 2), bool(code >= 2)
                tile = strong[idx]
                if k:
                    tile = torch.rot90(tile, k, dims=(1, 2))
                if vf:
                    tile = torch.flip(tile, dims=(1,))
                tiles.append(tile.contiguous())
                ops.append((k, vf))
            batch["img_strong"] = torch.stack(tiles, dim=0)
            batch["strong_d4_ops"] = ops
        batch["fgc_scale"] = fgc_scale
        batch["strong_det_scale"] = strong_det_scale
        return batch
