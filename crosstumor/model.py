from __future__ import annotations

from dataclasses import asdict
from typing import Any

import torch
from torch.nn.modules.batchnorm import _BatchNorm
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss

from .fgc import FGCConfig, FGCLoss

__all__ = ("CrosstumorDetectionModel", "invert_d4_feats")

_INV_ROT_PERM = ((0, 1, 2, 3), (3, 0, 1, 2), (2, 3, 0, 1), (1, 2, 3, 0))
_VFLIP_PERM = (0, 3, 2, 1)


def invert_d4_feats(feats, ops, reg_max: int):
    is_tuple = isinstance(preds := feats, tuple)
    maps = preds[1] if is_tuple else preds
    dfl_c = 4 * reg_max
    aligned = []
    for fmap in maps:
        _, _, hf, wf = fmap.shape
        rows = []
        for idx, (k, vf) in enumerate(ops):
            row = fmap[idx]
            perm = [0, 1, 2, 3]
            if vf:
                row = torch.flip(row, dims=(1,))
                perm = [perm[p] for p in _VFLIP_PERM]
            k_mod = int(k) % 4
            if k_mod:
                row = torch.rot90(row, -k_mod, dims=(1, 2))
                perm = [perm[p] for p in _INV_ROT_PERM[k_mod]]
            if perm != [0, 1, 2, 3]:
                dist = row[:dfl_c].reshape(4, reg_max, hf, wf)[perm].reshape(dfl_c, hf, wf)
                row = torch.cat((dist, row[dfl_c:]), dim=0)
            rows.append(row)
        aligned.append(torch.stack(rows, dim=0))
    return (preds[0], aligned) if is_tuple else aligned


class CrosstumorDetectionModel(DetectionModel):
    def __init__(
        self,
        cfg="yolo11n.yaml",
        ch=3,
        nc=None,
        verbose=True,
        fgc_cfg: FGCConfig | dict[str, Any] | None = None,
        tal_topk: int = 10,
        strong_det_weight: float = 0.0,
        bn_isolate: bool = False,
    ):
        self.tal_topk = int(tal_topk)
        self.strong_det_weight = float(strong_det_weight)
        self.bn_isolate = bool(bn_isolate)
        if not isinstance(fgc_cfg, FGCConfig):
            fgc_cfg = FGCConfig(**{"tal_topk": self.tal_topk, **(fgc_cfg or {})})
        self.fgc_cfg_dict = asdict(fgc_cfg)
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.fgc_criterion = None

    def __getstate__(self):
        state = super().__getstate__()
        state["criterion"] = None
        state["fgc_criterion"] = None
        return state

    def init_criterion(self):
        with torch.inference_mode(False):
            self.fgc_criterion = FGCLoss(self, cfg=FGCConfig(**self.fgc_cfg_dict))
            return v8DetectionLoss(self, tal_topk=self.tal_topk)

    def loss(self, batch, preds=None):
        if preds is None:
            preds = self.forward(batch["img"])
        device = batch["img"].device
        if getattr(self, "criterion", None) is not None and self.criterion.device != device:
            self.criterion = None
        det_loss, det_items = super().loss(batch, preds)
        if not self.training:
            return det_loss, det_items

        fgc_scale = float(batch.get("fgc_scale", 0.0))
        strong_det_w = float(batch.get("strong_det_scale", getattr(self, "strong_det_weight", 0.0)))
        need_fgc = fgc_scale > 0.0 and self.fgc_cfg_dict.get("mode", "cls_box") != "none"
        need_strong_det = strong_det_w > 0.0
        bs = batch["img"].shape[0]
        if (need_fgc or need_strong_det) and "img_strong" in batch:
            saved_bn = []
            if getattr(self, "bn_isolate", False):
                for mod in self.modules():
                    if isinstance(mod, _BatchNorm) and mod.training:
                        saved_bn.append((mod, mod.track_running_stats))
                        mod.track_running_stats = False
            try:
                preds_s = self.forward(batch["img_strong"])
            finally:
                for mod, flag in saved_bn:
                    mod.track_running_stats = flag
            d4_ops = batch.get("strong_d4_ops")
            if d4_ops:
                preds_s = invert_d4_feats(preds_s, d4_ops, int(self.model[-1].reg_max))
            if need_strong_det:
                det_s, items_s = super().loss(batch, preds_s)
                denom = 1.0 + strong_det_w
                det_loss = (det_loss + strong_det_w * det_s) / denom
                det_items = (det_items + strong_det_w * items_s) / denom
            if need_fgc:
                if self.fgc_criterion is None or self.fgc_criterion.device != device:
                    self.fgc_criterion = FGCLoss(self, cfg=FGCConfig(**self.fgc_cfg_dict))
                fgc_weighted = self.fgc_criterion(preds, preds_s, batch).float() * fgc_scale
            else:
                fgc_weighted = det_loss.new_zeros(())
        else:
            fgc_weighted = det_loss.new_zeros(())
        return (
            torch.cat([det_loss, (fgc_weighted * bs).to(det_loss.dtype).view(1)]),
            torch.cat([det_items, fgc_weighted.detach().to(det_items.dtype).view(1)]),
        )
