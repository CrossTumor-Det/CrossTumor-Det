from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.tal import TaskAlignedAssigner, dist2bbox, make_anchors

__all__ = ("FGCConfig", "FGCLoss")


@dataclass
class FGCConfig:
    mode: str = "cls_box"
    scope: str = "fg"
    lambda_box: float = 1.0
    tal_topk: int = 10
    eps: float = 1e-6
    reduction: str = "mean"
    variant: str = "v1"
    cls_gain: float = 0.5
    box_gain: float = 7.5
    bg_topk: int = 0
    bg_weight: float = 0.0

    def __post_init__(self):
        if self.mode not in ("cls_box", "cls_only", "box_only", "none"):
            raise ValueError("mode must be cls_box, cls_only, box_only or none")
        if self.scope not in ("fg", "all"):
            raise ValueError("scope must be fg or all")
        if self.reduction not in ("mean", "sum"):
            raise ValueError("reduction must be mean or sum")
        if self.variant not in ("v1", "v2"):
            raise ValueError("variant must be v1 or v2")
        for name in ("lambda_box", "cls_gain", "box_gain", "bg_weight"):
            val = getattr(self, name)
            if type(val) not in (int, float) or not math.isfinite(val) or val < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if type(self.bg_topk) is not int or self.bg_topk < 0:
            raise ValueError("bg_topk must be a nonnegative integer")
        if type(self.tal_topk) is not int or self.tal_topk < 1:
            raise ValueError("tal_topk must be a positive integer")
        if type(self.eps) not in (int, float) or not 0 < self.eps < 0.5:
            raise ValueError("eps must lie strictly between 0 and 0.5")


def _bernoulli_kl(scores_w, scores_s, eps):
    upper = min(1 - eps, 1 - torch.finfo(torch.float32).eps / 2)
    q_w = scores_w.detach().float().sigmoid().clamp(eps, upper)
    q_s = scores_s.float().sigmoid().clamp(eps, upper)
    return q_w * (q_w.log() - q_s.log()) + (1 - q_w) * ((-q_w).log1p() - (-q_s).log1p())


def _paired_iou(boxes_w, boxes_s, eps):
    lo_w, hi_w = boxes_w.detach().float().chunk(2, dim=-1)
    lo_s, hi_s = boxes_s.float().chunk(2, dim=-1)
    inter = (torch.minimum(hi_w, hi_s) - torch.maximum(lo_w, lo_s)).clamp_min(0).prod(-1)
    area_w = (hi_w - lo_w).clamp_min(0).prod(-1)
    area_s = (hi_s - lo_s).clamp_min(0).prod(-1)
    return inter / (area_w + area_s - inter + eps)


class FGCLoss:
    def __init__(
        self,
        model,
        cfg: FGCConfig | None = None,
        tal_topk: int | None = None,
        lambda_box: float | None = None,
        eps: float | None = None,
    ):
        overrides = {"tal_topk": tal_topk, "lambda_box": lambda_box, "eps": eps}
        self.cfg = replace(cfg or FGCConfig(), **{k: v for k, v in overrides.items() if v is not None})
        head = model.model[-1]
        self.device = next(model.parameters()).device
        self.stride = head.stride.to(device=self.device, dtype=torch.float32)
        self.nc = head.nc
        self.reg_max = head.reg_max
        self.no = self.nc + self.reg_max * 4
        self.proj = torch.arange(self.reg_max, dtype=torch.float32, device=self.device)
        if self.cfg.scope == "fg" and self.cfg.mode != "none":
            self.assigner = TaskAlignedAssigner(topk=self.cfg.tal_topk, num_classes=self.nc, alpha=0.5, beta=6.0)

    def _split(self, feats):
        predictions = torch.cat([f.reshape(f.shape[0], self.no, -1) for f in feats], dim=2).transpose(1, 2)
        return predictions.split((self.reg_max * 4, self.nc), dim=-1)

    def _decode(self, anchor_points, pred_distri):
        dist = pred_distri.float()
        if self.reg_max > 1:
            dist = dist.reshape(*dist.shape[:-1], 4, self.reg_max).softmax(-1).matmul(self.proj)
        return dist2bbox(dist, anchor_points, xywh=False)

    def _targets(self, batch, batch_size, scale_tensor):
        indices = batch["batch_idx"].reshape(-1).to(device=self.device, dtype=torch.long)
        labels = batch["cls"].reshape(-1, 1).to(scale_tensor)
        boxes = xywh2xyxy(batch["bboxes"].to(scale_tensor) * scale_tensor)
        counts = torch.bincount(indices, minlength=batch_size)
        targets = scale_tensor.new_zeros((batch_size, int(counts.max()), 5))
        order = indices.argsort(stable=True)
        rows = indices[order]
        offsets = counts.cumsum(0) - counts
        cols = torch.arange(indices.numel(), device=self.device) - offsets[rows]
        targets[rows, cols] = torch.cat((labels, boxes), dim=1)[order]
        return targets.split((1, 4), dim=2)

    def __call__(self, feats_w, feats_s, batch) -> torch.Tensor:
        feats_w = feats_w[1] if isinstance(feats_w, tuple) else feats_w
        feats_s = feats_s[1] if isinstance(feats_s, tuple) else feats_s
        self.device = feats_w[0].device
        self.proj = self.proj.to(self.device)
        self.stride = self.stride.to(self.device)
        cfg = self.cfg
        with torch.autocast(device_type=self.device.type, enabled=False):
            pred_distri_s, pred_scores_s = self._split(feats_s)
            if cfg.mode == "none":
                return pred_scores_s.float().sum() * 0.0

            pred_distri_w, pred_scores_w = self._split([f.detach() for f in feats_w])
            if cfg.scope == "fg" or cfg.mode != "cls_only":
                anchor_points, stride_tensor = make_anchors(feats_w, self.stride, 0.5)
                anchor_points = anchor_points.float()
                stride_tensor = stride_tensor.float()
                pred_bboxes_w = self._decode(anchor_points, pred_distri_w)

            target_scores = None
            if cfg.scope == "fg":
                h, w = feats_w[0].shape[2:]
                scale = self.stride[0] * self.stride.new_tensor((w, h, w, h))
                gt_labels, gt_bboxes = self._targets(batch, pred_scores_w.shape[0], scale)
                _, _, target_scores, mask, _ = self.assigner(
                    pred_scores_w.detach().float().sigmoid(),
                    pred_bboxes_w.detach().float() * stride_tensor,
                    anchor_points * stride_tensor,
                    gt_labels,
                    gt_bboxes,
                    gt_bboxes.sum(-1, keepdim=True) > 0,
                )
                mask = mask.bool()
            else:
                mask = torch.ones(pred_scores_s.shape[:2], device=self.device, dtype=torch.bool)

            images, anchors = mask.nonzero(as_tuple=True)
            bg_loss = pred_scores_s.float().sum() * 0.0
            if cfg.variant == "v2" and cfg.mode != "box_only" and cfg.bg_topk > 0 and cfg.bg_weight > 0.0:
                bg_conf = pred_scores_s.detach().float().sigmoid().max(dim=-1).values.masked_fill(mask, -1.0)
                k_bg = min(cfg.bg_topk, bg_conf.shape[1])
                if k_bg > 0:
                    _, bg_idx = bg_conf.topk(k_bg, dim=1)
                    b_idx = torch.arange(bg_idx.shape[0], device=self.device)[:, None]
                    valid_bg = (~mask[b_idx, bg_idx]).float().unsqueeze(-1)
                    lw_bg = pred_scores_w[b_idx, bg_idx].detach().float()
                    ls_bg = pred_scores_s[b_idx, bg_idx].float()
                    qw_bg = lw_bg.sigmoid()
                    kl_bg = qw_bg * (F.logsigmoid(lw_bg) - F.logsigmoid(ls_bg)) + (1.0 - qw_bg) * (
                        F.logsigmoid(-lw_bg) - F.logsigmoid(-ls_bg)
                    )
                    bg_loss = cfg.bg_weight * (kl_bg * valid_bg).sum() / (valid_bg.sum() * self.nc).clamp_min(1.0)
            if anchors.numel() == 0:
                return bg_loss

            if cfg.variant == "v2":
                q = target_scores[images, anchors].detach().float() if target_scores is not None else None
                q_box = q.sum(dim=-1) if q is not None else None
                denom = q_box.sum().clamp_min(1.0) if q_box is not None else float(anchors.numel())
                if cfg.mode != "box_only":
                    lw = pred_scores_w[images, anchors].detach().float()
                    ls = pred_scores_s[images, anchors].float()
                    qw = lw.sigmoid()
                    kl = qw * (F.logsigmoid(lw) - F.logsigmoid(ls)) + (1.0 - qw) * (F.logsigmoid(-lw) - F.logsigmoid(-ls))
                    cls = cfg.cls_gain * ((kl * q).sum() / denom if q is not None else kl.mean()) + bg_loss
                    if cfg.mode == "cls_only":
                        return cls
                boxes_w = pred_bboxes_w[images, anchors].detach().float()
                boxes_s = self._decode(anchor_points[anchors], pred_distri_s[images, anchors]).float()
                ciou = bbox_iou(boxes_w, boxes_s, xywh=False, CIoU=True).reshape(-1).clamp(-1.0, 1.0)
                box_err = 1.0 - ciou
                box = cfg.box_gain * cfg.lambda_box * ((box_err * q_box).sum() / denom if q_box is not None else box_err.mean())
                if cfg.mode == "box_only":
                    return box
                return cls + box

            reduce = torch.mean if cfg.reduction == "mean" else torch.sum
            if cfg.mode != "box_only":
                scores_w = pred_scores_w[images, anchors]
                scores_s = pred_scores_s[images, anchors]
                cls = reduce(_bernoulli_kl(scores_w, scores_s, cfg.eps))
                if cfg.mode == "cls_only":
                    return cls

            boxes_w = pred_bboxes_w[images, anchors]
            boxes_s = self._decode(anchor_points[anchors], pred_distri_s[images, anchors])
            box = reduce(1 - _paired_iou(boxes_w, boxes_s, cfg.eps))
            if cfg.mode == "box_only":
                return cfg.lambda_box * box
            return cls + cfg.lambda_box * box
