from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

__all__ = (
    "DRConfig",
    "compute_image_cdf",
    "hist_match_cdf",
    "apply_weak",
    "apply_strong",
    "apply_strong_batch",
    "apply_fov_pad_batch",
    "apply_d4_batch",
)

_BLUR_KERNEL_CACHE: dict[torch.device, torch.Tensor] = {}


@dataclass
class DRConfig:
    enabled: bool = True
    hist_match: bool = True
    gaussian_noise: bool = True
    poisson_noise: bool = True
    gaussian_blur: bool = True
    weak_brightness: tuple[float, float] = (0.9, 1.1)
    weak_contrast: tuple[float, float] = (0.9, 1.1)
    weak_gamma: tuple[float, float] = (0.9, 1.1)
    weak_noise_sigma: tuple[float, float] = (0.0, 0.01)
    strong_brightness: tuple[float, float] = (0.7, 1.3)
    strong_contrast: tuple[float, float] = (0.6, 1.4)
    strong_gamma: tuple[float, float] = (0.5, 1.5)
    strong_noise_sigma: tuple[float, float] = (0.0, 0.05)
    poisson_p: float = 0.3
    blur_p: float = 0.3
    blur_kernels: tuple[int, ...] = (3, 5, 7)
    hist_match_p: float = 0.5
    mode: str = "v1"
    fov_pad_p: float = 0.0
    fov_scale_min: float = 0.45
    fov_scale_max: float = 0.85
    d4_p: float = 0.0
    gin_p: float = 0.0
    contrast_min: float = 0.25
    contrast_max: float = 2.2
    bias_p: float = 0.35
    window_p: float = 0.80
    bezier_p: float = 0.30

    def __post_init__(self):
        if self.mode not in ("v1", "v2"):
            raise ValueError("DRConfig.mode must be v1 or v2")
        for name in ("fov_pad_p", "d4_p", "gin_p", "bias_p", "window_p", "bezier_p"):
            val = getattr(self, name)
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if not 0.1 <= self.fov_scale_min <= self.fov_scale_max <= 1.0:
            raise ValueError("fov_scale bounds must satisfy 0.1 <= min <= max <= 1.0")
        if not 0.05 <= self.contrast_min <= self.contrast_max <= 10.0:
            raise ValueError("contrast bounds must satisfy 0.05 <= min <= max <= 10.0")


def _pixel_bins(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 3 or not x.numel():
        raise ValueError("Expected a non-empty (C, H, W) image")
    return x.float().flatten(1).mul(255).round_().clamp_(0, 255).long()


def _cdf_from_bins(bins: torch.Tensor) -> torch.Tensor:
    channels = bins.shape[0]
    offsets = torch.arange(channels, device=bins.device)[:, None] * 256
    counts = torch.bincount((bins + offsets).flatten(), minlength=channels * 256)
    cumulative = counts.view(channels, 256).cumsum(1).float()
    return cumulative / cumulative[:, -1:]


def compute_image_cdf(x: torch.Tensor) -> torch.Tensor:
    return _cdf_from_bins(_pixel_bins(x.unsqueeze(0) if x.ndim == 2 else x))


def hist_match_cdf(x: torch.Tensor, ref_cdf: torch.Tensor) -> torch.Tensor:
    bins = _pixel_bins(x)
    src_cdf = _cdf_from_bins(bins)
    if ref_cdf.shape not in ((1, 256), (x.shape[0], 256)):
        raise ValueError("Expected reference CDF of shape (1, 256) or (C, 256)")
    ref_cdf = ref_cdf.to(src_cdf).expand_as(src_cdf).contiguous()
    lut = torch.searchsorted(ref_cdf, src_cdf, right=False).clamp(0, 255).float() / 255.0
    return lut.gather(1, bins).view_as(x).clamp_(0, 1).to(x.dtype)


def _photometric(x, brightness, contrast, gamma, noise_sigma):
    x = (x.float() * random.uniform(*brightness)).clamp_(0, 1)
    mean = x.mean(dim=(-2, -1), keepdim=True)
    x = ((x - mean) * random.uniform(*contrast) + mean).clamp_(0, 1)
    x = x.pow(random.uniform(*gamma))
    if noise_sigma is not None:
        x = (x + torch.randn_like(x) * random.uniform(*noise_sigma)).clamp_(0, 1)
    return x


def _gaussian_blur(x: torch.Tensor, k: int) -> torch.Tensor:
    if k < 1 or k % 2 == 0:
        raise ValueError("Gaussian blur kernel sizes must be positive and odd")
    sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
    ax = torch.arange(k, device=x.device, dtype=torch.float32) - (k - 1) / 2
    g = torch.exp(-ax.square() / (2 * sigma**2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :])[None, None].repeat(x.shape[0], 1, 1, 1)
    with torch.autocast(device_type=x.device.type, enabled=False):
        out = F.conv2d(x.unsqueeze(0), kernel, padding=k // 2, groups=x.shape[0])
    return out.squeeze(0).clamp_(0, 1)


def apply_weak(x: torch.Tensor, cfg: DRConfig | None = None) -> torch.Tensor:
    cfg = cfg or DRConfig()
    if not cfg.enabled:
        return x.clone()
    view = _photometric(
        x, cfg.weak_brightness, cfg.weak_contrast, cfg.weak_gamma, cfg.weak_noise_sigma if cfg.gaussian_noise else None
    )
    return view.clamp_(0, 1).to(x.dtype)


def apply_strong(
    x: torch.Tensor,
    ref: torch.Tensor | None = None,
    cfg: DRConfig | None = None,
    ref_cdf: torch.Tensor | None = None,
) -> torch.Tensor:
    cfg = cfg or DRConfig()
    if not cfg.enabled:
        return x.clone()
    view = _photometric(
        x,
        cfg.strong_brightness,
        cfg.strong_contrast,
        cfg.strong_gamma,
        cfg.strong_noise_sigma if cfg.gaussian_noise else None,
    )
    if cfg.poisson_noise and random.random() < cfg.poisson_p:
        view = (torch.poisson(view * 255.0) / 255.0).clamp_(0, 1)
    if cfg.gaussian_blur and random.random() < cfg.blur_p:
        view = _gaussian_blur(view, random.choice(cfg.blur_kernels))
    if cfg.hist_match and (ref_cdf is not None or ref is not None) and random.random() < cfg.hist_match_p:
        view = hist_match_cdf(view, ref_cdf if ref_cdf is not None else compute_image_cdf(ref))
    return view.clamp_(0, 1).to(x.dtype)


def _cached_blur_5x5(device: torch.device) -> torch.Tensor:
    kernel = _BLUR_KERNEL_CACHE.get(device)
    if kernel is None:
        ax = torch.arange(5, device=device, dtype=torch.float32) - 2.0
        g = torch.exp(-ax.square() / 2.0)
        g = g / g.sum()
        kernel = (g[:, None] * g[None, :]).view(1, 1, 5, 5)
        _BLUR_KERNEL_CACHE[device] = kernel
    return kernel


def _rand(shape, device: torch.device, generator: torch.Generator | None) -> torch.Tensor:
    return torch.rand(shape, device=device, dtype=torch.float32, generator=generator)


def _uniform(shape, low: float, high: float, device: torch.device, generator: torch.Generator | None) -> torch.Tensor:
    return low + (high - low) * _rand(shape, device, generator)


@torch.no_grad()
def apply_strong_batch(
    x: torch.Tensor,
    cfg: DRConfig | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError("Expected (B, C, H, W) tensor")
    cfg = cfg or DRConfig(mode="v2")
    if not cfg.enabled or x.shape[0] == 0:
        return x.clone()
    b, c, h, w = x.shape
    dev = x.device
    with torch.autocast(device_type=dev.type, enabled=False):
        out = x.float().clamp(0.0, 1.0)
        if cfg.bias_p > 0.0:
            bias_mask = _rand((b, 1, 1, 1), dev, generator) < cfg.bias_p
            if bias_mask.any():
                grid = _uniform((b, 1, 4, 4), -0.25, 0.25, dev, generator)
                field = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=False).exp()
                out = torch.where(bias_mask, (out * field).clamp_(0.0, 1.0), out)
        if cfg.window_p > 0.0:
            win_mask = _rand((b, 1, 1, 1), dev, generator) < cfg.window_p
            if win_mask.any():
                level = _uniform((b, 1, 1, 1), 0.25, 0.55, dev, generator)
                contrast = _uniform(
                    (b, 1, 1, 1), math.log(cfg.contrast_min), math.log(cfg.contrast_max), dev, generator
                ).exp()
                shift = _uniform((b, 1, 1, 1), -0.08, 0.15, dev, generator)
                out = torch.where(win_mask, (level + contrast * (out - level) + shift).clamp_(0.0, 1.0), out)
        if cfg.bezier_p > 0.0:
            bez_mask = _rand((b, 1, 1, 1), dev, generator) < cfg.bezier_p
            if bez_mask.any():
                t = _uniform((b, 1, 1, 1), 0.2, 0.8, dev, generator)
                out = torch.where(bez_mask, (2.0 * t * out * (1.0 - out) + out * out).clamp_(0.0, 1.0), out)
        if cfg.gin_p > 0.0:
            gin_flags = (_rand((b,), dev, generator) < cfg.gin_p).tolist()
            if any(gin_flags):
                alphas = _uniform((b,), 0.25, 0.75, dev, generator).tolist()
                gray_all = out.mean(dim=1, keepdim=True)
                for k, active in enumerate(gin_flags):
                    if not active:
                        continue
                    gk = gray_all[k : k + 1]
                    w1 = torch.randn((2, 1, 3, 3), device=dev, dtype=torch.float32, generator=generator)
                    w2 = torch.randn((1, 2, 3, 3), device=dev, dtype=torch.float32, generator=generator)
                    y = F.conv2d(F.leaky_relu(F.conv2d(gk, w1, padding=1), 0.2), w2, padding=1)
                    gm = gk.mean()
                    gs = gk.std(unbiased=False).clamp_min(1e-4)
                    ym = y.mean()
                    ys = y.std(unbiased=False).clamp_min(1e-4)
                    sign = -1.0 if ((gk - gm) * (y - ym)).mean().item() < 0.0 else 1.0
                    yn = sign * (y - ym) / ys * gs + gm
                    delta = float(alphas[k]) * (yn - gk)
                    out[k : k + 1] = (out[k : k + 1] + delta).clamp_(0.0, 1.0)
        if cfg.gaussian_blur:
            u_filt = _rand((b, 1, 1, 1), dev, generator)
            blur_mask = u_filt < 0.20
            sharp_mask = (u_filt >= 0.20) & (u_filt < 0.30)
            if blur_mask.any() or sharp_mask.any():
                kernel = _cached_blur_5x5(dev).expand(c, 1, 5, 5)
                blurred = F.conv2d(out, kernel, padding=2, groups=c)
                out = torch.where(blur_mask, blurred, out)
                out = torch.where(sharp_mask, (out + 0.4 * (out - blurred)).clamp_(0.0, 1.0), out)
        if cfg.gaussian_noise or cfg.poisson_noise:
            u_noise = _rand((b, 1, 1, 1), dev, generator)
            if cfg.gaussian_noise:
                g_mask = u_noise < 0.25
                if g_mask.any():
                    sigma = _uniform((b, 1, 1, 1), 0.003, 0.025, dev, generator)
                    noise = torch.randn((b, 1, h, w), device=dev, dtype=torch.float32, generator=generator) * sigma
                    out = torch.where(g_mask, (out + noise).clamp_(0.0, 1.0), out)
            if cfg.poisson_noise:
                p_mask = (u_noise >= 0.25) & (u_noise < 0.35)
                if p_mask.any():
                    scale = _uniform((b, 1, 1, 1), 128.0, 512.0, dev, generator)
                    gray = out.mean(dim=1, keepdim=True)
                    noisy = torch.poisson((gray * scale).clamp_min(0.0), generator=generator) / scale
                    out = torch.where(p_mask, (out + (noisy - gray)).clamp_(0.0, 1.0), out)
    return out.clamp(0.0, 1.0).to(x.dtype)


@torch.no_grad()
def apply_fov_pad_batch(
    batch: dict,
    p: float,
    scale_min: float = 0.45,
    scale_max: float = 0.85,
    generator: torch.Generator | None = None,
) -> dict:
    if p <= 0.0:
        return batch
    img = batch["img"]
    b, _, h, w = img.shape
    if b == 0:
        return batch
    dev = img.device
    flags = (_rand((b,), dev, generator) < p).tolist()
    if not any(flags):
        return batch
    scales = _uniform((b,), math.log(scale_min), math.log(scale_max), dev, generator).exp().tolist()
    r_oy = _rand((b,), dev, generator).tolist()
    r_ox = _rand((b,), dev, generator).tolist()
    bgs = _uniform((b,), 0.0, 0.15, dev, generator).tolist()
    out_img = img.clone()
    out_boxes = batch["bboxes"].clone()
    batch_idx = batch["batch_idx"].reshape(-1)
    has_boxes = out_boxes.numel() > 0
    for k, active in enumerate(flags):
        if not active:
            continue
        s = scales[k]
        nh = min(h, max(32, int(round(h * s))))
        nw = min(w, max(32, int(round(w * s))))
        if nh == h and nw == w:
            continue
        oy = int(r_oy[k] * (h - nh + 1))
        ox = int(r_ox[k] * (w - nw + 1))
        resized = F.interpolate(img[k : k + 1].float(), size=(nh, nw), mode="bilinear", align_corners=False)[0]
        canvas = torch.full_like(out_img[k], float(bgs[k]))
        canvas[:, oy : oy + nh, ox : ox + nw] = resized.to(out_img.dtype)
        out_img[k] = canvas
        if has_boxes:
            mask = batch_idx == k
            if mask.any():
                sx = nw / float(w)
                sy = nh / float(h)
                out_boxes[mask, 0] = out_boxes[mask, 0] * sx + ox / float(w)
                out_boxes[mask, 1] = out_boxes[mask, 1] * sy + oy / float(h)
                out_boxes[mask, 2] = out_boxes[mask, 2] * sx
                out_boxes[mask, 3] = out_boxes[mask, 3] * sy
    return {**batch, "img": out_img, "bboxes": out_boxes}


@torch.no_grad()
def apply_d4_batch(batch: dict, p: float, generator: torch.Generator | None = None) -> dict:
    if p <= 0.0:
        return batch
    img = batch["img"]
    b, _, h, w = img.shape
    if b == 0:
        return batch
    dev = img.device
    flags = (_rand((b,), dev, generator) < p).tolist()
    if not any(flags):
        return batch
    ks = torch.randint(0, 4 if h == w else 2, (b,), device=dev, generator=generator).tolist()
    if h != w:
        ks = [k * 2 for k in ks]
    vflips = (_rand((b,), dev, generator) < 0.5).tolist()
    out_img = img.clone()
    out_boxes = batch["bboxes"].clone()
    batch_idx = batch["batch_idx"].reshape(-1)
    has_boxes = out_boxes.numel() > 0
    for idx, active in enumerate(flags):
        if not active:
            continue
        k = int(ks[idx])
        vf = bool(vflips[idx])
        if k == 0 and not vf:
            continue
        tile = out_img[idx]
        if k:
            tile = torch.rot90(tile, k, dims=(1, 2))
        if vf:
            tile = torch.flip(tile, dims=(1,))
        out_img[idx] = tile.contiguous()
        if has_boxes:
            mask = batch_idx == idx
            if mask.any():
                cx = out_boxes[mask, 0]
                cy = out_boxes[mask, 1]
                bw = out_boxes[mask, 2]
                bh = out_boxes[mask, 3]
                for _ in range(k):
                    cx, cy, bw, bh = cy, 1.0 - cx, bh, bw
                if vf:
                    cy = 1.0 - cy
                out_boxes[mask, 0] = cx
                out_boxes[mask, 1] = cy
                out_boxes[mask, 2] = bw
                out_boxes[mask, 3] = bh
    return {**batch, "img": out_img, "bboxes": out_boxes}
