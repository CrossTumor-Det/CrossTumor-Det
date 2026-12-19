# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""CrossTumor-Det architectural modules for Space-to-Depth Feature Fusion (SDFF).

Includes SPDConv (lossless 2x space-to-depth downsampling) and SDFFResidual
(gated multi-scale depthwise residual fusion on P3), retained at inference.
OmniKernel / CSPOmniKernel multi-scale blocks are also provided for configs/crosstumor_det.yaml.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .conv import Conv, DWConv, autopad

__all__ = ("SPDConv", "FGM", "OmniKernel", "CSPOmniKernel", "ImageBlend", "MRIStem", "IBNConv", "SDFFResidual")


class SPDConv(nn.Module):
    """Space-to-depth convolution.

    Rearranges each non-overlapping 2x2 spatial block into the channel dimension
    (C -> 4C, HxW -> H/2 x W/2) without information loss, then projects to the
    requested number of output channels with a 3x3 convolution.

    Args:
        inc: Input channels.
        ouc: Output channels.
        dimension: Kept for YAML compatibility.
    """

    def __init__(self, inc: int, ouc: int, dimension: int = 1):
        super().__init__()
        self.d = dimension
        self.conv = Conv(inc * 4, ouc, k=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply space-to-depth reordering followed by a 3x3 convolution."""
        x = torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1)
        return self.conv(x)


class FGM(nn.Module):
    """Frequency-based global modulation used inside :class:`OmniKernel`."""

    def __init__(self, dim: int):
        super().__init__()
        self.dwconv1 = nn.Conv2d(dim, dim, 1, 1, groups=1)
        self.dwconv2 = nn.Conv2d(dim, dim, 1, 1, groups=1)
        self.alpha = nn.Parameter(torch.zeros(dim, 1, 1))
        self.beta = nn.Parameter(torch.ones(dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Modulate features with a frequency-domain global term and a residual."""
        x1 = self.dwconv1(x)
        x2 = self.dwconv2(x)
        # cuFFT in half precision requires power-of-two sizes; compute in float32.
        x2_fft = torch.fft.fft2(x2.float(), norm="backward")
        out = torch.abs(torch.fft.ifft2(x1.float() * x2_fft, dim=(-2, -1), norm="backward")).to(x.dtype)
        return out * self.alpha.to(out.dtype) + x * self.beta.to(out.dtype)


class OmniKernel(nn.Module):
    """Multi-scale depth-wise convolution block (MSConv in the paper).

    Parallel depth-wise branches use kernel sizes 1x1, 1xK, Kx1 and KxK
    (K = 31), covering receptive fields from 1x1 to large, followed by
    spatial and frequency channel attention and a residual sum.
    """

    def __init__(self, dim: int):
        super().__init__()
        ker, pad = 31, 15
        self.in_conv = nn.Sequential(nn.Conv2d(dim, dim, 1), nn.GELU())
        self.out_conv = nn.Conv2d(dim, dim, 1)
        self.dw_13 = nn.Conv2d(dim, dim, (1, ker), 1, (0, pad), groups=dim)
        self.dw_31 = nn.Conv2d(dim, dim, (ker, 1), 1, (pad, 0), groups=dim)
        self.dw_33 = nn.Conv2d(dim, dim, ker, 1, pad, groups=dim)
        self.dw_11 = nn.Conv2d(dim, dim, 1, 1, 0, groups=dim)
        self.act = nn.ReLU()
        self.conv = nn.Conv2d(dim, dim, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fac_conv = nn.Conv2d(dim, dim, 1)
        self.fac_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fgm = FGM(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply multi-scale depth-wise aggregation with dual channel attention."""
        out = self.in_conv(x)
        # frequency channel attention (FFT in float32: cuFFT in half requires power-of-two sizes)
        x_att = self.fac_conv(self.fac_pool(out))
        x_fft = torch.fft.fft2(out.float(), norm="backward")
        x_fca = torch.abs(torch.fft.ifft2(x_att.float() * x_fft, dim=(-2, -1), norm="backward")).to(out.dtype)
        # spatial channel attention
        x_sca = self.fgm(self.conv(self.pool(x_fca)) * x_fca)
        out = x + self.dw_13(out) + self.dw_31(out) + self.dw_33(out) + self.dw_11(out) + x_sca
        return self.out_conv(self.act(out))


class CSPOmniKernel(nn.Module):
    """CSP-wrapped :class:`OmniKernel`.

    Applies the multi-scale block to a fraction ``e`` of the channels and keeps
    the remainder as an identity branch, then fuses both with a 1x1 projection.

    Args:
        dim: Input/output channels.
        e: Fraction of channels processed by the multi-scale branch.
    """

    def __init__(self, dim: int, e: float = 0.25):
        super().__init__()
        self.e = e
        self.cv1 = Conv(dim, dim, 1)
        self.cv2 = Conv(dim, dim, 1)
        self.m = OmniKernel(int(dim * e))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Split channels, refine one branch, then concatenate and project."""
        out = self.cv1(x)
        n = out.shape[1]
        branch, identity = torch.split(out, [int(n * self.e), n - int(n * self.e)], dim=1)
        return self.cv2(torch.cat((self.m(branch), identity), 1))


class ImageBlend(nn.Module):
    def __init__(self, eps: float = 0.03):
        super().__init__()
        self.eps2 = float(eps) ** 2
        self.logit = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        var, mean = torch.var_mean(xf, dim=(-2, -1), unbiased=False, keepdim=True)
        normed = (0.5 + (xf - mean) * torch.rsqrt(var + self.eps2) / 6.0).clamp(0.0, 1.0)
        return torch.lerp(xf, normed, self.logit.float().sigmoid()).to(x.dtype)


class MRIStem(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 2):
        super().__init__()
        self.proj = Conv(c1, c2, k, s)
        self.norm = ImageBlend()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(x))


class IBNConv(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 2, p=None):
        super().__init__()
        if c2 < 2:
            raise ValueError("IBNConv requires at least 2 output channels")
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), bias=False)
        self.in_channels = c2 // 2
        self.bn_channels = c2 - self.in_channels
        self.inorm = nn.InstanceNorm2d(self.in_channels, affine=True)
        self.bnorm = nn.BatchNorm2d(self.bn_channels)
        self.act = Conv.default_act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        yi, yb = torch.split(y, (self.in_channels, self.bn_channels), dim=1)
        return self.act(torch.cat((self.inorm(yi), self.bnorm(yb)), dim=1))


class SDFFResidual(nn.Module):
    def __init__(self, c_main: int, c_spd: int, h: int = 48):
        super().__init__()
        if h % 3 != 0 or h < 3:
            raise ValueError("SDFFResidual hidden width h must be a positive multiple of 3")
        g = h // 3
        self.reduce = Conv(c_main + c_spd, h, 1)
        self.dw3 = DWConv(g, g, 3)
        self.dw5 = DWConv(g, g, 5)
        self.dw7 = DWConv(g, g, 7)
        self.proj = Conv(h, c_main, 1, act=False)
        nn.init.constant_(self.proj.bn.weight, 0.05)
        nn.init.zeros_(self.proj.bn.bias)

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        p, d = inputs
        x = self.reduce(torch.cat((p, d), dim=1))
        a, b, c = torch.chunk(x, 3, dim=1)
        return p + self.proj(torch.cat((self.dw3(a), self.dw5(b), self.dw7(c)), dim=1))
