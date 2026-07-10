# Ultralytics YOLO 🚀, AGPL-3.0 license
# EMA: Efficient Multi-scale Attention (Ouyang et al., ICASSP 2023)
# FeatureFusion: Cross-scale feature fusion (Qi et al., IEEE GRSL 2024)

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv

__all__ = ("EMA", "FeatureFusion")


class EMA(nn.Module):
    """Efficient Multi-scale Attention with grouped coordinate and local branches.

    Processes features in per-group fashion: each channel group learns
    independent attention weights via direction-aware encoding (1x1 conv)
    and local spatial features (3x3 conv), then fuses them through
    cross-spatial matrix multiplication.

    Reference:
        Ouyang et al., "Efficient Multi-scale Attention Module with
        Cross-Spatial Learning," ICASSP 2023.

    Args:
        c1 (int): Input channels.
        groups (int): Desired number of channel groups. Falls back to
            gcd(c1, groups) when channels are not divisible. Default 8.
    """

    def __init__(self, c1, groups=8):
        super().__init__()
        self.groups = max(1, math.gcd(c1, groups))
        c_group = c1 // self.groups
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.gn = nn.GroupNorm(c_group, c_group)
        self.conv1x1 = nn.Conv2d(c_group, c_group, 1, 1, 0)
        self.conv3x3 = nn.Conv2d(c_group, c_group, 3, 1, 1)

    def forward(self, x):
        """Apply grouped cross-spatial reweighting. Input and output shapes match."""
        b, c, h, w = x.shape
        group_x = x.reshape(b * self.groups, c // self.groups, h, w)
        x_h = group_x.mean(dim=3, keepdim=True)
        x_w = group_x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat((x_h, x_w), dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(
            group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid()
        )
        x2 = self.conv3x3(group_x)

        x11 = self.softmax(
            self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1)
        )
        x12 = x2.reshape(b * self.groups, c // self.groups, -1)
        x21 = self.softmax(
            self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1)
        )
        x22 = x1.reshape(b * self.groups, c // self.groups, -1)
        weights = (
            torch.matmul(x11, x12) + torch.matmul(x21, x22)
        ).reshape(b * self.groups, 1, h, w)
        return (group_x * weights.sigmoid()).reshape(b, c, h, w)


class FeatureFusion(nn.Module):
    """Cross-scale feature fusion — fuses a high-level semantic feature
    with an adjacent low-level texture feature (paper Fig.6).

    Projects both inputs to a common channel count, upsamples the
    low-level feature to match spatial size, concatenates, and fuses
    with a 3x3 convolution.

    Reference:
        Qi et al., "MSFE-YOLO: An Improved YOLOv8 Network for Object
        Detection on Drone View," IEEE GRSL, 2024.

    Args:
        c_high (int): Channels of the high-level (semantic) feature.
        c_low (int): Channels of the low-level (texture) feature.
        c_out (int): Output channels.
        mode (str): Fusion mode. Only "concat" is supported.
    """

    def __init__(self, c_high, c_low, c_out, mode="concat"):
        super().__init__()
        if mode != "concat":
            raise ValueError(
                f"FeatureFusion only supports mode='concat', got {mode!r}."
            )
        self.mode = mode
        self.high_proj = Conv(c_high, c_out, 1, 1)
        self.low_proj = Conv(c_low, c_out, 1, 1)
        self.fuse = Conv(2 * c_out, c_out, 3, 1)

    def forward(self, x):
        """Fuse high and low features from a (high, low) tuple."""
        high, low = x
        high = self.high_proj(high)
        low = self.low_proj(low)
        if low.shape[2:] != high.shape[2:]:
            low = F.interpolate(
                low, size=high.shape[2:], mode="nearest"
            )
        return self.fuse(torch.cat((high, low), 1))
