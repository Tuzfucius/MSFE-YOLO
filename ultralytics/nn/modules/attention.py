# Ultralytics YOLO 🚀, AGPL-3.0 license

"""Attention modules for MSFE-YOLO ablation models."""

import math

import torch
import torch.nn as nn

__all__ = ("EMA",)


class EMA(nn.Module):
    """Efficient multiscale attention with grouped coordinate and local branches."""

    def __init__(self, c1, groups=8):
        """Initialize EMA while falling back to a valid divisor when channels do not divide groups."""
        super().__init__()
        self.groups = max(1, math.gcd(c1, groups))
        c_group = c1 // self.groups
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.gn = nn.GroupNorm(c_group, c_group)
        self.conv1x1 = nn.Conv2d(c_group, c_group, 1, 1, 0)
        self.conv3x3 = nn.Conv2d(c_group, c_group, 3, 1, 1)

    def forward(self, x):
        """Apply grouped cross-spatial reweighting without changing channels or resolution."""
        b, c, h, w = x.shape
        group_x = x.reshape(b * self.groups, c // self.groups, h, w)
        x_h = group_x.mean(dim=3, keepdim=True)
        x_w = group_x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat((x_h, x_w), dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        x2 = self.conv3x3(group_x)

        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, c // self.groups, -1)
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, c // self.groups, -1)
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * self.groups, 1, h, w)
        return (group_x * weights.sigmoid()).reshape(b, c, h, w)
