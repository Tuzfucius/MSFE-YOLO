# Ultralytics YOLO 🚀, AGPL-3.0 license

"""Feature fusion modules for MSFE-YOLO ablation models."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv

__all__ = ("FeatureFusion",)


class FeatureFusion(nn.Module):
    """Fuse a high-level semantic feature with an adjacent low-level texture feature."""

    def __init__(self, c_high, c_low, c_out, mode="concat"):
        """Initialize channel projection and concat-conv fusion."""
        super().__init__()
        if mode != "concat":
            raise ValueError(f"FeatureFusion only supports mode='concat', got {mode!r}.")
        self.mode = mode
        self.high_proj = Conv(c_high, c_out, 1, 1)
        self.low_proj = Conv(c_low, c_out, 1, 1)
        self.fuse = Conv(2 * c_out, c_out, 3, 1)

    def forward(self, x):
        """Resize the low-level feature to the high-level feature size and fuse both branches."""
        high, low = x
        high = self.high_proj(high)
        low = self.low_proj(low)
        if low.shape[2:] != high.shape[2:]:
            low = F.interpolate(low, size=high.shape[2:], mode="nearest")
        return self.fuse(torch.cat((high, low), 1))
