"""Luminance-frequency decomposition in a fixed YCbCr space."""

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Full-range ITU-R BT.601 (JPEG) conversion, with Cb/Cr offset by 0.5.
RGB_TO_YCBCR = torch.tensor([
    [0.299, 0.587, 0.114],
    [-0.168736, -0.331264, 0.5],
    [0.5, -0.418688, -0.081312],
])
YCBCR_TO_RGB = torch.tensor([
    [1.0, 0.0, 1.402],
    [1.0, -0.344136, -0.714136],
    [1.0, 1.772, 0.0],
])
CHROMA_OFFSET = torch.tensor([0.0, 0.5, 0.5])


def rgb_to_ycbcr(rgb: torch.Tensor) -> torch.Tensor:
    m = RGB_TO_YCBCR.to(rgb)
    return torch.einsum('ij,bjhw->bihw', m, rgb) + CHROMA_OFFSET.to(rgb).view(1, 3, 1, 1)


def ycbcr_to_rgb(ycbcr: torch.Tensor) -> torch.Tensor:
    m = YCBCR_TO_RGB.to(ycbcr)
    return torch.einsum('ij,bjhw->bihw', m, ycbcr - CHROMA_OFFSET.to(ycbcr).view(1, 3, 1, 1))


def gaussian_kernel_1d(sigma: float) -> torch.Tensor:
    radius = int(math.ceil(3 * sigma))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


class FrequencyDecomposition(nn.Module):
    """Split Y into Laplacian frequency bands, correct each band, and recombine.

    Y is decomposed with fixed Gaussian blurs of increasing width into
    ``num_bands`` bands that sum exactly to Y (fine detail -> coarse illumination).
    Each band has its own learnable filter; a spatial weighting network (SW-Net)
    mixes them per pixel, and a band reconstruction network (BR-Net) predicts
    bounded corrections for Y, Cb and Cr. The colour transform is fixed, so the
    luminance/chrominance separation holds after training.
    """

    def __init__(self, num_bands: int = 3, alpha_y: float = 0.3, alpha_c: float = 0.15):
        super().__init__()
        if num_bands < 2:
            raise ValueError("num_bands must be at least 2")
        self.num_bands = num_bands
        self.alpha_y = alpha_y
        self.alpha_c = alpha_c

        # sigma = 2, 8, 32, ... : band k holds structure between consecutive scales
        self.sigmas = [2.0 * 4 ** k for k in range(num_bands - 1)]
        for i, sigma in enumerate(self.sigmas):
            self.register_buffer(f'gauss_{i}', gaussian_kernel_1d(sigma), persistent=False)

        self.band_filters = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 16, 7, 1, 3, bias=False),
                nn.GroupNorm(4, 16),
                nn.GELU(),
                nn.Conv2d(16, 1, 5, 1, 2),
                nn.Tanh(),
            )
            for _ in range(num_bands)
        ])

        self.spatial_weight_net = nn.Sequential(
            nn.Conv2d(3, 16, 5, 1, 2, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, num_bands, 3, 1, 1),
            nn.Softmax(dim=1),
        )

        self.band_processor = nn.Sequential(
            nn.Conv2d(num_bands + 2, 32, 3, 1, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 16, 3, 1, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 3, 3, 1, 1),
            nn.Tanh(),
        )

    def blur(self, y: torch.Tensor, index: int) -> torch.Tensor:
        k = getattr(self, f'gauss_{index}')
        r = k.numel() // 2
        # reflect padding needs pad < size; fall back to replicate for tiny inputs
        mode = 'reflect' if min(y.shape[-2:]) > r else 'replicate'
        y = F.conv2d(F.pad(y, (r, r, 0, 0), mode=mode), k.view(1, 1, 1, -1))
        return F.conv2d(F.pad(y, (0, 0, r, r), mode=mode), k.view(1, 1, -1, 1))

    def split_bands(self, y: torch.Tensor) -> List[torch.Tensor]:
        """Laplacian bands [high, ..., low] with sum(bands) == y."""
        bands, previous = [], y
        for i in range(len(self.sigmas)):
            blurred = self.blur(y, i)
            bands.append(previous - blurred)
            previous = blurred
        bands.append(previous)
        return bands

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x: RGB in [0, 1], shape (B, 3, H, W)

        Returns:
            (corrected RGB in [0, 1], per-pixel band weights, weighted band responses)
        """
        ycbcr = rgb_to_ycbcr(x)
        y, cb, cr = ycbcr[:, 0:1], ycbcr[:, 1:2], ycbcr[:, 2:3]

        weights = self.spatial_weight_net(x)
        responses = [
            self.band_filters[i](band) * weights[:, i:i + 1]
            for i, band in enumerate(self.split_bands(y))
        ]

        delta = self.band_processor(torch.cat(responses + [cb, cr], dim=1))
        corrected = torch.cat([
            y + self.alpha_y * delta[:, 0:1],
            cb + self.alpha_c * delta[:, 1:2],
            cr + self.alpha_c * delta[:, 2:3],
        ], dim=1)

        out = ycbcr_to_rgb(corrected.clamp(0.0, 1.0)).clamp(0.0, 1.0)
        return out, weights, responses
