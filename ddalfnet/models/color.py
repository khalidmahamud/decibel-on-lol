"""Fixed colour transform and luminance-frequency decomposition."""

import math
from typing import List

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


class LaplacianSplit(nn.Module):
    """Split a single-channel image into ``num_bands`` bands that sum exactly to it.

    Returns ``[detail_1 (finest), ..., detail_{n-1}, base (coarsest)]`` using
    fixed Gaussian blurs with sigma = base_sigma * 4**k.
    """

    def __init__(self, num_bands: int = 3, base_sigma: float = 2.0):
        super().__init__()
        if num_bands < 1:
            raise ValueError("num_bands must be at least 1")
        # num_bands == 1: no split (the "base" is the luminance itself); used only as an ablation
        self.sigmas = [base_sigma * 4 ** k for k in range(num_bands - 1)]
        for i, sigma in enumerate(self.sigmas or [base_sigma]):   # blur(x, 0) is also used for smoothing
            self.register_buffer(f'gauss_{i}', gaussian_kernel_1d(sigma), persistent=False)

    def blur(self, x: torch.Tensor, index: int) -> torch.Tensor:
        k = getattr(self, f'gauss_{index}')
        r = k.numel() // 2
        # reflect padding requires pad < size; very small inputs fall back to replicate
        mode = 'reflect' if min(x.shape[-2:]) > r else 'replicate'
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode=mode), k.view(1, 1, 1, -1))
        return F.conv2d(F.pad(x, (0, 0, r, r), mode=mode), k.view(1, 1, -1, 1))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        bands, previous = [], x
        for i in range(len(self.sigmas)):
            blurred = self.blur(x, i)
            bands.append(previous - blurred)
            previous = blurred
        bands.append(previous)
        return bands
