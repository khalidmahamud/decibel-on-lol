"""Differentiable distribution alignment for the illumination (base) layer.

A small network predicts the *target* luminance distribution of the enhanced
image. The input base layer is then mapped by histogram specification,

    T(v) = F_target^{-1}(F_input(v)),

which is monotone by construction. F_input is measured from the image itself;
only F_target is predicted, so the prediction can be supervised directly with
the ground-truth histogram.

Both CDFs are piecewise linear over ``num_bins`` uniform bins on [0, 1].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def histogram(values: torch.Tensor, num_bins: int) -> torch.Tensor:
    """Normalised histograms of (B, 1, H, W) values in [0, 1] -> (B, num_bins).

    Uses linear (triangular) binning so a value contributes to its two nearest
    bin centres; gradients are not needed w.r.t. the values.
    """
    b = values.shape[0]
    v = values.detach().clamp(0, 1).reshape(b, -1) * num_bins - 0.5
    lo = v.floor().clamp(0, num_bins - 1)
    frac = (v - lo).clamp(0, 1)
    hi = (lo + 1).clamp(max=num_bins - 1)
    hist = torch.zeros(b, num_bins, device=values.device, dtype=values.dtype)
    hist.scatter_add_(1, lo.long(), 1 - frac)
    hist.scatter_add_(1, hi.long(), frac)
    return hist / hist.sum(dim=1, keepdim=True)


def cdf_knots(masses: torch.Tensor) -> torch.Tensor:
    """(B, K) bin masses -> (B, K+1) CDF values at the bin edges, from 0 to 1."""
    c = torch.cumsum(masses, dim=1)
    c = c / c[:, -1:]
    return torch.cat([torch.zeros_like(c[:, :1]), c], dim=1)


def apply_cdf(values: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    """Evaluate piecewise-linear CDFs at ``values`` (B, 1, H, W) -> quantiles in [0, 1]."""
    b = values.shape[0]
    k = knots.shape[1] - 1
    v = values.clamp(0, 1).reshape(b, -1) * k
    j = v.floor().clamp(0, k - 1)
    t = v - j
    j = j.long()
    lo = torch.gather(knots, 1, j)
    hi = torch.gather(knots, 1, j + 1)
    return (lo + t * (hi - lo)).reshape(values.shape)


def apply_quantile(u: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    """Evaluate the inverse of piecewise-linear CDFs at quantiles ``u`` -> values in [0, 1]."""
    b = u.shape[0]
    k = knots.shape[1] - 1
    flat = u.clamp(0, 1).reshape(b, -1)
    j = (torch.searchsorted(knots.detach().contiguous(), flat.detach().contiguous(), right=True) - 1).clamp(0, k - 1)
    lo = torch.gather(knots, 1, j)
    hi = torch.gather(knots, 1, j + 1)
    t = ((flat - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)
    return ((j.to(u.dtype) + t) / k).reshape(u.shape)


class DistributionPredictor(nn.Module):
    """Predict, from global image statistics, the target luminance distribution
    and a global chroma transform (2x2 matrix + offset on Cb/Cr)."""

    def __init__(self, num_bins: int = 64, width: int = 32, size: int = 128):
        super().__init__()
        self.num_bins = num_bins
        self.size = size

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, 2, 1, bias=False),
                nn.GroupNorm(4, cout),
                nn.GELU(),
            )

        self.features = nn.Sequential(
            block(4, width // 2), block(width // 2, width),
            block(width, 2 * width), block(2 * width, 2 * width),
        )
        self.head = nn.Sequential(
            nn.Linear(4 * width + num_bins, 128),
            nn.GELU(),
            nn.Linear(128, num_bins + 6),
        )
        # start the chroma transform at the identity
        nn.init.zeros_(self.head[-1].weight[num_bins:])
        nn.init.zeros_(self.head[-1].bias[num_bins:])

    def forward(self, rgb: torch.Tensor, base: torch.Tensor, input_hist: torch.Tensor):
        """Returns (target bin masses (B, K), strictly positive and summing to 1,
        chroma matrix (B, 2, 2), chroma offset (B, 2))."""
        x = torch.cat([rgb, base], dim=1)
        x = F.interpolate(x, size=(self.size, self.size), mode='bilinear', align_corners=False)
        f = self.features(x)
        g = torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3)), input_hist], dim=1)
        out = self.head(g)
        k = self.num_bins
        masses = F.softplus(out[:, :k]) + 1e-3
        masses = masses / masses.sum(dim=1, keepdim=True)
        eye = torch.eye(2, device=out.device, dtype=out.dtype)
        matrix = eye + 0.5 * torch.tanh(out[:, k:k + 4]).view(-1, 2, 2)
        offset = 0.1 * torch.tanh(out[:, k + 4:k + 6])
        return masses, matrix, offset


def specify(base: torch.Tensor, target_masses: torch.Tensor) -> torch.Tensor:
    """Histogram-specify ``base`` (B, 1, H, W) towards ``target_masses`` (B, K)."""
    k = target_masses.shape[1]
    input_knots = cdf_knots(histogram(base, k) + 1e-6)
    return apply_quantile(apply_cdf(base, input_knots), cdf_knots(target_masses))
