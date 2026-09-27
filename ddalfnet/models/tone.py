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

    def __init__(self, num_bins: int = 64, width: int = 32, size: int = 128, tiled: bool = False,
                 keep_aspect: bool = False, extra_blocks: int = 0):
        super().__init__()
        self.num_bins = num_bins
        self.size = size
        # keep_aspect: resize so the short side is ``size`` instead of squashing to size x size
        self.keep_aspect = keep_aspect

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, 2, 1, bias=False),
                nn.GroupNorm(4, cout),
                nn.GELU(),
            )

        self.features = nn.Sequential(
            block(4, width // 2), block(width // 2, width),
            block(width, 2 * width), block(2 * width, 2 * width),
            *[block(2 * width, 2 * width) for _ in range(extra_blocks)],
        )
        self.head = nn.Sequential(
            nn.Linear(4 * width + num_bins, 128),
            nn.GELU(),
            nn.Linear(128, num_bins + 6),
        )
        # start the chroma transform at the identity
        nn.init.zeros_(self.head[-1].weight[num_bins:])
        nn.init.zeros_(self.head[-1].bias[num_bins:])
        # per-tile target distributions (only for tiled models):
        # [tile features, tile histogram, global features] -> K masses, shared over tiles
        self.tile_head = nn.Sequential(
            nn.Linear(2 * width + num_bins + 4 * width, 128),
            nn.GELU(),
            nn.Linear(128, num_bins),
        ) if tiled else None

    def forward(self, rgb: torch.Tensor, base: torch.Tensor, input_hist: torch.Tensor,
                tile_hist: torch.Tensor = None, grid=None):
        """Returns (target bin masses, strictly positive and summing to 1 --
        (B, K), or (B, gh*gw, K) when ``grid`` and ``tile_hist`` are given --
        chroma matrix (B, 2, 2), chroma offset (B, 2))."""
        x = torch.cat([rgb, base], dim=1)
        if self.keep_aspect:
            h, w = x.shape[-2:]
            size = (self.size, max(1, round(self.size * w / h))) if h <= w else (max(1, round(self.size * h / w)), self.size)
        else:
            size = (self.size, self.size)
        x = F.interpolate(x, size=size, mode='bilinear', align_corners=False)
        f = self.features(x)
        pooled = torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)
        out = self.head(torch.cat([pooled, input_hist], dim=1))
        k = self.num_bins
        if grid is None:
            logits = out[:, :k]
        else:
            tile_feats = F.adaptive_avg_pool2d(f, grid).flatten(2).transpose(1, 2)   # (B, T, 2w)
            ctx = pooled[:, None, :].expand(-1, tile_feats.shape[1], -1)
            logits = self.tile_head(torch.cat([tile_feats, tile_hist, ctx], dim=-1))  # (B, T, K)
        masses = F.softplus(logits) + 1e-3
        masses = masses / masses.sum(dim=-1, keepdim=True)
        eye = torch.eye(2, device=out.device, dtype=out.dtype)
        matrix = eye + 0.5 * torch.tanh(out[:, k:k + 4]).view(-1, 2, 2)
        offset = 0.1 * torch.tanh(out[:, k + 4:k + 6])
        return masses, matrix, offset


def specify(base: torch.Tensor, target_masses: torch.Tensor) -> torch.Tensor:
    """Histogram-specify ``base`` (B, 1, H, W) towards ``target_masses`` (B, K)."""
    k = target_masses.shape[1]
    input_knots = cdf_knots(histogram(base, k) + 1e-6)
    return apply_quantile(apply_cdf(base, input_knots), cdf_knots(target_masses))


# ---------------------------------------------------------------------------
# Local (tiled) distribution alignment
# ---------------------------------------------------------------------------

def grid_shape(h: int, w: int, tile_size: int):
    """Number of tile rows/columns so that tiles are about ``tile_size`` pixels."""
    return max(1, round(h / tile_size)), max(1, round(w / tile_size))


def tile_histograms(values: torch.Tensor, gh: int, gw: int, num_bins: int) -> torch.Tensor:
    """Normalised histograms of each of the gh x gw tiles of (B, 1, H, W) values -> (B, gh*gw, K)."""
    b, _, h, w = values.shape
    v = values.detach().clamp(0, 1).reshape(b, -1) * num_bins - 0.5
    lo = v.floor().clamp(0, num_bins - 1)
    frac = (v - lo).clamp(0, 1)
    hi = (lo + 1).clamp(max=num_bins - 1)
    ty = torch.arange(h, device=values.device) * gh // h
    tx = torch.arange(w, device=values.device) * gw // w
    offset = ((ty[:, None] * gw + tx[None, :]).reshape(1, -1) * num_bins).expand(b, -1)
    hist = torch.zeros(b, gh * gw * num_bins, device=values.device, dtype=values.dtype)
    hist.scatter_add_(1, lo.long() + offset, 1 - frac)
    hist.scatter_add_(1, hi.long() + offset, frac)
    hist = hist.view(b, gh * gw, num_bins)
    return hist / hist.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def interpolation_weights(h: int, w: int, gh: int, gw: int, device, dtype) -> torch.Tensor:
    """Bilinear weights of each pixel on the tile centres, as in CLAHE -> (gh*gw, H, W)."""
    def axis(n, g):
        u = ((torch.arange(n, device=device, dtype=dtype) + 0.5) * g / n - 0.5).clamp(0, g - 1)
        i0 = u.floor().long()
        i1 = (i0 + 1).clamp(max=g - 1)
        f = u - i0.to(dtype)
        weights = torch.zeros(g, n, device=device, dtype=dtype)
        idx = torch.arange(n, device=device)
        weights.index_put_((i0, idx), 1 - f, accumulate=True)
        weights.index_put_((i1, idx), f, accumulate=True)
        return weights
    wy, wx = axis(h, gh), axis(w, gw)
    return (wy[:, None, :, None] * wx[None, :, None, :]).reshape(gh * gw, h, w)


def local_specify(base: torch.Tensor, target_masses: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """Histogram-specify each tile of ``base`` (B, 1, H, W) towards its target
    distribution (B, gh*gw, K) and blend the tile mappings bilinearly.

    Each tile mapping is monotone and the blend weights are non-negative, so the
    result is monotone in the base value at every pixel.
    """
    b, _, h, w = base.shape
    t, k = gh * gw, target_masses.shape[-1]
    in_knots = cdf_knots((tile_histograms(base, gh, gw, k) + 1e-6).reshape(b * t, k))
    tgt_knots = cdf_knots(target_masses.reshape(b * t, k))
    v = base.expand(b, t, h, w).reshape(b * t, 1, h, w)
    mapped = apply_quantile(apply_cdf(v, in_knots), tgt_knots).view(b, t, h, w)
    weights = interpolation_weights(h, w, gh, gw, base.device, base.dtype)
    return (weights[None] * mapped).sum(dim=1, keepdim=True)
