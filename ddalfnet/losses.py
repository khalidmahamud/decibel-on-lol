"""Training objective."""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models.color import rgb_to_ycbcr, ycbcr_to_rgb
from .models.tone import apply_cdf, apply_quantile, cdf_knots, histogram, tile_histograms


def gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    x = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-0.5 * (x / sigma) ** 2)
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, size, size)


def ssim(pred: torch.Tensor, target: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """Mean SSIM over RGB channels (Wang et al. 2004 constants), inputs in [0, 1]."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ch = pred.shape[1]
    w = window.to(pred).expand(ch, 1, -1, -1)
    mu_x = F.conv2d(pred, w, groups=ch)
    mu_y = F.conv2d(target, w, groups=ch)
    sxx = F.conv2d(pred * pred, w, groups=ch) - mu_x ** 2
    syy = F.conv2d(target * target, w, groups=ch) - mu_y ** 2
    sxy = F.conv2d(pred * target, w, groups=ch) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return s.mean()


def distribution_loss(pred_masses: torch.Tensor, target_base: torch.Tensor, grid=None) -> torch.Tensor:
    """1-Wasserstein distance between predicted and ground-truth base-layer
    distributions: global (B, K), or per tile (B, gh*gw, K) with ``grid``."""
    k = pred_masses.shape[-1]
    if grid is None:
        gt_knots = cdf_knots(histogram(target_base, k) + 1e-6)
        return (cdf_knots(pred_masses) - gt_knots).abs().mean()
    b, t, _ = pred_masses.shape
    gt_knots = cdf_knots((tile_histograms(target_base, *grid, k) + 1e-6).reshape(b * t, k))
    return (cdf_knots(pred_masses.reshape(b * t, k)) - gt_knots).abs().mean()


def _ridge_fit(x: torch.Tensor, y: torch.Tensor, ridge: float) -> torch.Tensor:
    """Per-image least squares y ~ [x, 1] @ W with ridge towards the identity map; x (B, N, c), y (B, N, d)."""
    X = torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)
    xtx = X.transpose(1, 2) @ X
    lam = ridge * xtx.diagonal(dim1=1, dim2=2).mean(dim=1).clamp_min(1e-8)[:, None, None]
    eye = torch.eye(X.shape[-1], device=x.device, dtype=x.dtype)
    w0 = torch.zeros(X.shape[-1], y.shape[-1], device=x.device, dtype=x.dtype)
    w0[:min(x.shape[-1], y.shape[-1]), :min(x.shape[-1], y.shape[-1])] = torch.eye(min(x.shape[-1], y.shape[-1]))
    return torch.linalg.solve(xtx + lam * eye, X.transpose(1, 2) @ y + lam * w0)


def photometric_align(pred: torch.Tensor, target: torch.Tensor, mode: str = 'affine',
                      ridge: float = 1e-3, num_bins: int = 64) -> torch.Tensor:
    """Align ``pred`` to ``target`` with a closed-form global map whose parameters receive no gradient
    (the map is still applied differentiably to ``pred``).

    affine:   per-image RGB 3x3 matrix + bias (as in PAL, Li et al. 2026).
    monotone: the model's own global form -- a monotone tone curve on Y (histogram specification of the
              prediction's Y to the target's Y) and a 2x2 matrix + offset on the chroma."""
    b = pred.shape[0]
    if mode == 'affine':
        x = pred.reshape(b, 3, -1).transpose(1, 2)
        w = _ridge_fit(x.detach(), target.reshape(b, 3, -1).transpose(1, 2), ridge)
        aligned = torch.cat([x, torch.ones_like(x[..., :1])], dim=-1) @ w
        return aligned.transpose(1, 2).reshape(pred.shape)
    if mode != 'monotone':
        raise ValueError("mode must be 'affine' or 'monotone'")
    p, t = rgb_to_ycbcr(pred), rgb_to_ycbcr(target)
    y = p[:, :1]
    knots_p = cdf_knots(histogram(y, num_bins) + 1e-6)
    knots_t = cdf_knots(histogram(t[:, :1], num_bins) + 1e-6)
    y_al = apply_quantile(apply_cdf(y, knots_p), knots_t)         # knots are constants; gradient w.r.t. y only
    c = (p[:, 1:] - 0.5).reshape(b, 2, -1).transpose(1, 2)
    w = _ridge_fit(c.detach(), (t[:, 1:] - 0.5).reshape(b, 2, -1).transpose(1, 2), ridge)
    c_al = (torch.cat([c, torch.ones_like(c[..., :1])], dim=-1) @ w).transpose(1, 2).reshape(b, 2, *pred.shape[-2:])
    return ycbcr_to_rgb(torch.cat([y_al, c_al + 0.5], dim=1))


class EnhancementLoss(nn.Module):
    """L1 + (1 - SSIM) + LPIPS on the output, plus supervision of the global
    parameters: the predicted distribution (always) and, when closed-form
    targets are supplied, the predicted chroma transform."""

    def __init__(self, split: nn.Module, l1: float = 1.0, ssim: float = 0.2,
                 lpips: float = 0.05, distribution: float = 1.0, chroma_params: float = 0.0,
                 dense: float = 0.0, pal: float = 0.0, pal_mode: str = 'affine', lpips_net: str = 'alex'):
        super().__init__()
        self.weights = {'l1': l1, 'ssim': ssim, 'lpips': lpips, 'distribution': distribution,
                        'chroma_params': chroma_params, 'dense': dense, 'pal': pal}
        # photometric alignment loss: L1 after a closed-form, stop-gradient global alignment to the target
        self.pal_mode = pal_mode
        self.split = split
        self.register_buffer('window', gaussian_window(), persistent=False)
        self.lpips = None
        if lpips > 0:
            import lpips as lpips_lib
            self.lpips = lpips_lib.LPIPS(net=lpips_net, verbose=False).eval()
            for p in self.lpips.parameters():
                p.requires_grad = False

    def forward(self, out: Dict[str, torch.Tensor], target: torch.Tensor,
                global_targets: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        pred = out['output']
        terms = {'l1': F.l1_loss(pred, target)}
        if self.weights['ssim'] > 0:
            terms['ssim'] = 1 - ssim(pred, target, self.window)
        if self.lpips is not None:
            terms['lpips'] = self.lpips(pred * 2 - 1, target * 2 - 1).mean()
        target_base = None
        if self.weights['distribution'] > 0:
            target_base = self.split(rgb_to_ycbcr(target)[:, :1])[-1]
            terms['distribution'] = distribution_loss(out['target_dist'], target_base, out.get('grid'))
        if self.weights['dense'] > 0 and out.get('illum_map') is not None:
            if target_base is None:
                target_base = self.split(rgb_to_ycbcr(target)[:, :1])[-1]
            log_map = out['illum_map']
            ref = F.adaptive_avg_pool2d(target_base, log_map.shape[-2:]).clamp_min(0)
            terms['dense'] = F.l1_loss(log_map, torch.log(ref + 1e-3))
        if self.weights['pal'] > 0:
            terms['pal'] = F.l1_loss(photometric_align(pred, target, self.pal_mode), target)
        if self.weights['chroma_params'] > 0 and global_targets is not None:
            terms['chroma_params'] = (F.mse_loss(out['chroma_matrix'], global_targets['chroma_matrix'])
                                      + F.mse_loss(out['chroma_offset'], global_targets['chroma_offset']))
        terms['total'] = sum(self.weights[k] * v for k, v in terms.items())
        return terms
