"""Evaluation metrics, computed per image on [0, 1] RGB at native resolution.

SSIM follows Wang et al. (2004): Gaussian window (sigma 1.5), population
covariance, computed per RGB channel and averaged (skimage implementation).
"""

from typing import Dict, Optional

import numpy as np
import torch
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity


def to_numpy(img: torch.Tensor) -> np.ndarray:
    """(1, 3, H, W) or (3, H, W) tensor -> (H, W, 3) float64 array."""
    return img.detach().squeeze(0).permute(1, 2, 0).cpu().double().numpy()


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = np.mean((pred - target) ** 2)
    return float('inf') if mse == 0 else float(10 * np.log10(1.0 / mse))


def ssim(pred: np.ndarray, target: np.ndarray) -> float:
    return float(structural_similarity(
        pred, target, channel_axis=2, data_range=1.0,
        gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
    ))


def delta_e2000(pred: np.ndarray, target: np.ndarray) -> float:
    return float(deltaE_ciede2000(rgb2lab(pred), rgb2lab(target)).mean())


def gt_mean_scale(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """GT-mean protocol (as in KinD/LLFlow/Retinexformer): scale the output so
    its mean grayscale intensity matches the ground truth's."""
    w = np.array([0.299, 0.587, 0.114])
    ratio = (target @ w).mean() / max((pred @ w).mean(), 1e-8)
    return np.clip(pred * ratio, 0, 1)


def paired_metrics(pred: torch.Tensor, target: torch.Tensor, lpips_fn: Optional[torch.nn.Module] = None) -> Dict[str, float]:
    p, t = to_numpy(pred.clamp(0, 1)), to_numpy(target)
    p_gt = gt_mean_scale(p, t)
    m = {
        'psnr': psnr(p, t),
        'ssim': ssim(p, t),
        'delta_e2000': delta_e2000(p, t),
        'psnr_gtmean': psnr(p_gt, t),
        'ssim_gtmean': ssim(p_gt, t),
    }
    if lpips_fn is not None:
        with torch.no_grad():
            m['lpips'] = float(lpips_fn(pred.clamp(0, 1) * 2 - 1, target.to(pred) * 2 - 1).mean())
    return m
