"""How much does the predicted target distribution tell about the error of the output, before the output is seen?

Per checkpoint and test image: the error of the predicted distribution, the 1-Wasserstein distance between its CDF and
that of the reference target (the quantity L_dist minimises), the signed error of its mean (predicted minus reference
illumination level), and the automatic PSNR, the PSNR with the reference targets supplied, and the brightness error of
the output (log mean luminance, output minus reference). Reports Spearman correlations over images, pooled per model.

    python audit/inspect_distribution.py --sets lolv1=<low>:<high>:<ckpt>,<ckpt> ... --output audit/inspect_distribution.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from evaluate import load_model  # noqa: E402
from ddalfnet.data import load_rgb, to_tensor  # noqa: E402
from ddalfnet.data.datasets import list_images, pair_key  # noqa: E402
from ddalfnet.models.tone import cdf_knots  # noqa: E402


def psnr(a, b):
    return float(-10 * torch.log10(((a.clamp(0, 1) - b) ** 2).mean()))


def log_lum(img):
    return float(torch.log((0.299 * img[:, 0] + 0.587 * img[:, 1] + 0.114 * img[:, 2]).mean().clamp_min(1e-6)))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--sets', nargs='+', required=True, help='name=<low dir>:<high dir>:<ckpt>,<ckpt>,...')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    torch.set_grad_enabled(False)
    result = []
    for spec in args.sets:
        name, rest = spec.split('=', 1)
        low_dir, high_dir, ckpts = rest.split(':')
        highs = {pair_key(f): f for f in list_images(high_dir)}
        lows = {pair_key(f): f for f in list_images(low_dir)}
        for ckpt in ckpts.split(','):
            m = load_model(ckpt, 'cpu').eval()
            k = m.predictor.num_bins
            centres = (torch.arange(k) + 0.5) / k
            rows = []
            for key in sorted(highs):
                x = to_tensor(load_rgb(os.path.join(low_dir, lows[key])))[None]
                y = to_tensor(load_rgb(os.path.join(high_dir, highs[key])))[None]
                auto = m(x)
                t = m.global_targets(x, y)
                w1 = float((cdf_knots(auto['target_dist']) - cdf_knots(t['target_dist'])).abs().mean())
                mean_err = float((auto['target_dist'][0] * centres).sum() - (t['target_dist'][0] * centres).sum())
                out = auto['output'].clamp(0, 1)
                rows.append({'file': highs[key], 'w1': w1, 'mean_error': mean_err, 'psnr': psnr(out, y),
                             'oracle_psnr': psnr(m(x, teacher=t)['output'], y),
                             'brightness_error': log_lum(out) - log_lum(y)})
            a = {key_: np.array([r[key_] for r in rows]) for key_ in rows[0] if key_ != 'file'}
            summary = {
                'spearman_w1_psnr': spearman(a['w1'], a['psnr']),
                'spearman_w1_gain_from_reference': spearman(a['w1'], a['oracle_psnr'] - a['psnr']),
                'spearman_w1_abs_brightness_error': spearman(a['w1'], np.abs(a['brightness_error'])),
                'spearman_mean_error_brightness_error': spearman(a['mean_error'], a['brightness_error']),
                'pearson_mean_error_brightness_error': float(np.corrcoef(a['mean_error'], a['brightness_error'])[0, 1]),
            }
            result.append({'set': name, 'checkpoint': ckpt, 'summary': summary, 'rows': rows})
            print(name, ckpt, {k_: round(v, 2) for k_, v in summary.items()}, flush=True)
            with open(args.output, 'w') as fh:
                json.dump(result, fh, indent=1)


if __name__ == '__main__':
    main()
