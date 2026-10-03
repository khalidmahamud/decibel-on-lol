"""Brightness-controlled enhancement with URetinex-Net (CVPR 2022), whose illumination-adjustment network takes the
amplification ratio as an input. As for DDA-LFNet (audit/scalar_control.py), the ratio is chosen so that the output's
mean grey level is as close as possible to the reference's; the released LOL checkpoints (repository ckpt/) are used.
The output brightness is not monotone in the ratio for some images, so the ratio is searched on a log-spaced grid
(0.5-30) rather than by bisection; 'reachable' records whether the closest output is within 2% of the target.

    python audit/scalar_control_uretinex.py --repo <URetinex-Net clone> --low <low dir> --high <high dir> \
        --name lolv1_uretinex --output audit/scalar_control
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ddalfnet.data import load_rgb, to_tensor  # noqa: E402
from ddalfnet.data.datasets import list_images, pair_key  # noqa: E402
from ddalfnet.metrics import paired_metrics  # noqa: E402
from scalar_control import grey_mean  # noqa: E402


def search_ratio(render, target, lo=0.5, hi=30.0, steps=33):
    """the ratio on a log-spaced grid whose output mean grey level is closest to target, refined between its
    neighbours; also the darkest and brightest mean reached on the grid."""
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), steps))
    means = np.array([grey_mean(render(float(r))) for r in grid])
    i = int(np.argmin(np.abs(means - target)))
    fine = np.exp(np.linspace(np.log(grid[max(i - 1, 0)]), np.log(grid[min(i + 1, steps - 1)]), 9))
    fmeans = np.array([grey_mean(render(float(r))) for r in fine])
    r = float(fine[int(np.argmin(np.abs(fmeans - target)))])
    return r, render(r), float(min(means.min(), fmeans.min())), float(max(means.max(), fmeans.max()))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--repo', required=True)
    p.add_argument('--low', required=True)
    p.add_argument('--high', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--default_ratio', type=float, default=5.0, help='the repository default (test.py)')
    p.add_argument('--output', default=os.path.join(ROOT, 'audit', 'scalar_control'))
    p.add_argument('--save_dir', default=None, help='optionally save the automatic (default-ratio) outputs here')
    args = p.parse_args()
    torch.set_grad_enabled(False)
    _load = torch.load
    torch.load = lambda f, *a, **kw: _load(f, *a, **{**kw, 'map_location': 'cpu', 'weights_only': False})
    sys.path.insert(0, args.repo)
    cwd = os.getcwd()
    os.chdir(args.repo)
    from test import Inference
    ck = os.path.join(args.repo, 'ckpt')
    net = Inference(SimpleNamespace(ratio=args.default_ratio, Decom_model_low_path=f'{ck}/init_low.pth',
                                    unfolding_model_path=f'{ck}/unfolding.pth', adjust_model_path=f'{ck}/L_adjust.pth'))
    os.chdir(cwd)
    net.eval()
    import lpips
    lpips_fn = lpips.LPIPS(net='alex', verbose=False).eval()

    highs = {pair_key(f): f for f in list_images(args.high)}
    lows = {pair_key(f): f for f in list_images(args.low)}
    rows = []
    for key in sorted(highs):
        x = to_tensor(load_rgb(os.path.join(args.low, lows[key])))[None]
        y = to_tensor(load_rgb(os.path.join(args.high, highs[key])))[None]
        target = grey_mean(y)
        R, L = net.unfolding(x)

        def render(ratio):
            return (net.adjust_model(l=L, alpha=torch.full_like(L, ratio)) * R).clamp(0, 1)

        auto = render(args.default_ratio)
        if args.save_dir:
            import torchvision
            os.makedirs(args.save_dir, exist_ok=True)
            torchvision.utils.save_image(auto, os.path.join(args.save_dir, os.path.splitext(highs[key])[0] + '.png'))
        r, nat, darkest, brightest = search_ratio(render, target)
        row = {'file': highs[key], 'target': target, 'auto_mean': grey_mean(auto), 'ratio_native': r,
               'native_mean': grey_mean(nat), 'range_min': darkest, 'range_max': brightest,
               'reachable': float(abs(grey_mean(nat) - target) <= 0.02 * target)}
        for tag, img in [('auto', auto), ('native', nat)]:
            row.update({f'{tag}_{n}': v for n, v in paired_metrics(img, y, lpips_fn).items()})
        rows.append(row)
        print(f"{key}: auto {row['auto_psnr']:.2f} gain {row['auto_psnr_gtmean']:.2f} native {row['native_psnr']:.2f} "
              f"(ratio {r:.2f})", flush=True)
    summary = {n: float(np.mean([r_[n] for r_ in rows])) for n in rows[0] if n != 'file'}
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, f'{args.name}.json'), 'w') as fh:
        json.dump({'name': args.name, 'method': 'URetinex-Net', 'summary': summary, 'rows': rows}, fh, indent=1)
    for k in ['reachable', 'auto_psnr', 'auto_psnr_gtmean', 'native_psnr', 'native_ssim', 'native_lpips', 'native_delta_e2000']:
        print(f'{k:22s} {summary[k]:.4f}')


if __name__ == '__main__':
    main()
