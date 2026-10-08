"""Brightness-controlled enhancement: every method is given one number, the mean grey level of the reference, and
renders the image at that brightness. Quality is then compared at matched exposure.

For DDA-LFNet the number is reached through the global stage: the predicted target distribution with every quantile
raised to the power gamma (as in the control figure), gamma found by bisection so that the output's mean grey level
equals the requested one; the local stage then restores the image at that exposure. For comparison, the automatic
output is brought to the same brightness after the fact, by a gain (the GT-mean protocol) or by a gamma curve.

    python audit/scalar_control.py --checkpoints a/best.pth b/best.pth --low <low dir> --high <high dir> \
        --name lolv1 --output audit/scalar_control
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
from ddalfnet.metrics import paired_metrics  # noqa: E402
from ddalfnet.models import histogram  # noqa: E402

GREY = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)


def grey_mean(img):
    return float((img.clamp(0, 1) * GREY).sum(1).mean())


def bisect_gamma(render, target, lo=0.2, hi=5.0, iters=16):
    """gamma in [lo, hi] (log-spaced bisection) with grey_mean(render(gamma)) == target; brightness falls with gamma."""
    a, b = np.log(lo), np.log(hi)
    for _ in range(iters):
        g = float(np.exp((a + b) / 2))
        if grey_mean(render(g)) > target:
            a = np.log(g)
        else:
            b = np.log(g)
    g = float(np.exp((a + b) / 2))
    return g, render(g)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--checkpoints', nargs='+', required=True)
    p.add_argument('--low', required=True)
    p.add_argument('--high', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--output', default=os.path.join(ROOT, 'audit', 'scalar_control'))
    args = p.parse_args()
    torch.set_grad_enabled(False)
    import lpips
    lpips_fn = lpips.LPIPS(net='alex', verbose=False).eval()

    highs = {pair_key(f): f for f in list_images(args.high)}
    lows = {pair_key(f): f for f in list_images(args.low)}
    keys = sorted(highs)
    os.makedirs(args.output, exist_ok=True)
    result = {'name': args.name, 'checkpoints': args.checkpoints, 'images': keys, 'per_checkpoint': []}
    for ckpt in args.checkpoints:
        m = load_model(ckpt, 'cpu').eval()
        k = m.predictor.num_bins
        rows = []
        for key in keys:
            x = to_tensor(load_rgb(os.path.join(args.low, lows[key])))[None]
            y = to_tensor(load_rgb(os.path.join(args.high, highs[key])))[None]
            target = grey_mean(y)
            auto = m(x)
            out = auto['output'].clamp(0, 1)

            def native(g):
                if m.predictor_mode == 'gamma':
                    # one-number global stage: B ** (gamma_pred * g) = (predicted illumination layer) ** g, the same
                    # operation as raising the quantiles of the full model's predicted distribution to the power g
                    return m(x, teacher={'target_dist': auto['target_dist'], 'chroma_matrix': auto['chroma_matrix'],
                                         'chroma_offset': auto['chroma_offset'],
                                         'log_gamma': auto['log_gamma'] + float(np.log(g))})['output'].clamp(0, 1)
                dist = histogram(auto['base_out'].clamp(0, 1) ** g, k) + 1e-6
                return m(x, teacher={'target_dist': dist, 'chroma_matrix': auto['chroma_matrix'],
                                     'chroma_offset': auto['chroma_offset']})['output'].clamp(0, 1)

            g_nat, nat = bisect_gamma(native, target)
            g_post, post = bisect_gamma(lambda g: out.clamp(1e-6, 1) ** g, target)
            row = {'file': highs[key], 'target': target, 'auto_mean': grey_mean(out),
                   'gamma_native': g_nat, 'native_mean': grey_mean(nat), 'gamma_post': g_post,
                   'reachable': float(abs(grey_mean(nat) - target) <= 0.02 * target)}
            for tag, img in [('auto', out), ('native', nat), ('post_gamma', post)]:
                mt = paired_metrics(img, y, lpips_fn)
                row.update({f'{tag}_{n}': v for n, v in mt.items()})
            rows.append(row)
            print(f"{os.path.basename(os.path.dirname(ckpt))} {key}: auto {row['auto_psnr']:.2f} gain {row['auto_psnr_gtmean']:.2f} "
                  f"post-gamma {row['post_gamma_psnr']:.2f} native {row['native_psnr']:.2f} (gamma {g_nat:.2f})", flush=True)
        summary = {n: float(np.mean([r[n] for r in rows])) for n in rows[0] if n != 'file'}
        result['per_checkpoint'].append({'checkpoint': ckpt, 'summary': summary, 'rows': rows})
    with open(os.path.join(args.output, f'{args.name}.json'), 'w') as fh:
        json.dump(result, fh, indent=1)
    keys_out = ['reachable', 'auto_psnr', 'auto_psnr_gtmean', 'auto_ssim_gtmean', 'post_gamma_psnr', 'post_gamma_ssim',
                'post_gamma_lpips', 'native_psnr', 'native_ssim', 'native_lpips', 'native_delta_e2000']
    for k_ in keys_out:
        v = [c['summary'][k_] for c in result['per_checkpoint']]
        print(f'{k_:22s} {np.mean(v):.4f} +- {np.std(v):.4f}  {np.round(v, 3).tolist()}')


if __name__ == '__main__':
    main()
