#!/usr/bin/env python
"""Score saved checkpoints of a retrained baseline (IAT or MobileIE, baselines/retrain/prepare_small.py; HVI-CIDNet,
baselines/retrain/prepare_hvi.py, with --variant raw or official) on a test set, for the selection analysis only: per checkpoint, the mean PSNR, SSIM and GT-mean PSNR, computed as by
scripts/score_outputs.py (outputs quantised to 8 bits, native resolution, per-image mean).

    python baselines/retrain/score_checkpoints.py --method iat --dataset lolv1 --code_root <repos> \
        --checkpoints '<run dir>/epoch*.pth' --low <eval15/low> --high <eval15/high> --output <run>_test.json
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'baselines'))
import run_baselines as rb  # noqa: E402
from ddalfnet.data import load_rgb, to_tensor  # noqa: E402
from ddalfnet.data.datasets import list_images, pair_key  # noqa: E402
from ddalfnet.metrics import paired_metrics  # noqa: E402


def number(path):
    m = re.findall(r'(\d+)', os.path.basename(path))
    return int(m[-1]) if m else -1


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--method', required=True, choices=['iat', 'mobileie', 'hvi_cidnet'])
    p.add_argument('--dataset', required=True, choices=['lolv1', 'lolv2_real'])
    p.add_argument('--code_root', required=True)
    p.add_argument('--checkpoints', required=True, help='glob of checkpoint files')
    p.add_argument('--low', required=True)
    p.add_argument('--high', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--variant', default='official', help="hvi_cidnet: 'raw' (without its test-set factor) or 'official'")
    args = p.parse_args()
    torch.set_grad_enabled(False)
    gts = {pair_key(f): f for f in list_images(args.high)}
    lows = {pair_key(f): f for f in list_images(args.low)}
    keys = sorted(gts)
    xs = {k: rb.load_image(os.path.join(args.low, lows[k])) for k in keys}
    ys = {k: to_tensor(load_rgb(os.path.join(args.high, gts[k])))[None] for k in keys}
    rows = []
    for ck in sorted(glob.glob(args.checkpoints), key=number):
        rb.WEIGHT_OVERRIDES[args.method] = ck
        fn = getattr(rb, args.method)(args.code_root, args.dataset)[args.variant]
        per = []
        for k in keys:
            out = (fn(xs[k]).clamp(0, 1) * 255).round() / 255          # as saved by run_baselines.save_image
            m = paired_metrics(out.float(), ys[k], None)
            per.append((m['psnr'], m['ssim'], m['psnr_gtmean']))
        a = np.array(per)
        rows.append({'checkpoint': os.path.basename(ck), 'epoch': number(ck), 'psnr': float(a[:, 0].mean()),
                     'ssim': float(a[:, 1].mean()), 'psnr_gtmean': float(a[:, 2].mean())})
        print(f"{rows[-1]['checkpoint']:24s} PSNR {rows[-1]['psnr']:.2f}  SSIM {rows[-1]['ssim']:.3f}  "
              f"GT-mean {rows[-1]['psnr_gtmean']:.2f}", flush=True)
    with open(args.output, 'w') as fh:
        json.dump({'method': args.method, 'variant': args.variant, 'dataset': args.dataset, 'checkpoints': rows}, fh, indent=1)


if __name__ == '__main__':
    main()
