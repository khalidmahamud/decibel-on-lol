#!/usr/bin/env python
"""Score a folder of enhanced images against ground truth with the DDA-LFNet protocol.

Works for any method: outputs are matched to ground truths by filename (a
low/normal/high prefix is ignored) and every metric is computed per image at
native resolution, with and without GT-mean.

    python scripts/score_outputs.py --pred results/retinexformer/lolv1 \
        --gt data/LOLdataset/eval15/high --name retinexformer_lolv1 --output scores
"""

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ddalfnet.data import load_rgb, to_tensor  # noqa: E402
from ddalfnet.data.datasets import list_images, pair_key  # noqa: E402
from ddalfnet.metrics import paired_metrics  # noqa: E402


def score_no_reference(args):
    import pyiqa
    metrics = {m: pyiqa.create_metric(m, device='cpu') for m in ('niqe', 'brisque')}
    rows = []
    for f in list_images(args.pred):
        x = to_tensor(load_rgb(os.path.join(args.pred, f)))[None]
        with torch.no_grad():
            rows.append({'file': f, **{m: float(fn(x).item()) for m, fn in metrics.items()}})
    summary = {m: float(np.mean([r[m] for r in rows])) for m in metrics}
    summary.update(pred=args.pred, num_images=len(rows), protocol='no-reference, per-image mean (pyiqa)')
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, f'{args.name}_summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(args.name, ' '.join(f"{m}={summary[m]:.4f}" for m in metrics))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--pred', required=True, help='folder of enhanced images')
    parser.add_argument('--gt', default=None, help='folder of ground-truth images (omit for no-reference NIQE/BRISQUE)')
    parser.add_argument('--name', required=True)
    parser.add_argument('--output', default='./scores')
    parser.add_argument('--no_lpips', action='store_true')
    args = parser.parse_args()

    if args.gt is None:
        return score_no_reference(args)
    gts = {pair_key(f): f for f in list_images(args.gt)}
    preds = {pair_key(f): f for f in list_images(args.pred)}
    missing = sorted(set(gts) - set(preds))
    if missing:
        raise ValueError(f'{len(missing)} ground truths have no prediction, e.g. {missing[:3]}')

    lpips_fn = None
    if not args.no_lpips:
        import lpips
        lpips_fn = lpips.LPIPS(net='alex', verbose=False).eval()

    rows = []
    for key in sorted(gts):
        pred = to_tensor(load_rgb(os.path.join(args.pred, preds[key])))[None]
        gt = to_tensor(load_rgb(os.path.join(args.gt, gts[key])))[None]
        if pred.shape != gt.shape:
            raise ValueError(f'{preds[key]}: prediction {tuple(pred.shape)} vs ground truth {tuple(gt.shape)}; '
                             'outputs must be at native resolution')
        with torch.no_grad():
            rows.append({'file': gts[key], **paired_metrics(pred, gt, lpips_fn)})

    keys = [k for k in rows[0] if k != 'file']
    summary = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    summary.update(pred=args.pred, gt=args.gt, num_images=len(rows),
                   protocol='native resolution, per-image mean; *_gtmean = output scaled to GT mean gray level')

    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, f'{args.name}_per_image.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['file'] + keys)
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(args.output, f'{args.name}_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(args.name, ' '.join(f"{k}={summary[k]:.4f}" for k in keys))


if __name__ == '__main__':
    main()
