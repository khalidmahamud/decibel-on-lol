#!/usr/bin/env python
"""Evaluate a checkpoint at native resolution, one image at a time.

Paired (reports every metric with and without GT-mean):
    python scripts/evaluate.py --checkpoint runs/lolv1_seed42/best.pth \
        --low data/LOLdataset/eval15/low --high data/LOLdataset/eval15/high --name lolv1

Unpaired (NIQE / BRISQUE, needs pyiqa):
    python scripts/evaluate.py --checkpoint runs/lolv1_seed42/best.pth --low data/DICM --name dicm
"""

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from ddalfnet import DDALFNet  # noqa: E402
from ddalfnet.data import PairedImageDataset, UnpairedImageDataset, find_pairs  # noqa: E402
from ddalfnet.metrics import paired_metrics  # noqa: E402


def load_model(path: str, device: str) -> DDALFNet:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = DDALFNet(**ckpt['config']['model'])
    model.load_state_dict(ckpt['model'])
    return model.to(device).eval()


def save_image(tensor: torch.Tensor, path: str) -> None:
    arr = (tensor.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


def main():
    parser = argparse.ArgumentParser(description='Evaluate DDA-LFNet')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--low', required=True, help='folder of low-light images')
    parser.add_argument('--high', default=None, help='folder of targets (omit for unpaired data)')
    parser.add_argument('--name', required=True, help='dataset name used for output files')
    parser.add_argument('--output', default='./results')
    parser.add_argument('--no_save', action='store_true', help='do not write enhanced images')
    parser.add_argument('--oracle', action='store_true',
                        help='also report metrics with the global stage conditioned on the ground truth\'s '
                             'closed-form global parameters (keys oracle_*; uses GT, like GT-mean)')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    model = load_model(args.checkpoint, device)
    out_dir = os.path.join(args.output, args.name)
    os.makedirs(out_dir, exist_ok=True)

    if args.high:
        low_root, low_folder = os.path.split(os.path.normpath(args.low))
        high_root, high_folder = os.path.split(os.path.normpath(args.high))
        if low_root != high_root:
            raise ValueError('--low and --high must be sibling folders')
        dataset = PairedImageDataset(find_pairs(low_root, low_folder, high_folder))
        import lpips
        lpips_fn = lpips.LPIPS(net='alex', verbose=False).to(device).eval()
    else:
        dataset = UnpairedImageDataset(args.low)
        import pyiqa
        nr = {m: pyiqa.create_metric(m, device=device) for m in ('niqe', 'brisque')}

    rows = []
    with torch.no_grad():
        for item in dataset:
            low = item['low'].unsqueeze(0).to(device)
            out = model(low)['output']
            if args.high:
                high = item['high'].unsqueeze(0).to(device)
                row = paired_metrics(out, high, lpips_fn)
                if args.oracle:
                    oracle_out = model(low, teacher=model.global_targets(low, high))['output']
                    row.update({f'oracle_{k}': v for k, v in paired_metrics(oracle_out, high, lpips_fn).items()})
            else:
                row = {m: float(fn(out.clamp(0, 1)).item()) for m, fn in nr.items()}
            row = {'file': item['name'], **row}
            rows.append(row)
            if not args.no_save:
                save_image(out, os.path.join(out_dir, os.path.splitext(item['name'])[0] + '.png'))
            print(' '.join(f"{k}={v:.4f}" if isinstance(v, float) else str(v) for k, v in row.items()), flush=True)

    keys = [k for k in rows[0] if k != 'file']
    summary = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    summary.update(checkpoint=args.checkpoint, num_images=len(rows),
                   protocol='native resolution, per-image mean; *_gtmean = output scaled to GT mean gray level; '
                            'oracle_* = global stage conditioned on ground-truth global parameters')

    with open(os.path.join(args.output, f'{args.name}_per_image.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['file'] + keys)
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(args.output, f'{args.name}_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n' + '\n'.join(f"{k}: {v:.4f}" for k, v in summary.items() if isinstance(v, float)))


if __name__ == '__main__':
    main()
