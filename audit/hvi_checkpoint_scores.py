#!/usr/bin/env python
"""Per-image LOLv2-Real test PSNR and GT-mean PSNR of HVI-CIDNet's raw output (no test-set factor) for every saved
checkpoint of a retraining, for audit/selection_crossfit.py. Resumes: a checkpoint with a complete file is skipped.

    python audit/hvi_checkpoint_scores.py --code_root <baselines> --data <LLIE_DATASETS> --weights <dir with epoch_*.pth> --output <dir>
"""
import argparse
import csv
import glob
import os
import re
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'baselines')]
import run_baselines as rb  # noqa: E402
from ddalfnet.data import find_pairs, load_rgb, to_tensor  # noqa: E402
from ddalfnet.metrics import gt_mean_scale, psnr, to_numpy  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--code_root', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    sys.path.insert(0, os.path.join(args.code_root, 'HVI-CIDNet'))
    from net.CIDNet import CIDNet
    torch.set_num_threads(int(os.environ.get('THREADS', 4)))
    os.makedirs(args.output, exist_ok=True)
    pairs = find_pairs(os.path.join(args.data, 'LOL-v2/Real_captured'), 'Test/Low', 'Test/Normal')
    model = CIDNet().eval()
    model.trans.gated, model.trans.gated2, model.trans.alpha = False, False, 1.0
    for ck in sorted(glob.glob(os.path.join(args.weights, 'epoch_*.pth')), key=lambda f: int(re.findall(r'\d+', os.path.basename(f))[0])):
        out = os.path.join(args.output, os.path.basename(ck).replace('.pth', '_per_image.csv'))
        if os.path.isfile(out):
            continue
        model.load_state_dict(torch.load(ck, map_location='cpu'))
        rows = []
        with torch.no_grad():
            for lo, hi in pairs:
                o = torch.round(rb.pad8(model, to_tensor(load_rgb(lo)).unsqueeze(0)).clamp(0, 1) * 255) / 255
                a, b = to_numpy(o), to_numpy(to_tensor(load_rgb(hi)).unsqueeze(0))
                rows.append((os.path.basename(hi), psnr(a, b), psnr(gt_mean_scale(a, b), b)))
        with open(out + '.tmp', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['file', 'psnr', 'psnr_gtmean'])
            w.writerows(rows)
        os.replace(out + '.tmp', out)
        print(os.path.basename(ck), 'mean psnr %.3f gtmean %.3f' % (sum(r[1] for r in rows) / len(rows), sum(r[2] for r in rows) / len(rows)), flush=True)


if __name__ == '__main__':
    main()
