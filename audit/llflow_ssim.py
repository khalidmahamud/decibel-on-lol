#!/usr/bin/env python
"""LLFlow reports SSIM 0.93 on LOLv1 (GT-mean); our protocol gives 0.872 for the same released weights. LLFlow's
Measure.py computes SSIM on grayscale uint8 images with skimage's defaults (7 x 7 uniform window), ours per RGB
channel with a Gaussian window (ddalfnet metrics). This recomputes both on the saved LLFlow outputs.

    python audit/llflow_ssim.py --outputs <eval_state>/baseline_outputs/llflow/lolv1 --data <LLIE_DATASETS>
"""
import argparse
import os

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--outputs', required=True)
    p.add_argument('--data', required=True)
    args = p.parse_args()
    gt = os.path.join(args.data, 'LOLdataset', 'eval15', 'high')
    w = np.array([0.299, 0.587, 0.114])
    load = lambda path: np.asarray(Image.open(path).convert('RGB'), np.float64) / 255
    grey8 = lambda x: np.round((x @ w) * 255).astype(np.uint8)            # cv2.COLOR_RGB2GRAY weights
    ours, llflow = [], []
    for f in sorted(os.listdir(args.outputs)):
        out, ref = load(os.path.join(args.outputs, f)), load(os.path.join(gt, f))
        out = np.clip(out * (ref @ w).mean() / (out @ w).mean(), 0, 1)     # GT-mean
        ours.append(ssim(out, ref, channel_axis=2, data_range=1.0, gaussian_weights=True, sigma=1.5,
                         use_sample_covariance=False))
        llflow.append(ssim(grey8(out), grey8(ref)))
    print(f'{len(ours)} images, GT-mean SSIM: ours (RGB, Gaussian window) {np.mean(ours):.3f}; '
          f'LLFlow Measure.py (grayscale, uniform window) {np.mean(llflow):.3f}')


if __name__ == '__main__':
    main()
