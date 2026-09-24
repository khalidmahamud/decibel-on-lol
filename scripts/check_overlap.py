#!/usr/bin/env python
"""Find near-duplicate images between a training set and an evaluation set.

Example (does any LOLv2-Real test image also appear in LOLv1?):

    python scripts/check_overlap.py \
        --train /path/to/LOLv1/our485/high /path/to/LOLv1/eval15/high \
        --test  /path/to/LOL-v2/Real_captured/Test/Normal

Images are compared as 64x64 grayscale thumbnails, so re-encoding and small
resizes do not hide a duplicate. Pairs below --threshold (mean absolute
difference on a 0-255 scale) are reported; inspect them visually to confirm.
"""

import argparse
import os

import numpy as np
from PIL import Image

EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def list_images(dirs):
    paths = []
    for d in dirs:
        for name in sorted(os.listdir(d)):
            if name.lower().endswith(EXTS):
                paths.append(os.path.join(d, name))
    return paths


def thumbnail(path, size=64):
    img = Image.open(path).convert('L').resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--train', nargs='+', required=True, help='Training image folder(s)')
    parser.add_argument('--test', nargs='+', required=True, help='Evaluation image folder(s)')
    parser.add_argument('--threshold', type=float, default=3.0)
    args = parser.parse_args()

    train_paths = list_images(args.train)
    test_paths = list_images(args.test)
    print(f"{len(train_paths)} training images, {len(test_paths)} evaluation images")

    train_thumbs = np.stack([thumbnail(p) for p in train_paths])

    matches = []
    for path in test_paths:
        diffs = np.abs(train_thumbs - thumbnail(path)).mean(axis=(1, 2))
        best = int(np.argmin(diffs))
        if diffs[best] < args.threshold:
            matches.append((path, train_paths[best], float(diffs[best])))

    for test_path, train_path, diff in matches:
        print(f"{diff:6.2f}  {test_path}  <->  {train_path}")
    print(f"\n{len(matches)}/{len(test_paths)} evaluation images have a near-duplicate "
          f"in the training set (threshold {args.threshold})")


if __name__ == '__main__':
    main()
