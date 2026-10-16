#!/usr/bin/env python
"""Prepare retraining of HVI-CIDNet under our protocol on LOLv1 and LOLv2-Real.

The official training script validates on the test set (data/options.py: --data_val_lol_v1 / --data_val_lolv2_real
default to the test inputs) and the released LOLv2-Real checkpoints are named after the best test PSNR / SSIM. Here
training uses our training part and validation our held-out part (5 % of the official training pairs, split_seed 0,
as for DDA-LFNet: LOLv1 461 / 24, LOLv2-Real 655 / 34); everything else is the default of data/options.py, because
the authors state that some of the training parameters of the released weights are no longer available
(Readme.md, "Train"). The script saves weights every 10 epochs and measures them on the validation pairs
(train.py), but its validation applies the official test-set-specific factors (saturation x1.3 for LOLv1, output
x0.8 for LOLv2-Real; train.py:262-263), which lower PSNR on our validation pairs (LOLv2-Real: 18.2 instead of
21.0 dB at epoch 410). The checkpoint is therefore selected afterwards by the validation PSNR of the raw output,
rescored on a CPU, and every saved checkpoint can be scored on the test set the same way (analysis only).

    python baselines/retrain/prepare_hvi.py --lolv1 <LOLdataset> --lolv2 <Real_captured> --repo <HVI-CIDNet> --out <work dir>

Writes <out>/<dataset>/: the split as symlinks in HVI-CIDNet's layouts, a copy of the repository per dataset (the
script writes weights/train and results/training relative to its working directory, so two runs need two copies)
and args.txt with the command-line options.
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ddalfnet.data import find_pairs  # noqa: E402
from ddalfnet.data.datasets import split_train_val  # noqa: E402


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath(src), dst)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--lolv1', required=True)
    p.add_argument('--lolv2', required=True)
    p.add_argument('--repo', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--epochs', type=int, default=1000, help='official default 1000')
    p.add_argument('--threads', type=int, default=2, help='data-loader workers (default 16; Kaggle has 4 CPUs for both runs)')
    args = p.parse_args()
    for ds, root, lo_dir, hi_dir, flag in (('lolv1', args.lolv1, 'our485/low', 'our485/high', 'lol_v1'),
                                            ('lolv2_real', args.lolv2, 'Train/Low', 'Train/Normal', 'lolv2_real')):
        train, val = split_train_val(find_pairs(root, lo_dir, hi_dir), 0.05, 0)
        out = os.path.join(args.out, ds)
        # LOLv1 loader: <dir>/low, <dir>/high; LOLv2-Real loader: <dir>/Low, <dir>/Normal; evaluation: input and
        # reference folders given separately (files matched by sorted order, so both folders hold the same pairs)
        lo, hi = ('low', 'high') if ds == 'lolv1' else ('Low', 'Normal')
        for part, pairs in (('train', train), ('val', val)):
            for a, b in pairs:
                link(a, f'{out}/split/{part}/{lo}/{os.path.basename(a)}')
                link(b, f'{out}/split/{part}/{hi}/{os.path.basename(b)}')
        repo = os.path.join(out, 'HVI-CIDNet')
        if not os.path.isdir(repo):
            shutil.copytree(args.repo, repo, ignore=shutil.ignore_patterns('.git', 'weights', 'results', 'pic', 'datasets'))
        key = 'lol_v1' if ds == 'lolv1' else 'lolv2_real'
        opts = (f'--dataset {flag} --nEpochs {args.epochs} --threads {args.threads} '
                f'--data_train_{key} {out}/split/train --data_val_{key} {out}/split/val/{lo} '
                f'--data_valgt_{key} {out}/split/val/{hi}/ --val_folder {out}/val_outputs/')
        with open(os.path.join(out, 'args.txt'), 'w') as fh:
            fh.write(opts)
        print(f'{ds}: {len(train)} training / {len(val)} validation pairs; repo copy {repo}; args: {opts}')


if __name__ == '__main__':
    main()
