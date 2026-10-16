#!/usr/bin/env python
"""Export the 24 checkpoints of DDA-LFNet and DDA-LFNet-C (LOLv1 and LOLv2-Real, seeds 42, 123 and 456; the runs of
audit/seed_stats.py) to pretrained/: for each run, the validation-selected checkpoint (best.pth) as
<config>_seed<seed>.pth and the final-epoch checkpoint (latest.pth, the "final" rows) as <config>_seed<seed>_final.pth,
holding only the weights and the model configuration (no optimiser, scheduler, history or data paths). They load with
scripts/evaluate.py --checkpoint.

    python scripts/export_weights.py --runs kaggle_runs [--out pretrained]
"""
import argparse
import itertools
import os

import torch

MODELS = [('lolv1', [('run4', 42), ('run7a', 123), ('run7a', 456)]),
          ('lolv1_tf_anneal', [('run5', 42), ('run7a', 123), ('run7a', 456)]),
          ('lolv2_real', [('run7a', 42), ('run7b', 123), ('run7b', 456)]),
          ('lolv2_real_tf_anneal', [('run7a', 42), ('run7b', 123), ('run7b', 456)])]   # as audit/seed_stats.py


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--runs', required=True)
    p.add_argument('--out', default='pretrained')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for cfg, runs in MODELS:
        for (run, seed), (src, tag) in itertools.product(runs, (('best', ''), ('latest', '_final'))):
            ckpt = torch.load(os.path.join(args.runs, run, 'runs', f'{cfg}_seed{seed}', f'{src}.pth'), map_location='cpu',
                              weights_only=False)
            slim = {'model': ckpt['model'], 'config': {'model': ckpt['config']['model']},
                    'epoch': ckpt['epoch'], 'best_psnr': ckpt['best_psnr']}
            path = os.path.join(args.out, f'{cfg}_seed{seed}{tag}.pth')
            torch.save(slim, path)
            print(f'{path}: epoch {ckpt["epoch"]}, best validation PSNR of the run {ckpt["best_psnr"]:.2f} dB, '
                  f'{os.path.getsize(path) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
