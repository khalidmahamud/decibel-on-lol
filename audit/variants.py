#!/usr/bin/env python
"""Validation-split metrics for every trained variant (checkpoint selection used validation only):
PSNR, PSNR after GT-mean, PSNR after a per-image full RGB affine fit (local quality), exposure-conditioned
PSNR (closed-form targets of the reference supplied), and exposure R^2. Test metrics are read from the
evaluation summaries. Writes a CSV. With ``--checkpoint latest.pth`` the final-epoch weights are scored instead (no
checkpoint selection at all), and test PSNR / SSIM are computed here.

    python audit/variants.py --runs kaggle_runs --data <LLIE_DATASETS> --out audit/variants.csv
    python audit/variants.py --runs kaggle_runs --data <LLIE_DATASETS> --checkpoint latest.pth --out audit/variants_final.csv
    add ``--only run21f,run21h --append`` to score only new run folders and add their rows to an existing CSV
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))
from evaluate import load_model  # noqa: E402
from ddalfnet.data import find_pairs, load_rgb, to_tensor  # noqa: E402
from ddalfnet.data.datasets import split_train_val  # noqa: E402

SETS = {'lolv1': ('LOLdataset', 'our485', 'low', 'high'), 'lolv2_real': ('LOL-v2/Real_captured', 'Train', 'Low', 'Normal')}
TEST = {'lolv1': 'eval15', 'lolv2_real': 'Test'}
gray = lambda t: float((0.299 * t[:, 0] + 0.587 * t[:, 1] + 0.114 * t[:, 2]).mean())
psnr = lambda o, y: -10 * np.log10(float((o.clamp(0, 1) - y).pow(2).mean()))


def affine(o, y):
    a = torch.cat([o[0].reshape(3, -1).T, torch.ones(o[0, 0].numel(), 1)], 1)
    w = torch.linalg.lstsq(a, y[0].reshape(3, -1).T).solution
    return (a @ w).T.reshape(o.shape)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--runs', default='kaggle_runs')
    p.add_argument('--data', required=True)
    p.add_argument('--out', default='audit/variants.csv')
    p.add_argument('--checkpoint', default='best.pth')
    p.add_argument('--only', default='', help='comma-separated run folders to score (default: all)')
    p.add_argument('--append', action='store_true', help='add the rows to --out instead of overwriting it')
    args = p.parse_args()
    torch.set_grad_enabled(False)
    val = {}
    for ds, (root, tr, lo, hi) in SETS.items():
        _, v = split_train_val(find_pairs(os.path.join(args.data, root), f'{tr}/{lo}', f'{tr}/{hi}'), 0.05, 0)
        val[ds] = [(to_tensor(load_rgb(a))[None], to_tensor(load_rgb(b))[None]) for a, b in v]
    test = {}
    if args.checkpoint != 'best.pth':
        from ddalfnet.metrics import paired_metrics
        for ds, (root, _, lo, hi) in SETS.items():
            test[ds] = [(to_tensor(load_rgb(a))[None], to_tensor(load_rgb(b))[None])
                        for a, b in find_pairs(os.path.join(args.data, root), f'{TEST[ds]}/{lo}', f'{TEST[ds]}/{hi}')]
    rows = []
    only = set(filter(None, args.only.split(',')))
    for run in sorted(os.listdir(args.runs)):
        if only and run not in only:
            continue
        rdir = os.path.join(args.runs, run, 'runs')
        if not os.path.isdir(rdir):
            continue
        for tag in sorted(os.listdir(rdir)):
            ck = os.path.join(rdir, tag, args.checkpoint)
            if not os.path.isfile(ck):
                continue
            ds = 'lolv2_real' if tag.startswith('lolv2_real') else 'lolv1'
            config, seed = tag.rsplit('_seed', 1)
            m = load_model(ck, 'cpu').eval()
            P, G, A, O, E, Y = [], [], [], [], [], []
            for x, y in val[ds]:
                o = m(x)['output'].clamp(0, 1)
                P.append(psnr(o, y)); G.append(psnr(o * gray(y) / gray(o), y)); A.append(psnr(affine(o, y), y))
                O.append(psnr(m(x, teacher=m.global_targets(x, y))['output'].clamp(0, 1), y))
                E.append(np.log(gray(o))); Y.append(np.log(gray(y)))
            E, Y = np.array(E), np.array(Y)
            h = json.load(open(os.path.join(rdir, tag, 'history.json')))
            summ = os.path.join(args.runs, run, 'results', f'{tag}_summary.json')
            t = json.load(open(summ)) if os.path.isfile(summ) and args.checkpoint == 'best.pth' else {}
            if test:
                ms = [paired_metrics(m(x)['output'].clamp(0, 1), y) for x, y in test[ds]]
                t = {k: float(np.mean([r[k] for r in ms])) for k in ms[0]}
            row = dict(run=run, dataset=ds, config=config, seed=int(seed), best_epoch=h['best_epoch'],
                       val_psnr=np.mean(P), val_gtmean=np.mean(G), val_affine=np.mean(A), val_oracle=np.mean(O),
                       val_exposure_r2=1 - ((E - Y) ** 2).sum() / ((Y - Y.mean()) ** 2).sum(),
                       **{f'test_{k}': t.get(k, float('nan')) for k in
                          ['psnr', 'ssim', 'lpips', 'delta_e2000', 'psnr_gtmean', 'ssim_gtmean', 'oracle_psnr']})
            rows.append(row)
            print(f"{run:6s} {tag:32s} val {row['val_psnr']:.2f} gtmean {row['val_gtmean']:.2f} affine {row['val_affine']:.2f} "
                  f"oracle {row['val_oracle']:.2f} | test {row['test_psnr']:.2f}", flush=True)
    if args.append and os.path.isfile(args.out):
        old = list(csv.DictReader(open(args.out)))
        new = {(r['run'], r['config'], str(r['seed'])) for r in rows}
        rows = [r for r in old if (r['run'], r['config'], r['seed']) not in new] + rows
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[-1]))
        w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
