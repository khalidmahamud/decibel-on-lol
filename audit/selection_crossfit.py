#!/usr/bin/env python
"""How much of the gain from selecting a checkpoint on the LOLv2-Real test set is same-sample optimism (the maximum over
many checkpoints of a noisy score, scored on the images that chose it), and how much would hold on test images that
played no part in the choice?

From per-image test scores of every saved checkpoint and of the validation-selected checkpoint of one training run:
  in-sample gain   best checkpoint on all test images minus validation-selected, as in the paper;
  out-of-fold gain test scenes in K folds: each fold is scored by the checkpoint that is best on the other folds, and
                   the result, over all images, minus validation-selected (mean over repeated partitions; K = 10);
  held-out half    the checkpoint best on one half of the scenes, scored on the other half (K = 2), a stricter version:
                   it chooses on half the data, so it understates what choosing on all of them would hold.
Their difference is the optimism. Folds and halves split scenes, not pairs. The intervals resample scenes.

    python audit/selection_crossfit.py --lolv2_high <LOL-v2/Real_captured/Test/Normal> --output audit/selection_crossfit.json \\
        --run NAME VAL_CSV CSV_DIR_OR_GLOB [--run ...]
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'audit'))
from bootstrap import scene_groups  # noqa: E402


def read(path, key):
    with open(path) as fh:
        return {r['file'].replace('low', '').replace('normal', ''): float(r[key]) for r in csv.DictReader(fh)}


def out_of_fold(S, n, V, k, rng, weights=None):
    """S: (checkpoints, scenes) sums, n: images per scene, V: sums of the validation-selected checkpoint;
    returns the mean over all images of the score of the out-of-fold choice, minus validation-selected"""
    w = np.ones(len(n)) if weights is None else weights
    fold = rng.permutation(len(n)) % k
    tot, picks = 0.0, []
    for f in range(k):
        rest, here = (fold != f), (fold == f)
        c = np.argmax((S[:, rest] * w[rest]).sum(1) / max((n[rest] * w[rest]).sum(), 1e-9))
        tot += (S[c, here] * w[here]).sum()
        picks.append(int(c))
    return tot / (n * w).sum() - (V * w).sum() / (n * w).sum(), picks


def analyse(P, Vp, G, Gv, groups, reps, boot, seed=0):
    ids = np.unique(groups)
    onehot = (groups[:, None] == ids[None]).astype(float)
    S, V, n = P @ onehot, Vp @ onehot, onehot.sum(0)
    SG, VG = G @ onehot, Gv @ onehot
    rng = np.random.default_rng(seed)
    best = int(np.argmax(S.sum(1)))
    res = {'n_checkpoints': len(P), 'n_scenes': len(ids), 'val_selected': float(Vp.mean()), 'best_on_test': float(P[best].mean()),
           'best_index': best, 'in_sample_gain': float(P[best].mean() - Vp.mean()),
           'in_sample_gain_gtmean': float(G[best].mean() - Gv.mean())}
    for name, k in (('out_of_fold', 10), ('held_out_half', 2)):
        vals, gt = [], []
        for _ in range(reps):
            state = rng.bit_generator.state
            d, _p = out_of_fold(S, n, V, k, rng)
            vals.append(d)
            rng.bit_generator.state = state                        # the same partition, for the GT-mean of the same choice
            fold = rng.permutation(len(n)) % k
            tot = sum(SG[np.argmax(S[:, fold != f].sum(1)), fold == f].sum() for f in range(k))
            gt.append(tot / n.sum() - VG.sum() / n.sum())
        res[f'{name}_gain'] = float(np.mean(vals))
        res[f'{name}_gain_gtmean'] = float(np.mean(gt))
        b, bg = [], []
        for _ in range(boot):                                     # scenes resampled; a scene drawn twice stays in one fold
            w = np.bincount(rng.integers(0, len(n), len(n)), minlength=len(n)).astype(float)
            d, _p = out_of_fold(S, n, V, k, rng, w)
            b.append(d)
        res[f'{name}_gain_ci95'] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    b = []
    for _ in range(boot):
        w = np.bincount(rng.integers(0, len(n), len(n)), minlength=len(n)).astype(float)
        b.append((S * w).sum(1).max() / (n * w).sum() - (V * w).sum() / (n * w).sum())
    res['in_sample_gain_ci95'] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    res['optimism'] = res['in_sample_gain'] - res['out_of_fold_gain']
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--lolv2_high', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--run', nargs=3, action='append', required=True, metavar=('NAME', 'VAL_CSV', 'GLOB'))
    p.add_argument('--reps', type=int, default=2000)
    p.add_argument('--boot', type=int, default=2000)
    args = p.parse_args()
    out = {}
    for name, val, pattern in args.run:
        csvs = sorted(f for f in glob.glob(pattern) if os.path.abspath(f) != os.path.abspath(val))
        files = sorted(read(val, 'psnr'))
        highs = {h.replace('normal', ''): h for h in os.listdir(args.lolv2_high)}
        scene = scene_groups(args.lolv2_high, [highs[f] for f in files])
        groups = np.array([scene[highs[f]] for f in files])
        load = lambda path, key: (lambda d: np.array([d[f] for f in files]))(read(path, key))
        P = np.array([load(c, 'psnr') for c in csvs])
        G = np.array([load(c, 'psnr_gtmean') for c in csvs])
        r = analyse(P, load(val, 'psnr'), G, load(val, 'psnr_gtmean'), groups, args.reps, args.boot)
        r['best_checkpoint'] = os.path.basename(csvs[r.pop('best_index')]).replace('_per_image.csv', '')
        out[name] = r
        print(name, {k: (round(v, 2) if isinstance(v, float) else ([round(x, 2) for x in v] if isinstance(v, list) else v)) for k, v in r.items()})
    json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
