#!/usr/bin/env python
"""Rank transfer from LOLv1 to LSRW after the same global photometric correction on both test sets.

audit/rank_transfer.py compares the method means on the LOLv1 test set and on LSRW as output and after GT-mean (one
brightness scale). Here both test sets are scored after a per-image 3x3+bias affine colour fit to the reference (the
"affine" column of the error decomposition, audit/error_decomposition_rgb.py), which removes global brightness and
colour differences, so that the comparison is of what no global transform of this family corrects. Methods, LSRW
pairs (the 39 size-matched pairs), statistics and intervals as in audit/rank_transfer.py; DDA-LFNet is the per-image
mean over its three seeds. The output also gives the median of the bootstrap distribution of tau and the share of
resamples at or above the estimate: with near-tied method means, resampling reorders the ties and pulls tau towards
zero, so the percentile interval can sit below the estimate.

    python audit/rank_transfer_affine.py --scores <eval_state> --data <LLIE_DATASETS> --ours <folder with seed*/{Huawei,Nikon}> \
        --output audit/rank_transfer_affine.json
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'audit'))
from bootstrap import lolv1_groups  # noqa: E402
from rank_transfer import SUPERVISED, DUPLICATES, summarise  # noqa: E402
from scipy.stats import kendalltau, norm  # noqa: E402

OURS = [('run4', 42), ('run7a', 123), ('run7a', 456)]
CAMS = ('Huawei', 'Nikon')


def load(path):
    return np.asarray(Image.open(path).convert('RGB'), np.float64).reshape(-1, 3) / 255.0


def affine_psnr(o, y):
    a = np.c_[o, np.ones(len(o))]
    f = np.clip(a @ np.linalg.lstsq(a, y, rcond=None)[0], 0, 1)
    return -10 * np.log10(float(np.mean((f - y) ** 2)))


def score(out_dir, ref_dir, stems, ext):
    return [affine_psnr(load(os.path.join(out_dir, s + '.png')), load(os.path.join(ref_dir, s + ext))) for s in stems]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--scores', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--ours', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    v1_ref = os.path.join(a.data, 'LOLdataset', 'eval15', 'high')
    v1 = sorted(os.path.splitext(f)[0] for f in os.listdir(v1_ref))
    lsrw = os.path.join(a.data, 'LSRW')
    matched = {c: [os.path.splitext(f)[0] for f in sorted(os.listdir(f'{lsrw}/{c}/high'))
                   if Image.open(f'{lsrw}/{c}/high/{f}').size == Image.open(f'{lsrw}/{c}/low/{f}').size] for c in CAMS}
    ext = {c: os.path.splitext(os.listdir(f'{lsrw}/{c}/high')[0])[1] for c in CAMS}
    names, A, L = [], [], []
    for label, stem in SUPERVISED:
        if label in DUPLICATES:
            continue
        base = os.path.join(a.scores, 'baseline_outputs', stem)
        names.append(label)
        A.append(score(f'{base}/lolv1', v1_ref, v1, '.png'))
        L.append(sum((score(f'{base}/lsrw_{c.lower()}', f'{lsrw}/{c}/high', matched[c], ext[c]) for c in CAMS), []))
        print(f'{label:18s} LOLv1 {np.mean(A[-1]):.2f}  LSRW {np.mean(L[-1]):.2f}', flush=True)
    names.append('DDA-LFNet')
    A.append(np.mean([score(os.path.join(ROOT, 'kaggle_runs', r, 'results', f'lolv1_seed{s}'), v1_ref, v1, '.png')
                      for r, s in OURS], 0))
    L.append(np.mean([sum((score(f'{a.ours}/seed{s}/{c}', f'{lsrw}/{c}/high', matched[c], ext[c]) for c in CAMS), [])
                      for _, s in OURS], 0))
    print(f'{"DDA-LFNet":18s} LOLv1 {np.mean(A[-1]):.2f}  LSRW {np.mean(L[-1]):.2f}')
    A, L, g = np.array(A), np.array(L), lolv1_groups([s + '.png' for s in v1])
    o = summarise(A, L, names, g)
    # where the estimate lies in the bootstrap distribution (same resampling and seed as summarise)
    ids = np.unique(g); members = [np.flatnonzero(g == i) for i in ids]; rng = np.random.default_rng(0)
    t = []
    for _ in range(10000):
        ia = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        il = rng.integers(0, L.shape[1], L.shape[1])
        t.append(kendalltau(A[:, ia].mean(1), L[:, il].mean(1))[0])
    t = np.array(t)
    o.update(bootstrap_median=float(np.median(t)), bootstrap_fraction_at_or_above_estimate=float(np.mean(t >= o['kendall_tau'] - 1e-9)))
    print(f"bootstrap median {np.median(t):+.2f}; fraction >= estimate {np.mean(t >= o['kendall_tau'] - 1e-9):.3f}")
    # bias-corrected (BC) percentile interval; tau is discrete, so resamples equal to the estimate count half
    est = o['kendall_tau']
    below = np.mean(t < est - 1e-9) + 0.5 * np.mean(np.abs(t - est) <= 1e-9)
    z0 = norm.ppf(below)
    q = norm.cdf(2 * z0 + norm.ppf([0.025, 0.975]))
    o.update(bc_z0=float(z0), bc_percentiles=[float(x) for x in q], kendall_tau_ci95_bc=[float(x) for x in np.quantile(t, q)])
    print(f"bias-corrected: z0 {z0:+.2f}, percentiles {q[0]:.3f}-{q[1]:.4f}, interval [{np.quantile(t, q[0]):+.2f}, {np.quantile(t, q[1]):+.2f}]")
    o.update(methods=names, n_lsrw_pairs=sum(len(v) for v in matched.values()))
    print(f"affine: tau {o['kendall_tau']:+.2f} [{o['kendall_tau_ci95'][0]:+.2f}, {o['kendall_tau_ci95'][1]:+.2f}]; "
          f"spread ratio {o['spread_ratio']:.2f} [{o['spread_ratio_ci95'][0]:.2f}, {o['spread_ratio_ci95'][1]:.2f}]")
    json.dump(o, open(a.output, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
