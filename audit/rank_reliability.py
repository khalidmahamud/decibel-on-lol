#!/usr/bin/env python
"""How stable is the ranking of the supervised methods on the LOLv1 test set itself? A ceiling for reading the rank
correlation with LSRW (audit/rank_transfer.py), which an unstable LOLv1 ranking attenuates.

One entry per network, as in rank_transfer.py (ten networks, DDA-LFNet as the mean of three seeds). Split-half: Kendall's
tau between the method means on two disjoint halves of the 14 scenes, over random splits; half the scenes, so a lower
bound on the stability of the full set. Bootstrap: tau between the method means on resampled scenes and on all of them,
which shares scenes with the full set, so an upper bound. Also tau with LSRW for the nine released networks, scored
against either version of the LOLv1 test references (audit/reference_versions.json).

    python audit/rank_reliability.py --scores <eval_state> --output audit/rank_reliability.json
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import kendalltau

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'audit'))
import rank_transfer as rt  # noqa: E402
from bootstrap import lolv1_groups  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--scores', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--n', type=int, default=10000)
    args = p.parse_args()
    out = {}
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    for key in ('psnr', 'psnr_gtmean'):
        V = [rt.read(rt.find(args.scores, f'{n}_lolv1'), key) for label, n in rt.SUPERVISED if label not in rt.DUPLICATES]
        seeds = [rt.read(os.path.join(ROOT, 'kaggle_runs', r, 'results', f'{c}_seed{s}_per_image.csv'), key)
                 for r, c, s in dict(rt.OURS)['DDA-LFNet']]
        V.append({f: np.mean([d[f] for d in seeds]) for f in seeds[0]})
        files = sorted(V[0])
        A = np.array([[d[f] for f in files] for d in V])
        g = lolv1_groups([f.replace('low', '') for f in files])
        ids = np.unique(g)
        members = [np.flatnonzero(g == i) for i in ids]
        rng = np.random.default_rng(0)
        boot, half = [], []
        for _ in range(args.n):
            pick = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
            boot.append(kendalltau(A[:, pick].mean(1), A.mean(1))[0])
            perm = rng.permutation(len(ids))
            a, b = (np.concatenate([members[i] for i in part]) for part in (perm[:len(ids) // 2], perm[len(ids) // 2:]))
            half.append(kendalltau(A[:, a].mean(1), A[:, b].mean(1))[0])
        out[key] = {'n_methods': len(A), 'n_scenes': len(ids),
                    'split_half_tau_mean': float(np.mean(half)), 'split_half_tau_ci95': ci(half),
                    'bootstrap_tau_median': float(np.median(boot)), 'bootstrap_tau_ci95': ci(boot)}
        print(key, out[key])
    versions = json.load(open(os.path.join(ROOT, 'audit', 'reference_versions.json')))['methods']
    transfer = json.load(open(os.path.join(ROOT, 'audit', 'rank_transfer.json')))['psnr']['one_per_network']
    lsrw = dict(zip(transfer['methods'], transfer['lsrw_means']))
    names = [k for k in versions if k in lsrw]
    out['tau_with_lsrw_by_reference_version'] = {
        'methods': names,
        **{v: float(kendalltau([versions[k][v] for k in names], [lsrw[k] for k in names])[0]) for v in ('v1', 'v2')}}
    print(out['tau_with_lsrw_by_reference_version'])
    json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
