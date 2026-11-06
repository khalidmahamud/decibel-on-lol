#!/usr/bin/env python
"""Small-cluster checks of the recall estimates (difference in differences on the LOLv2-Real test set).

The percentile scene bootstrap of audit/recall_crossdataset.py, recall_retrain.py and recall_retrain_iat.py resamples
43 scenes, but the 14 unseen pairs lie in only 8 of them (the 9 novel pairs in 3 scenes with no trained-on pair; each
of the 5 re-captures in a scene with trained-on pairs), and percentile cluster bootstraps can under-cover with so few
informative clusters. Each estimate is written as a regression of per-image differences y on an indicator of the
trained-on pairs (the estimate is its coefficient: mean of y on the trained-on pairs minus mean on the others), with
the 43 scenes as clusters, and checked three ways:

* CR2 (bias-reduced) cluster-robust standard error with the Bell-McCaffrey degrees of freedom of Imbens and Kolesar
  (2016), and the t interval they give;
* wild cluster bootstrap-t with the null imposed (restricted residuals, Webb's six-point weights, CR1 t statistic;
  Cameron, Gelbach and Miller 2008; Webb 2023), p-value of a zero effect and a 95 % interval by test inversion; with
  few clusters that differ in the regressor this test tends to be conservative (MacKinnon and Webb 2017);
* the estimate with each of the 8 scenes that contain unseen pairs left out.

y per image: released weights, (LOLv1 weights - LOLv2-Real weights) of each method, stacked over methods (pooled; the
4 pairs DDA-LFNet held out for validation are left out of its rows); retraining, (mean over seeds with the 86 pairs -
mean without them; also the size-matched arm of part G4 in place of the arm with them; for Retinexformer at the selected
and the final checkpoint). Seeds are averaged, so these checks cover the sampling of scenes only.

    python audit/recall_cluster_robust.py --data <LLIE_DATASETS> --scores <eval_state> --output audit/recall_cluster_robust.json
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
from recall_crossdataset import METHODS  # noqa: E402

WEBB = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])


def read(path, key):
    with open(path) as fh:
        return {r['file'].replace('normal', '').replace('low', ''): float(r[key]) for r in csv.DictReader(fh)}


def ols(X, y):
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    return b, XtXi


def cr1_se(X, e, cl, XtXi):
    ids = np.unique(cl)
    meat = sum(np.outer(X[cl == g].T @ e[cl == g], X[cl == g].T @ e[cl == g]) for g in ids)
    G, N, K = len(ids), len(e), X.shape[1]
    V = G / (G - 1) * (N - 1) / (N - K) * XtXi @ meat @ XtXi
    return np.sqrt(V[1, 1])


def cr2(X, y, cl):
    """estimate, CR2 standard error and Bell-McCaffrey / Imbens-Kolesar degrees of freedom for coefficient 1"""
    b, XtXi = ols(X, y)
    e = y - X @ b
    N = len(y)
    H = X @ XtXi @ X.T
    IH = np.eye(N) - H
    ell = np.array([0.0, 1.0])
    meat = np.zeros((2, 2))
    cols = []
    for g in np.unique(cl):
        i = np.flatnonzero(cl == g)
        w, U = np.linalg.eigh(IH[np.ix_(i, i)])
        A = U @ np.diag(1 / np.sqrt(np.clip(w, 1e-12, None))) @ U.T
        u = X[i].T @ A @ e[i]
        meat += np.outer(u, u)
        cols.append(IH[:, i] @ A @ X[i] @ XtXi @ ell)
    V = XtXi @ meat @ XtXi
    Gm = np.stack(cols, 1)                              # N x clusters
    lam = np.linalg.eigvalsh(Gm.T @ Gm)
    df = lam.sum() ** 2 / (lam ** 2).sum()
    return float(b[1]), float(np.sqrt(V[1, 1])), float(df)


def wild_restricted(X, y, cl, beta0, B, rng):
    """p-value of beta = beta0: wild cluster bootstrap-t, null imposed, Webb weights, CR1 t statistic"""
    b, XtXi = ols(X, y)
    ids, inv = np.unique(cl, return_inverse=True)
    G, N, K = len(ids), len(y), X.shape[1]
    C = np.zeros((N, G))
    C[np.arange(N), inv] = 1
    a = XtXi[1]                                         # row of (X'X)^-1 for the coefficient
    xa = X @ a                                          # per-observation weight of the coefficient's score
    c = G / (G - 1) * (N - 1) / (N - K)

    def tstat(Y, beta):                                 # Y: (draws, N)
        Bs = Y @ (X @ XtXi)
        E = Y - Bs @ X.T
        se = np.sqrt(c * (((E * xa) @ C) ** 2).sum(1))
        return (Bs[:, 1] - beta) / se
    t_obs = tstat(y[None], beta0)[0]
    a0 = np.mean(y - beta0 * X[:, 1])                   # restricted fit: intercept only
    u = y - a0 - beta0 * X[:, 1]
    W = WEBB[rng.integers(0, 6, (B, G))][:, inv]
    ts = tstat(a0 + beta0 * X[:, 1] + W * u, beta0)
    return float(np.mean(np.abs(ts) >= abs(t_obs)))


def invert(X, y, cl, est, se, B, seed):
    """95 % interval: the beta0 on each side of the estimate at which the bootstrap p-value crosses 0.05 (bisection,
    the same weights at every beta0)"""
    p = lambda b0: wild_restricted(X, y, cl, b0, B, np.random.default_rng(seed))
    ends = []
    for sign in (-1, 1):
        lo, hi = est, est + sign * se
        while p(hi) > 0.05:
            lo, hi = hi, hi + sign * se
            if abs(hi - est) > 50 * se:
                return None
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if p(mid) > 0.05 else (lo, mid)
        ends.append((lo + hi) / 2)
    return [float(min(ends)), float(max(ends))]


def check(y, seen, cl, unseen_scenes, B, seed, label):
    X = np.stack([np.ones(len(y)), seen.astype(float)], 1)
    est, se, df = cr2(X, y, cl)
    from scipy import stats
    q = stats.t.ppf(0.975, df)
    rng = np.random.default_rng(seed)
    p0 = wild_restricted(X, y, cl, 0.0, B, rng)
    ci = invert(X, y, cl, est, se, B, seed + 1)
    loo = {}
    for g in unseen_scenes:
        keep = cl != g
        loo[int(g)] = float(y[keep & seen].mean() - y[keep & ~seen].mean())
    out = {'estimate': est, 'cr2_se': se, 'bm_df': df, 'cr2_ci95': [est - q * se, est + q * se],
           'wild_p_zero': p0, 'wild_ci95': ci,
           'leave_one_unseen_scene_out': loo, 'leave_one_out_range': [min(loo.values()), max(loo.values())]}
    print(f"{label:42s} {est:+.2f} dB  CR2 [{out['cr2_ci95'][0]:+.2f}, {out['cr2_ci95'][1]:+.2f}] (df {df:.1f})  "
          f"wild p={p0:.4f} CI [{out['wild_ci95'][0]:+.2f}, {out['wild_ci95'][1]:+.2f}]  "
          f"leave-one-scene-out {out['leave_one_out_range'][0]:+.2f} to {out['leave_one_out_range'][1]:+.2f}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--scores', required=True, help='eval_state folder (scores_all, scores, scores_xrecall)')
    p.add_argument('--output', required=True)
    p.add_argument('--B', type=int, default=9999)
    args = p.parse_args()
    from bootstrap import scene_groups
    v2 = os.path.join(args.data, 'LOL-v2', 'Real_captured', 'Test')
    files = sorted(os.listdir(os.path.join(v2, 'Low')))
    keys = [f.replace('low', '') for f in files]
    highs = [f.replace('low', 'normal') for f in files]
    sc = scene_groups(os.path.join(v2, 'Normal'), highs)
    groups = np.array([sc[h] for h in highs])
    split = json.load(open(os.path.join(ROOT, 'audit', 'recall_split_lolv1.json')))
    seen = np.array([f in split['lolv2_test_input_identical'] for f in files])
    held_out = {f for f, m in split['lolv2_test_input_identical'].items() if set(m) & set(split['standard_validation_in_removed'])}
    ours_val = np.array([f in held_out for f in files])
    unseen_scenes = np.unique(groups[~seen])
    out = {'n_scenes': int(len(np.unique(groups))), 'n_scenes_with_unseen': int(len(unseen_scenes)), 'B': args.B}
    sc_path = lambda folder, name, suffix: os.path.join(args.scores, folder, f'{name}_{suffix}_per_image.csv')
    for key in ('psnr', 'psnr_gtmean'):
        rows = []                                        # (method, y over images, mask of usable images)
        for label, (n1, n2) in METHODS.items():
            a = sc_path('scores_xrecall', n1, 'lolv2_real_v1w')
            b = sc_path('scores_all', n2, 'lolv2_real')
            b = b if os.path.isfile(b) else sc_path('scores', n2, 'lolv2_real')
            A, Bv = read(a, key), read(b, key)
            rows.append((label, np.array([A[k] - Bv[k] for k in keys]), np.ones(len(keys), bool)))
        A = np.mean([[read(os.path.join(args.scores, 'scores_xrecall', f'lolv1w_lolv2test_seed{s}_per_image.csv'), key)[k]
                      for k in keys] for s in (42, 123, 456)], 0)
        Bv = np.mean([[read(os.path.join(ROOT, 'kaggle_runs', r, 'results', f'lolv2_real_seed{s}_per_image.csv'), key)[k]
                       for k in keys] for r, s in (('run7a', 42), ('run7b', 123), ('run7b', 456))], 0)
        rows.append(('DDA-LFNet', A - Bv, ~ours_val))
        res = out[key] = {}
        for tag, sel in (('pooled_10_methods', rows), ('pooled_9_other_methods', [r for r in rows if r[0] != 'DDA-LFNet'])):
            y = np.concatenate([r[1][r[2]] for r in sel])
            s = np.concatenate([seen[r[2]] for r in sel])
            g = np.concatenate([groups[r[2]] for r in sel])
            res[tag] = check(y, s, g, unseen_scenes, args.B, 0, f'{key} released weights, {tag}')
        # retraining DDA-LFNet (part G3; audit/recall_retrain.py) and IAT (audit/recall_retrain_iat.py), selected checkpoints
        g3 = os.path.join(ROOT, 'kaggle_runs', 'run22g3', 'results_lolv2_real')
        W = np.mean([[_read_file(os.path.join(g3, f'lolv1_v2val_seed{s}_per_image.csv'), key)[f] for f in files] for s in (42, 123, 456)], 0)
        O = np.mean([[_read_file(os.path.join(g3, f'lolv1_nov2test_seed{s}_per_image.csv'), key)[f] for f in files] for s in (42, 123, 456)], 0)
        res['retrain_ddalfnet'] = check(W - O, seen, groups, unseen_scenes, args.B, 0, f'{key} retraining DDA-LFNet (3 seeds)')
        # size-matched arm (part G4; audit/recall_split_sizematched.py): the 86 pairs kept, 86 other pairs left out, 379 pairs
        g4 = os.path.join(ROOT, 'kaggle_runs', 'run25g4', 'results_lolv2_real')
        if os.path.isdir(g4):
            S = np.mean([[_read_file(os.path.join(g4, f'lolv1_v2val_sized_seed{s}_per_image.csv'), key)[f] for f in files] for s in (42, 123, 456)], 0)
            res['retrain_ddalfnet_size_matched'] = check(S - O, seen, groups, unseen_scenes, args.B, 0,
                                                         f'{key} retraining DDA-LFNet, size-matched (3 seeds)')
        iat = os.path.join(ROOT, 'kaggle_runs', 'run23iat', 'scores')
        W = np.mean([[read(os.path.join(iat, f'iat_with_selected_{r}_per_image.csv'), key)[k] for k in keys] for r in ('run1', 'run2')], 0)
        O = np.mean([[read(os.path.join(iat, f'iat_without_selected_{r}_per_image.csv'), key)[k] for k in keys] for r in ('run1', 'run2')], 0)
        res['retrain_iat'] = check(W - O, seen, groups, unseen_scenes, args.B, 0, f'{key} retraining IAT (2 runs)')
        # Retinexformer, official LOLv1 schedule (audit/recall_retrain_iat.py --method retinexformer), one run per seed
        rf = os.path.join(ROOT, 'kaggle_runs', 'run26rfrecall')
        seeds = sorted(os.path.basename(d) for d in glob.glob(os.path.join(rf, 'recall_retinexformer', 's*')))
        if seeds:
            for ckpt in ('selected', 'final'):
                W, O = (np.mean([[read(os.path.join(rf, 'scores', f'retinexformer_{arm}_{ckpt}_{r}_per_image.csv'), key)[k]
                                  for k in keys] for r in seeds], 0) for arm in ('with', 'without'))
                res[f'retrain_retinexformer_{ckpt}'] = check(W - O, seen, groups, unseen_scenes, args.B, 0,
                                                             f'{key} retraining Retinexformer, {ckpt} ({len(seeds)} seeds)')
    with open(args.output, 'w') as fh:
        json.dump(out, fh, indent=1)


def _read_file(path, key):
    """per-image scores keyed by the full file name (audit/recall_retrain.py layout)"""
    with open(path) as fh:
        return {r['file']: float(r[key]) for r in csv.DictReader(fh)}


if __name__ == '__main__':
    main()
