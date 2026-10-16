#!/usr/bin/env python
"""The three primary hypotheses of the audit, with Holm-adjusted p-values, and a sensitivity analysis of the recall
test to coarser, place-level clusters of the LOLv2-Real test set.

Primary hypotheses (every other interval of the paper is exploratory):

* H1, training-pair recall: pooled over the ten methods, the LOLv1 weights score higher on the 86 LOLv2-Real test
  pairs that are LOLv1 training pairs than on the other 14, relative to the LOLv2-Real weights (difference in
  differences, as audit/recall_crossdataset.py; resampling the 43 test scenes).
* H2, reference versions: pooled over the nine supervised baselines, the LOLv1 test PSNR of the released LOLv1
  checkpoint against LOLv2-Real's version of each test reference minus that against LOLv1's version (as
  audit/reference_versions.py; resampling the 14 LOLv1 test scenes).
* H3, the LOLv2-Real exposure shift: mean luminance of the LOLv2-Real test references minus that of its training
  references (as audit/lolv2_brightness.py; resampling the 43 test scenes and the training scenes of
  audit/scene_clusters_lolv2.json).

The selection gain itself (test-selected minus validation-selected checkpoint) is a maximum over checkpoints, non-negative
by construction, so it is reported as a measured size, not tested; H3 is the testable claim behind it.

Two-sided bootstrap p-values invert the percentile interval (twice the smaller tail fraction at zero, 10000
resamples, so p < 0.0002 is reported as 0.0002); for H1 the larger of that and the wild cluster bootstrap p of
audit/recall_cluster_robust.json is used. Holm's step-down procedure adjusts the three.

Sensitivity: the 43 test scenes are viewpoints. Coarser clusters merge them when the ImageNet ResNet-18 features of
their references have cosine similarity >= T (connected components; T = 0.90 joins one location seen from elsewhere
in the visual checks of audit/scene_clusters.py, lower T coarser still), and by a visual check of one reference per
scene (PLACES: one room or area, 26 clusters; one facility, such as the pool with its climbing wall, 21). H1 is
recomputed with each.

    python audit/primary_hypotheses.py --data <LLIE_DATASETS> --scores <eval_state> --outputs <baseline_outputs> \
        [--output audit/primary_hypotheses.json]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'audit'))
from bootstrap import lolv1_groups, scene_groups  # noqa: E402
from recall_cluster_robust import check  # noqa: E402
from recall_crossdataset import METHODS as RECALL_METHODS  # noqa: E402
from error_decomposition_rgb import METHODS as SUPERVISED, psnr  # noqa: E402
from scene_clusters import reference_features  # noqa: E402

B = 10000
# place-level clusters of the 43 LOLv2-Real test scenes, from a visual check of one reference per scene (numbers: the
# first test image of each scene); every scene not listed is its own cluster
PLACES = {
    'place': [[690, 692, 694], [702, 705], [708, 710, 712], [714, 720], [722, 724, 726], [743, 745], [747, 749, 751],
              [753, 757], [759, 761], [763, 765, 767, 775], [769, 779]],   # one room or area: 26 clusters
    'venue': [[690, 692, 694], [702, 705], [708, 710, 712], [714, 720], [722, 724, 726], [741, 743, 745],
              [747, 749, 751, 753, 757], [759, 761], [763, 765, 767, 775, 769, 779, 771, 773]],   # one facility: 21
}


def read(path, key):
    with open(path) as fh:
        return {r['file'].replace('normal', '').replace('low', ''): float(r[key]) for r in csv.DictReader(fh)}


def rgb(path):
    return np.asarray(Image.open(path).convert('RGB'), np.float64) / 255


def luma(path):
    return float((rgb(path) @ [0.299, 0.587, 0.114]).mean())


def components(close):
    parent = list(range(len(close)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in zip(*np.nonzero(close)):
        parent[find(i)] = find(j)
    roots = [find(i) for i in range(len(close))]
    ids = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([ids[r] for r in roots])


def resample(stat, groups, seed=0):
    """bootstrap distribution of stat(idx), resampling the clusters of each array in groups (a list of arrays)"""
    rng = np.random.default_rng(seed)
    members = [[np.flatnonzero(g == c) for c in np.unique(g)] for g in groups]
    vals = []
    for _ in range(B):
        idx = [np.concatenate([m[i] for i in rng.integers(0, len(m), len(m))]) for m in members]
        v = stat(*idx)
        if v is not None:
            vals.append(v)
    return np.array(vals)


def summary(est, vals):
    p = max(2 * min(np.mean(vals <= 0), np.mean(vals >= 0)), 2 / B)
    return {'estimate': float(est), 'ci95': [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            'p_bootstrap': float(min(p, 1.0))}


def holm(ps):
    order = np.argsort(ps)
    adj, running = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(running, 1.0)
    return adj


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--scores', required=True, help='eval_state folder (scores_all, scores, scores_xrecall)')
    p.add_argument('--outputs', required=True, help='baseline outputs folder (baselines/run_baselines.py)')
    p.add_argument('--output')
    p.add_argument('--thresholds', type=float, nargs='+', default=[0.90, 0.80])
    args = p.parse_args()
    out = {}

    # ---- H1: training-pair recall, pooled over ten methods (audit/recall_crossdataset.py) ----
    v2 = os.path.join(args.data, 'LOL-v2', 'Real_captured')
    files = sorted(os.listdir(os.path.join(v2, 'Test', 'Low')))
    keys = [f.replace('low', '') for f in files]
    highs = [f.replace('low', 'normal') for f in files]
    sc = scene_groups(os.path.join(v2, 'Test', 'Normal'), highs)
    scenes = np.array([sc[h] for h in highs])
    split = json.load(open(os.path.join(ROOT, 'audit', 'recall_split_lolv1.json')))
    seen = np.array([f in split['lolv2_test_input_identical'] for f in files])
    held_out = {f for f, m in split['lolv2_test_input_identical'].items() if set(m) & set(split['standard_validation_in_removed'])}
    ours_val = np.array([f in held_out for f in files])
    sp = lambda folder, name, suffix: os.path.join(args.scores, folder, f'{name}_{suffix}_per_image.csv')
    res1 = {}
    for key in ('psnr', 'psnr_gtmean'):
        D = []
        for label, (n1, n2) in RECALL_METHODS.items():
            b = sp('scores_all', n2, 'lolv2_real')
            b = b if os.path.isfile(b) else sp('scores', n2, 'lolv2_real')
            A, Bv = read(sp('scores_xrecall', n1, 'lolv2_real_v1w'), key), read(b, key)
            D.append([A[k] - Bv[k] for k in keys])
        A = np.mean([[read(os.path.join(args.scores, 'scores_xrecall', f'lolv1w_lolv2test_seed{s}_per_image.csv'), key)[k]
                      for k in keys] for s in (42, 123, 456)], 0)
        Bv = np.mean([[read(os.path.join(ROOT, 'kaggle_runs', r, 'results', f'lolv2_real_seed{s}_per_image.csv'), key)[k]
                       for k in keys] for r, s in (('run7a', 42), ('run7b', 123), ('run7b', 456))], 0)
        d = A - Bv
        d[ours_val] = np.nan
        D.append(d)
        D = np.array(D)                                                   # (10 methods, 100 images)
        adv = lambda idx: (float(np.nanmean(D[:, idx[seen[idx]]]) - np.nanmean(D[:, idx[~seen[idx]]]))
                           if seen[idx].any() and (~seen[idx]).any() else None)
        res1[key] = {'scenes_43': summary(adv(np.arange(100)), resample(adv, [scenes]))}
        # observation-level data for the cluster-robust checks (one row per method and usable image)
        y = np.concatenate([r[~np.isnan(r)] for r in D])
        s_ = np.concatenate([seen[~np.isnan(r)] for r in D])
        res1[key]['_rows'] = (y, s_, [~np.isnan(r) for r in D])
    out['H1_training_pair_recall'] = {k: {kk: vv for kk, vv in v.items() if kk != '_rows'} for k, v in res1.items()}
    rc = json.load(open(os.path.join(ROOT, 'audit', 'recall_cluster_robust.json')))
    out['H1_training_pair_recall']['psnr']['p_wild_cluster'] = rc['psnr']['pooled_10_methods']['wild_p_zero']

    # sensitivity: place-level clusters of the 100 test references
    feats = reference_features([os.path.join(v2, 'Test', 'Normal', h) for h in highs])
    cos = feats @ feats.T
    same_scene = scenes[:, None] == scenes[None]
    sens = out['H1_sensitivity_place_clusters'] = {}
    first = {sc_: int(h[6:11]) for h, sc_ in reversed(list(zip(highs, scenes)))}       # scene -> its first image
    groupings = [(f'cosine>={T:.2f}', components(same_scene | (cos >= T))) for T in args.thresholds]
    for name, groups_ in PLACES.items():
        label = {n: i for i, grp in enumerate(groups_) for n in grp}
        raw = np.array([label.get(first[c], 1000 + first[c]) for c in scenes])
        groupings.append((name, np.unique(raw, return_inverse=True)[1]))
    for T, g in groupings:
        row = {'n_clusters': int(len(np.unique(g))), 'n_clusters_with_unseen': int(len(np.unique(g[~seen]))),
               'n_clusters_with_seen': int(len(np.unique(g[seen]))),
               'n_mixed_clusters': int(len(set(g[seen]) & set(g[~seen])))}
        for key in ('psnr', 'psnr_gtmean'):
            D_rows = res1[key]['_rows']
            # rebuild the per-method matrix to resample the new clusters
            y, s_, masks = D_rows
            Dm = np.full((len(masks), 100), np.nan)
            pos = 0
            for i, m in enumerate(masks):
                Dm[i, m] = y[pos:pos + m.sum()]
                pos += m.sum()
            adv = lambda idx, Dm=Dm: (float(np.nanmean(Dm[:, idx[seen[idx]]]) - np.nanmean(Dm[:, idx[~seen[idx]]]))
                                      if seen[idx].any() and (~seen[idx]).any() else None)
            vals = resample(adv, [g])
            row[key] = summary(adv(np.arange(100)), vals)
            row[key]['bootstrap_draws_used'] = int(len(vals))
            cl = np.concatenate([g[m] for m in masks])
            unseen_cl = np.unique(g[~seen])
            if len(unseen_cl) > 1 and len(np.unique(cl)) > 2:
                r = check(y, s_, cl, unseen_cl, 9999, 0, f'H1 {key} clusters {T}')
                row[key]['cr2_ci95'] = r['cr2_ci95']
                row[key]['wild_p_zero'] = r['wild_p_zero']
                row[key]['leave_one_out_range'] = r['leave_one_out_range']
        sens[T] = row
        print(f"clusters {T}: {row['n_clusters']} ({row['n_clusters_with_unseen']} with unseen pairs, "
              f"{row['n_mixed_clusters']} mixed); PSNR {row['psnr']['estimate']:+.2f} "
              f"[{row['psnr']['ci95'][0]:+.2f}, {row['psnr']['ci95'][1]:+.2f}], GT-mean {row['psnr_gtmean']['estimate']:+.2f} "
              f"[{row['psnr_gtmean']['ci95'][0]:+.2f}, {row['psnr_gtmean']['ci95'][1]:+.2f}]", flush=True)

    # ---- H2: reference versions (audit/reference_versions.py), pooled over the nine supervised baselines ----
    rv = json.load(open(os.path.join(ROOT, 'audit', 'reference_versions.json')))
    v1 = os.path.join(args.data, 'LOLdataset', 'eval15')
    imgs = [r['file'] for r in rv['images']]
    gains = []
    for label, name in SUPERVISED:
        name = name['lolv1'] if isinstance(name, dict) else name
        d = os.path.join(args.outputs, name, 'lolv1')
        row = []
        for r in rv['images']:
            o = rgb(os.path.join(d, r['file'])).reshape(-1, 3)
            row.append(psnr(o, rgb(os.path.join(v2, r['v2_reference'])).reshape(-1, 3))
                       - psnr(o, rgb(os.path.join(v1, 'high', r['file'])).reshape(-1, 3)))
        gains.append(row)
    G = np.array(gains)                                                   # (9 methods, 15 images)
    g1 = lolv1_groups(imgs)
    stat = lambda idx: float(G[:, idx].mean())
    out['H2_reference_versions'] = summary(stat(np.arange(len(imgs))), resample(stat, [g1]))
    out['H2_reference_versions']['images_with_positive_pooled_gain'] = int((G.mean(0) > 0).sum())
    out['H2_reference_versions']['per_method_mean'] = dict(zip([l for l, _ in SUPERVISED], G.mean(1).round(3).tolist()))

    # ---- H3: the LOLv2-Real exposure shift (test references darker than training references) ----
    sc2 = json.load(open(os.path.join(ROOT, 'audit', 'scene_clusters_lolv2.json')))['scene']
    tr = sorted(os.listdir(os.path.join(v2, 'Train', 'Low')))
    lt = np.array([luma(os.path.join(v2, 'Test', 'Normal', h)) for h in highs])
    lr = np.array([luma(os.path.join(v2, 'Train', 'Normal', f.replace('low', 'normal'))) for f in tr])
    gtr = np.array([sc2[f'train/{f}'] for f in tr])
    stat = lambda it, ir: float(lt[it].mean() - lr[ir].mean())
    out['H3_lolv2_exposure_shift'] = summary(stat(np.arange(len(lt)), np.arange(len(lr))), resample(stat, [scenes, gtr]))
    out['H3_lolv2_exposure_shift'].update({'test_mean': float(lt.mean()), 'train_mean': float(lr.mean()),
                                           'n_train_scenes': int(len(np.unique(gtr)))})

    # ---- Holm over the three ----
    h1p = max(out['H1_training_pair_recall']['psnr']['scenes_43']['p_bootstrap'],
              out['H1_training_pair_recall']['psnr']['p_wild_cluster'])
    ps = np.array([h1p, out['H2_reference_versions']['p_bootstrap'], out['H3_lolv2_exposure_shift']['p_bootstrap']])
    out['holm'] = dict(zip(['H1', 'H2', 'H3'], [{'p': float(a), 'p_holm': float(b)} for a, b in zip(ps, holm(ps))]))
    for h, v in out['holm'].items():
        print(f"{h}: p {v['p']:.4f}, Holm-adjusted {v['p_holm']:.4f}")
    for k in ('H2_reference_versions', 'H3_lolv2_exposure_shift'):
        v = out[k]
        print(f"{k}: {v['estimate']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    v = out['H1_training_pair_recall']
    for key in ('psnr', 'psnr_gtmean'):
        s = v[key]['scenes_43']
        print(f"H1 {key} (43 scenes): {s['estimate']:+.2f} [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}] p {s['p_bootstrap']:.4f}")
    if args.output:
        json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
