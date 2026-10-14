#!/usr/bin/env python
"""Recall test with retraining (notebook part G3): DDA-LFNet trained on LOLv1 with and without the 86 pairs that are
LOLv2-Real test pairs, three seeds each, scored on the LOLv2-Real test set.

Both arms are trained on LOLv1 with one validation split (configs/lolv1_v2val.yaml, configs/lolv1_nov2test.yaml;
audit/recall_split.py), so whatever LOLv1 teaches about exposure is shared; they differ only in whether the 86 test
pairs (every LOLv1 training image of their scenes) were trained on. Then

    recall effect = (seen - unseen | with the 86) - (seen - unseen | without them)

is the advantage on the trained-on test pairs that training on them causes. 'seen' are the 86 pairs, 'unseen' the
other 14 (none trained on in either arm). The change on each group (with minus without) is reported too: on the
unseen pairs it is the effect of the 86 extra pairs on scenes neither arm saw. For comparison with the released-weight
test (audit/recall_crossdataset.py) the arm without the 86 pairs is also set against DDA-LFNet trained on LOLv2-Real
(runs 7a/7b): with no test pair trained on, any remaining unseen-seen difference is not recall. Checkpoints: the
validation-selected (best.pth) and the last (latest.pth). 95 % intervals resample the 43 LOLv2-Real test scenes and the
seeds of each arm, 10000 times.

    python audit/recall_retrain.py --data <LLIE_DATASETS> --runs kaggle_runs/run22g3 --output audit/recall_retrain.json
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'audit'))
SEEDS = (42, 123, 456)


def read(path, key):
    with open(path) as fh:
        return {r['file']: float(r[key]) for r in csv.DictReader(fh)}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--runs', required=True, help='downloaded output of notebook part G3')
    p.add_argument('--output', required=True)
    p.add_argument('--n', type=int, default=10000)
    args = p.parse_args()
    v2 = os.path.join(args.data, 'LOL-v2', 'Real_captured', 'Test')
    files = sorted(os.listdir(os.path.join(v2, 'Low')))
    split = json.load(open(os.path.join(ROOT, 'audit', 'recall_split_lolv1.json')))
    seen = np.array([f in split['lolv2_test_input_identical'] for f in files])
    ref_seen = np.array([f in split['lolv2_test_reference_identical'] for f in files])
    lolv1_test = np.array([f in split['lolv2_test_input_is_lolv1_test'] for f in files])
    unseen = ~seen
    from bootstrap import scene_groups
    highs = [f.replace('low', 'normal') for f in files]
    sc = scene_groups(os.path.join(v2, 'Normal'), highs)
    groups = np.array([sc[h] for h in highs])
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    subsets = {'all_unseen': unseen, 'without_lolv1_test': unseen & ~lolv1_test,
               'recapture_only': unseen & ref_seen, 'novel_only': unseen & ~ref_seen}

    def arm(folder, name):
        return [os.path.join(args.runs, folder, f'{name}_seed{s}_per_image.csv') for s in SEEDS]
    lolv2w = [os.path.join(ROOT, 'kaggle_runs', r, 'results', f'lolv2_real_seed{s}_per_image.csv')
              for r, s in (('run7a', 42), ('run7b', 123), ('run7b', 456))]
    out = {'n_seen': int(seen.sum()), 'n_unseen': int(unseen.sum()), 'n_scenes': len(members),
           'n_unseen_per_subset': {k: int(v.sum()) for k, v in subsets.items()}, 'checkpoints': {}}
    rng = np.random.default_rng(0)
    for ckpt, folder, suffix in (('selected', 'results_lolv2_real', ''), ('final', 'results_final_lolv2_real', '_final')):
        res = out['checkpoints'][ckpt] = {}
        for key in ('psnr', 'psnr_gtmean'):
            load = lambda paths: np.array([[read(f, key)[k] for k in files] for f in paths])
            W = load(arm(folder, 'lolv1_v2val' + suffix))       # (seeds, images) with the 86 pairs
            O = load(arm(folder, 'lolv1_nov2test' + suffix))    # without them
            V2 = load(lolv2w)                                   # trained on LOLv2-Real (validation-selected)
            gap = lambda M, u, s: M[:, u].mean() - M[:, s].mean()            # unseen - seen

            def stats(w, o, v, idx):
                s = idx[seen[idx]]
                r = {'mean_with': w[:, idx].mean(), 'mean_without': o[:, idx].mean(),
                     'change_seen': (w[:, s] - o[:, s]).mean()}
                for tag, m in subsets.items():
                    u = idx[m[idx]]
                    if len(u) == 0 or len(s) == 0:
                        r['recall_effect_' + tag] = r['change_unseen_' + tag] = r['without_vs_lolv2w_' + tag] = np.nan
                        continue
                    r['recall_effect_' + tag] = gap(o, u, s) - gap(w, u, s)        # positive: seen pairs gain
                    r['change_unseen_' + tag] = (w[:, u] - o[:, u]).mean()
                    r['without_vs_lolv2w_' + tag] = gap(v, u, s) - gap(o, u, s)    # same sign as audit/recall_crossdataset.py tables
                return r
            idx_all = np.arange(len(files))
            point = stats(W, O, V2, idx_all)
            draws = []
            for _ in range(args.n):
                idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
                pick = lambda M: M[rng.integers(0, len(M), len(M))]
                draws.append(stats(pick(W), pick(O), pick(V2), idx))
            r = res[key] = {}
            for k, v in point.items():
                d = np.array([x[k] for x in draws], float)
                d = d[np.isfinite(d)]
                r[k] = {'estimate': float(v), 'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
            r['per_seed_mean_with'] = W.mean(1).tolist()
            r['per_seed_mean_without'] = O.mean(1).tolist()
            print(f"{ckpt:8s} {key:11s} mean with {point['mean_with']:.2f} / without {point['mean_without']:.2f}; "
                  f"change on seen {point['change_seen']:+.2f} {fmt(r['change_seen'])}")
            for tag in subsets:
                print(f"    {tag:20s} recall effect {fmt(r['recall_effect_' + tag], True)}  change on unseen "
                      f"{fmt(r['change_unseen_' + tag], True)}  without-arm vs LOLv2-Real weights "
                      f"{fmt(r['without_vs_lolv2w_' + tag], True)}")
    with open(args.output, 'w') as fh:
        json.dump(out, fh, indent=1)


def fmt(r, est=False):
    s = f"[{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
    return f"{r['estimate']:+.2f} {s}" if est else s


if __name__ == '__main__':
    main()
