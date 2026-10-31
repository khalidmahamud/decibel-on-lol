#!/usr/bin/env python
"""Recall test with retraining for a second architecture: IAT trained on LOLv1 with and without the 86 pairs that
are LOLv2-Real test pairs (notebook kaggle_recall_iat.ipynb; official LOLv1 recipe except the number of epochs and
selection on our validation pairs), one run per arm per Kaggle session. Same statistics as audit/recall_retrain.py
for DDA-LFNet: the advantage on the trained-on pairs (difference in differences), the change on each group, and the
exposure check against a darker prior (absolute log exposure error; PSNR gain adjusted for each pair's overexposure
without the pairs). Checkpoints: best validation PSNR (IAT's criterion, best_Epoch.pth) and the last epoch. 95 %
intervals resample the 43 LOLv2-Real test scenes and the runs of each arm.

Score the checkpoints first (CPU; writes <runs>/outputs and <runs>/scores):

    python audit/recall_retrain_iat.py --score --data <LLIE_DATASETS> --code_root <dir with the IAT repo> --runs kaggle_runs/run23iat
    python audit/recall_retrain_iat.py --data <LLIE_DATASETS> --runs kaggle_runs/run23iat --output audit/recall_retrain_iat.json

With --method retinexformer, the same test for Retinexformer (notebook kaggle_protocol_retrain.ipynb, RECALL_ARM; official
LOLv1 schedule, selection on the same validation pairs, one run per seed and arm): <runs>/recall_retinexformer/<seed>/
<arm>/ holds best_Epoch.pth (its best validation PSNR, best_psnr_*.pth) and epoch150000.pth (final), as links.
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'audit'))


def checkpoints(run_dir):
    """{'selected': best_Epoch.pth, 'final': epoch<last>.pth} of one arm of one run"""
    eps = sorted(glob.glob(os.path.join(run_dir, 'epoch*.pth')), key=lambda p: int(re.findall(r'\d+', os.path.basename(p))[0]))
    return {'selected': os.path.join(run_dir, 'best_Epoch.pth'), 'final': eps[-1]}


def score(args):
    """enhance the LOLv2-Real test inputs with every checkpoint (LOLv1 weights: no input normalisation) and score them"""
    data_root = os.path.join(args.runs, 'data_root')
    os.makedirs(os.path.join(data_root, 'LOL-v2'), exist_ok=True)
    link = os.path.join(data_root, 'LOL-v2', 'Real_captured')
    if not os.path.lexists(link):
        os.symlink(os.path.join(args.data, 'LOL-v2', 'Real_captured'), link)
    gt = os.path.join(args.data, 'LOL-v2', 'Real_captured', 'Test', 'Normal')
    for run_dir in sorted(glob.glob(os.path.join(args.runs, f'recall_{args.method}', '*'))):
        run = os.path.basename(run_dir)
        for arm in ('with', 'without'):
            if not glob.glob(os.path.join(run_dir, arm, 'epoch*.pth')):
                print(run, arm, 'not available yet: skipped')
                continue
            for ckpt, path in checkpoints(os.path.join(run_dir, arm)).items():
                name = f'{args.method}_{arm}_{ckpt}_{run}'
                out = os.path.join(args.runs, 'outputs', name)
                if not os.path.isfile(os.path.join(args.runs, 'scores', f'{name}_per_image.csv')):
                    subprocess.run([sys.executable, os.path.join(ROOT, 'baselines', 'run_baselines.py'), '--code_root',
                                    args.code_root, '--data_root', data_root, '--output', out, '--methods', args.method,
                                    '--datasets', 'lolv2_real_v1w', '--weights', f'{args.method}={path}'], check=True)
                    subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'score_outputs.py'), '--pred',
                                    os.path.join(out, args.method, 'lolv2_real_v1w'), '--gt', gt, '--name', name, '--output',
                                    os.path.join(args.runs, 'scores')], check=True)
                print(name, os.path.basename(path))


def read(path, key):
    with open(path) as fh:
        return {r['file'].replace('normal', '').replace('low', ''): float(r[key]) for r in csv.DictReader(fh)}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--runs', required=True, help='downloaded output of kaggle_recall_iat.ipynb (one or more sessions)')
    p.add_argument('--code_root', help='folder containing the method\'s repository (with --score)')
    p.add_argument('--method', default='iat', choices=['iat', 'retinexformer'])
    p.add_argument('--score', action='store_true')
    p.add_argument('--output')
    p.add_argument('--n', type=int, default=10000)
    args = p.parse_args()
    if args.score:
        return score(args)
    from PIL import Image
    from bootstrap import scene_groups
    v2 = os.path.join(args.data, 'LOL-v2', 'Real_captured', 'Test')
    files = sorted(os.listdir(os.path.join(v2, 'Low')))
    keys = [f.replace('low', '') for f in files]
    split = json.load(open(os.path.join(ROOT, 'audit', 'recall_split_lolv1.json')))
    seen = np.array([f in split['lolv2_test_input_identical'] for f in files])
    # the 14 unseen pairs: 5 share their reference with a LOLv1 training pair (re-captures of the 86 pairs' scenes)
    recap = np.array([f in split['lolv2_test_reference_identical'] for f in files]) & ~seen
    novel = ~seen & ~recap
    highs = [f.replace('low', 'normal') for f in files]
    sc = scene_groups(os.path.join(v2, 'Normal'), highs)
    groups = np.array([sc[h] for h in highs])
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    luma = lambda path: float((np.asarray(Image.open(path).convert('RGB'), np.float64) / 255 @ [0.299, 0.587, 0.114]).mean())
    ref = np.log([luma(os.path.join(v2, 'Normal', h)) for h in highs])
    runs = sorted(os.path.basename(d) for d in glob.glob(os.path.join(args.runs, f'recall_{args.method}', '*')))
    out = {'runs': runs, 'n_seen': int(seen.sum()), 'checkpoints': {}}
    rng = np.random.default_rng(0)
    for ckpt in ('selected', 'final'):
        names = {arm: [f'{args.method}_{arm}_{ckpt}_{r}' for r in runs] for arm in ('with', 'without')}
        load = lambda arm, key: np.array([[read(os.path.join(args.runs, 'scores', f'{n}_per_image.csv'), key)[k]
                                           for k in keys] for n in names[arm]])
        expo = lambda arm: np.array([[np.log(luma(os.path.join(args.runs, 'outputs', n, args.method, 'lolv2_real_v1w', f)))
                                      for f in files] for n in names[arm]]) - ref
        Ew, Eo = expo('with'), expo('without')
        res = out['checkpoints'][ckpt] = {}
        for key in ('psnr', 'psnr_gtmean'):
            W, O = load('with', key), load('without', key)

            def stats(w, o, ew, eo, idx):
                s, u = idx[seen[idx]], idx[~seen[idx]]
                if len(s) == 0 or len(u) == 0:
                    return None
                gain = (w - o).mean(0)
                eo_ = eo.mean(0)
                X = np.stack([np.ones(len(idx)), seen[idx].astype(float), eo_[idx]], 1)
                coef = np.linalg.lstsq(X, gain[idx], rcond=None)[0]
                aw, ao = np.abs(ew.mean(0)), np.abs(eo_)
                return {'mean_with': w[:, idx].mean(), 'mean_without': o[:, idx].mean(),
                        'change_seen': gain[s].mean(), 'change_unseen': gain[u].mean(),
                        'recall_effect': gain[s].mean() - gain[u].mean(),
                        'change_recapture': gain[idx[recap[idx]]].mean() if recap[idx].any() else np.nan,
                        'change_novel': gain[idx[novel[idx]]].mean() if novel[idx].any() else np.nan,
                        'recall_effect_novel_only': gain[s].mean() - gain[idx[novel[idx]]].mean() if novel[idx].any() else np.nan,
                        'abs_error_with_seen': aw[s].mean(), 'abs_error_without_seen': ao[s].mean(),
                        'abs_error_with_unseen': aw[u].mean(), 'abs_error_without_unseen': ao[u].mean(),
                        'abs_error_change_seen_minus_unseen': (aw - ao)[s].mean() - (aw - ao)[u].mean(),
                        'abs_error_change_seen': (aw - ao)[s].mean(),
                        'abs_error_change_recapture': (aw - ao)[idx[recap[idx]]].mean() if recap[idx].any() else np.nan,
                        'abs_error_change_novel': (aw - ao)[idx[novel[idx]]].mean() if novel[idx].any() else np.nan,
                        'gain_seen_adjusted_for_overexposure': coef[1]}
            point = stats(W, O, Ew, Eo, np.arange(len(files)))
            draws = []
            for _ in range(args.n):
                idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
                a, b = rng.integers(0, len(W), len(W)), rng.integers(0, len(O), len(O))
                d = stats(W[a], O[b], Ew[a], Eo[b], idx)
                if d is not None:
                    draws.append(d)
            r = res[key] = {k: {'estimate': float(v), 'ci95': [float(np.nanpercentile([d[k] for d in draws], q)) for q in (2.5, 97.5)]}
                            for k, v in point.items()}
            per_run = lambda m: [float(x) for x in (W[:, m].mean(1) - O[:, m].mean(1))]
            r['per_run_change'] = {'seen': per_run(seen), 'recapture': per_run(recap), 'novel': per_run(novel)}
            r['per_run_mean_with'] = W.mean(1).tolist()
            r['per_run_mean_without'] = O.mean(1).tolist()
            f = lambda k: f"{r[k]['estimate']:+.2f} [{r[k]['ci95'][0]:+.2f}, {r[k]['ci95'][1]:+.2f}]"
            print(f"{ckpt:8s} {key:11s} ({len(runs)} runs per arm) mean with {point['mean_with']:.2f} / without "
                  f"{point['mean_without']:.2f}; change seen {f('change_seen')}, unseen {f('change_unseen')}; "
                  f"recall effect {f('recall_effect')}; re-captures {f('change_recapture')}, novel {f('change_novel')}, "
                  f"seen minus novel {f('recall_effect_novel_only')}; per run {r['per_run_change']}")
            if key == 'psnr':
                print(f"    |log exposure error| seen {point['abs_error_with_seen']:.3f} / {point['abs_error_without_seen']:.3f}, "
                      f"unseen {point['abs_error_with_unseen']:.3f} / {point['abs_error_without_unseen']:.3f} (with / without); "
                      f"change seen minus unseen {f('abs_error_change_seen_minus_unseen')}; gain adjusted for "
                      f"overexposure {f('gain_seen_adjusted_for_overexposure')}; change of |error| on the 86 "
                      f"{f('abs_error_change_seen')}, the 5 re-captures {f('abs_error_change_recapture')}, the 9 novel "
                      f"{f('abs_error_change_novel')}")
    if args.output:
        with open(args.output, 'w') as fh:
            json.dump(out, fh, indent=1)


if __name__ == '__main__':
    main()
