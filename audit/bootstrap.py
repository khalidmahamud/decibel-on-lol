"""Paired bootstrap confidence intervals for the main comparisons whose differences are small.

Images are resampled by scene: the 100 LOLv2-Real test pairs show only 43 distinct scenes (pairs whose references are
identical are one scene), so resampling pairs would overstate the confidence; LOLv1 and LSRW test pairs are one scene
each. DDA-LFNet values are per-image means over the three seeds. 95 % percentile intervals, 10000 resamples.

    python audit/bootstrap.py --lolv2_high <LOL-v2/Real_captured/Test/Normal> --output audit/bootstrap.json
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SC = os.path.join(ROOT, 'audit', 'scalar_control')
RUNS = os.path.join(ROOT, 'kaggle_runs')


def scene_groups(high_dir, files):
    """scene index per file: references identical as 64x64 grey thumbnails (mean abs. difference < 0.05)"""
    from PIL import Image
    t = {f: np.asarray(Image.open(os.path.join(high_dir, f)).convert('L').resize((64, 64), Image.BILINEAR), np.float32)
         for f in files}
    scene, reps = {}, []
    for f in files:
        for i, r in enumerate(reps):
            if np.abs(t[f] - t[r]).mean() < 0.05:
                scene[f] = i
                break
        else:
            scene[f] = len(reps)
            reps.append(f)
    return scene


def boot(diff, groups, n=10000, seed=0):
    """mean of the per-image differences and its 95 % CI, resampling groups (scenes) with replacement"""
    rng = np.random.default_rng(seed)
    diff, groups = np.asarray(diff, float), np.asarray(groups)
    ids = np.unique(groups)
    sums = np.array([diff[groups == g].sum() for g in ids])
    counts = np.array([(groups == g).sum() for g in ids])
    pick = rng.integers(0, len(ids), size=(n, len(ids)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    return {'mean': float(diff.mean()), 'ci95': [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            'n_images': int(len(diff)), 'n_scenes': int(len(ids))}


def per_image_csv(path, key='psnr'):
    with open(path) as fh:
        return {r['file'].replace('low', '').replace('normal', ''): float(r[key]) for r in csv.DictReader(fh)}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--lolv2_high', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    out = {}

    # LOLv2-Real test: DDA-LFNet-C vs DDA-LFNet, DDA-LFNet vs retrained Retinexformer (validation-selected and final)
    seeds = {'A': [('run7a', 42), ('run7b', 123), ('run7b', 456)], 'C': [('run7a', 42), ('run7b', 123), ('run7b', 456)]}
    per = {}
    for name, cfg in (('A', 'lolv2_real'), ('C', 'lolv2_real_tf_anneal')):
        runs = [per_image_csv(f'{RUNS}/{r}/results/{cfg}_seed{s}_per_image.csv') for r, s in seeds[name]]
        per[name] = {f: np.mean([run[f] for run in runs]) for f in runs[0]}
    rf_val = per_image_csv(f'{RUNS}/run12c/retrained/retinexformer_retrained_lolv2_real_per_image.csv')
    files = sorted(per['A'])
    highs = sorted(os.listdir(args.lolv2_high))
    by_id = {h.replace('normal', ''): h for h in highs}
    scene = scene_groups(args.lolv2_high, [by_id[f] for f in files])
    groups = [scene[by_id[f]] for f in files]
    out['lolv2_C_minus_A_psnr'] = boot([per['C'][f] - per['A'][f] for f in files], groups)
    out['lolv2_A_minus_retinexformer_val_psnr'] = boot([per['A'][f] - rf_val[f] for f in files], groups)

    # brightness control: native control minus gamma after the fact, and minus gain (GT-mean), per image
    for model in ('A', 'C'):
        for sets, label in ((['lolv1'], 'lolv1'), (['lsrw_Nikon', 'lsrw_Huawei'], 'lsrw')):
            rows = []
            for s in sets:
                with open(os.path.join(SC, f'{s}_{model}.json')) as fh:
                    ck = json.load(fh)['per_checkpoint']
                for i in range(len(ck[0]['rows'])):
                    rows.append({k: np.mean([c['rows'][i][k] for c in ck])
                                 for k in ('native_psnr', 'post_gamma_psnr', 'auto_psnr_gtmean')})
            g = np.arange(len(rows))
            out[f'{label}_{model}_native_minus_gamma_psnr'] = boot([r['native_psnr'] - r['post_gamma_psnr'] for r in rows], g)
            out[f'{label}_{model}_native_minus_gain_psnr'] = boot([r['native_psnr'] - r['auto_psnr_gtmean'] for r in rows], g)

    # ablations on the LOLv1 test set (seeds 42, 123, 456; 150 epochs): variant minus its reference, per image
    def lolv1(runs, cfg):
        sets = [per_image_csv(f'{RUNS}/{r}/results/{cfg}_seed{s}_per_image.csv') for r, s in runs]
        return {f: np.mean([p[f] for p in sets]) for f in sets[0]}
    full = lolv1([('run4', 42), ('run7a', 123), ('run7a', 456)], 'lolv1')
    for cfg, part in (('lolv1_curve', 'run18a'), ('lolv1_nogain', 'run18a'), ('lolv1_nochroma', 'run18b'),
                      ('lolv1_nosplit', 'run18a')):
        v = lolv1([('run11', 42), (part, 123), (part, 456)], cfg)
        files = sorted(full)
        out[f'ablation_{cfg}_minus_full_test_psnr'] = boot([v[f] - full[f] for f in files], np.arange(len(files)))
    ema = lolv1([('run8', 42), ('run9', 123), ('run18b', 456)], 'lolv1_ema')
    nodist = lolv1([('run9', 42), ('run9', 123), ('run18b', 456)], 'lolv1_ema_nodist')
    files = sorted(ema)
    out['ablation_ema_nodist_minus_ema_test_psnr'] = boot([nodist[f] - ema[f] for f in files], np.arange(len(files)))

    with open(args.output, 'w') as fh:
        json.dump(out, fh, indent=1)
    for k, v in out.items():
        print(f"{k:42s} {v['mean']:+.2f} dB  [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]  ({v['n_images']} images, "
              f"{v['n_scenes']} scenes)")


if __name__ == '__main__':
    sys.exit(main())
