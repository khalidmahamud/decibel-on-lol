"""Paired bootstrap confidence intervals for the comparisons whose differences are small.

Each interval resamples two sources of variation: the test images, by scene (the 100 LOLv2-Real test pairs show
only 43 distinct scenes -- pairs whose references are identical are one scene -- so resampling pairs would overstate
the confidence; on LOLv1, test images 22 and 23 show one scene, audit/scene_clusters_lolv1.json, so its 15 test
pairs are 14 scenes; the 39 LSRW pairs are 39 distinct scenes by the same criterion), and the training seeds of each model (three seeds
drawn with replacement, independently for the two models compared; a model with one run contributes no seed
variation). Resampling n seeds with replacement understates the variance of their mean by the factor (n - 1) / n
(2/3 for three seeds), so each model's per-image seed deviations from the seed mean are first scaled by
sqrt(n / (n - 1)). 95 % percentile intervals, 10000 resamples. ``ci95_uncorrected`` omits that scaling;
``ci95_scenes_only`` resamples scenes of the seed-averaged differences only.

    python audit/bootstrap.py --lolv2_high <LOL-v2/Real_captured/Test/Normal> --output audit/bootstrap.json
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SC = os.path.join(ROOT, 'audit', 'scalar_control')
RUNS = os.path.join(ROOT, 'kaggle_runs')


def lolv1_groups(files):
    """scene index per LOLv1 test file, from the scene clusters of audit/scene_clusters.py"""
    with open(os.path.join(ROOT, 'audit', 'scene_clusters_lolv1.json')) as fh:
        scene = json.load(fh)['scene']
    return np.array([scene[f'test/{f}'] for f in files])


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


def boot(a, b, groups, n=10000, seed=0):
    """mean of a - b and its 95 % CI; a, b: (seeds, images) per-image values of the two models (b may be 0)"""
    rng = np.random.default_rng(seed)
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    groups = np.asarray(groups)
    ids = np.unique(groups)
    onehot = (groups[:, None] == ids[None]).astype(float)                    # (images, scenes)
    counts = onehot.sum(0)
    pick = rng.integers(0, len(ids), size=(n, len(ids)))                     # scenes drawn per resample

    def interval(diff):                                                       # diff: (n or 1, images)
        sums = diff @ onehot                                                  # (n, scenes)
        means = np.take_along_axis(np.broadcast_to(sums, (n, len(ids))), pick, 1).sum(1) / counts[pick].sum(1)
        return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]

    def inflate(x):                                                           # unbiased seed variance of the mean
        return x if len(x) < 2 else x.mean(0) + (x - x.mean(0)) * np.sqrt(len(x) / (len(x) - 1))

    sa = rng.integers(0, len(a), size=(n, len(a)))                            # seeds drawn per resample
    sb = rng.integers(0, len(b), size=(n, len(b)))
    mean_diff = (a.mean(0) - b.mean(0))[None]
    return {'mean': float(mean_diff.mean()), 'ci95': interval(inflate(a)[sa].mean(1) - inflate(b)[sb].mean(1)),
            'ci95_uncorrected': interval(a[sa].mean(1) - b[sb].mean(1)), 'ci95_scenes_only': interval(mean_diff),
            'n_images': int(a.shape[1]), 'n_scenes': int(len(ids)), 'n_seeds': [len(a), len(b)]}


def per_image_csv(path, key='psnr'):
    with open(path) as fh:
        return {r['file'].replace('low', '').replace('normal', ''): float(r[key]) for r in csv.DictReader(fh)}


def runs_csv(runs, cfg, files=None, key='psnr'):
    """(seeds, images) array from the per-image result files of several runs, and the sorted image names"""
    sets = [per_image_csv(f'{RUNS}/{r}/results/{cfg}_seed{s}_per_image.csv', key) for r, s in runs]
    files = files or sorted(sets[0])
    return np.array([[p[f] for f in files] for p in sets]), files


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--lolv2_high', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    out = {}

    # LOLv2-Real test: DDA-LFNet-C vs DDA-LFNet; DDA-LFNet vs retrained Retinexformer (one run each: validation-selected
    # and final checkpoint), on every metric
    seeds = [('run7a', 42), ('run7b', 123), ('run7b', 456)]
    a, files = runs_csv(seeds, 'lolv2_real')
    files_v2 = files
    c, _ = runs_csv(seeds, 'lolv2_real_tf_anneal', files)
    highs = {h.replace('normal', ''): h for h in os.listdir(args.lolv2_high)}
    scene = scene_groups(args.lolv2_high, [highs[f] for f in files])
    groups = [scene[highs[f]] for f in files]
    out['lolv2_C_minus_A_psnr'] = boot(c, a, groups)
    # DDA-LFNet-C minus DDA-LFNet: exposure-conditioned (reference targets supplied) and automatic, selected and final
    seeds_v1 = {'A': [('run4', 42), ('run7a', 123), ('run7a', 456)], 'C': [('run5', 42), ('run7a', 123), ('run7a', 456)]}
    a1, files1 = runs_csv(seeds_v1['A'], 'lolv1')
    g1 = lolv1_groups(files1)
    out['lolv1_C_minus_A_psnr'] = boot(runs_csv(seeds_v1['C'], 'lolv1_tf_anneal', files1)[0], a1, g1)
    out['lolv1_C_minus_A_oracle_psnr'] = boot(runs_csv(seeds_v1['C'], 'lolv1_tf_anneal', files1, 'oracle_psnr')[0],
                                              runs_csv(seeds_v1['A'], 'lolv1', files1, 'oracle_psnr')[0], g1)
    out['lolv2_C_minus_A_oracle_psnr'] = boot(runs_csv(seeds, 'lolv2_real_tf_anneal', files, 'oracle_psnr')[0],
                                              runs_csv(seeds, 'lolv2_real', files, 'oracle_psnr')[0], groups)
    final_csv = lambda runs, cfg, fs: np.array([[per_image_csv(f'{RUNS}/{r}/results_final/{cfg}_final_seed{s}_per_image.csv')[f]
                                                 for f in fs] for r, s in runs])
    try:
        out['lolv1_C_minus_A_final_psnr'] = boot(final_csv(seeds_v1['C'], 'lolv1_tf_anneal', files1),
                                                 final_csv(seeds_v1['A'], 'lolv1', files1), g1)
        out['lolv2_C_minus_A_final_psnr'] = boot(final_csv(seeds, 'lolv2_real_tf_anneal', files),
                                                 final_csv(seeds, 'lolv2_real', files), groups)
    except FileNotFoundError:
        pass
    for tag, name in (('val', 'retinexformer_retrained_lolv2_real'), ('final', 'retinexformer_retrained_final150k_lolv2_real')):
        for key in ('psnr', 'ssim', 'lpips', 'psnr_gtmean'):
            ours, _ = runs_csv(seeds, 'lolv2_real', files, key)
            rf = per_image_csv(f'{RUNS}/run12c/retrained/{name}_per_image.csv', key)
            out[f'lolv2_A_minus_retinexformer_{tag}_{key}'] = boot(ours, [[rf[f] for f in files]], groups)
    # the same rule for both: final checkpoints (no selection), when DDA-LFNet's final checkpoints have been scored
    final = [f'{RUNS}/{r}/results_final/lolv2_real_final_seed{s}_per_image.csv' for r, s in seeds]
    if all(os.path.isfile(f) for f in final):
        for key in ('psnr', 'ssim', 'lpips', 'psnr_gtmean'):
            ours = np.array([[per_image_csv(f, key)[k] for k in files] for f in final])
            rf = per_image_csv(f'{RUNS}/run12c/retrained/retinexformer_retrained_final150k_lolv2_real_per_image.csv', key)
            out[f'lolv2_A_final_minus_retinexformer_final_{key}'] = boot(ours, [[rf[f] for f in files]], groups)
    # baselines retrained under our protocol in notebooks/kaggle_protocol_retrain.ipynb (one run each), scored by
    # scripts/score_outputs.py into kaggle_runs/run24protocol/retrained/scores: HVI-CIDNet without its test-set factor
    # on both test sets, Retinexformer on LOLv1; DDA-LFNet validation-selected against their validation-selected
    # checkpoints, DDA-LFNet final against their final checkpoints
    rt = f'{RUNS}/run24protocol/retrained/scores'
    ours_final = {'lolv1': lambda key: np.array([[per_image_csv(f'{RUNS}/{r}/results_final/lolv1_final_seed{s}_per_image.csv', key)[f]
                                                   for f in files1] for r, s in seeds_v1['A']]),
                  'lolv2_real': lambda key: np.array([[per_image_csv(f, key)[k] for k in files] for f in final])}
    ours_val = {'lolv1': lambda key: runs_csv(seeds_v1['A'], 'lolv1', files1, key)[0],
                'lolv2_real': lambda key: runs_csv(seeds, 'lolv2_real', files, key)[0]}
    for ds, tag, fs, g in (('lolv1', 'lolv1', files1, g1), ('lolv2_real', 'lolv2', files, groups)):
        for method, stems in (('hvi', ('hvi_cidnet_retrained_val_raw', 'hvi_cidnet_retrained_final_raw')),
                              ('retinexformer', ('retinexformer_retrained', 'retinexformer_retrained_final150k'))):
            if ds == 'lolv2_real' and method == 'retinexformer':
                continue                                          # above (run12c)
            for rule, stem in zip(('val', 'final'), stems):
                path = f'{rt}/{stem}_{ds}_per_image.csv'
                if not os.path.isfile(path):
                    continue
                for key in ('psnr', 'ssim', 'lpips', 'psnr_gtmean'):
                    them = per_image_csv(path, key)
                    ours = ours_val[ds](key) if rule == 'val' else ours_final[ds](key)
                    name = f'{tag}_A_minus_{method}_{rule}_{key}' if rule == 'val' else f'{tag}_A_final_minus_{method}_final_{key}'
                    out[name] = boot(ours, [[them[f] for f in fs]], g)
                    # HVI-CIDNet's second run (kaggle_runs/run26hvi2/scores): the plain key then covers both runs,
                    # resampled like seeds, and the key with the suffix _run1 keeps the first run alone
                    second = f'{RUNS}/run26hvi2/scores/{stem.replace("retrained_", "retrained_run2_")}_{ds}_per_image.csv'
                    if method == 'hvi' and os.path.isfile(second):
                        out[f'{name}_run1'] = out[name]
                        more = per_image_csv(second, key)
                        out[name] = boot(ours, [[them[f] for f in fs], [more[f] for f in fs]], g)
    # LOLv2-Real: Retinexformer as three runs (run 1 above; run 2 with the same seed 100, run 3 with seed 200), so that
    # the interval also covers its run-to-run variation (validation-selected and final checkpoints, scored with LPIPS
    # as retinexformer_run{2,3}_{val,final}_lolv2_real)
    rf_runs = {'val': [f'{RUNS}/run12c/retrained/retinexformer_retrained_lolv2_real_per_image.csv'] +
                      [f'{rt}/retinexformer_run{i}_val_lolv2_real_per_image.csv' for i in (2, 3)],
               'final': [f'{RUNS}/run12c/retrained/retinexformer_retrained_final150k_lolv2_real_per_image.csv'] +
                        [f'{rt}/retinexformer_run{i}_final_lolv2_real_per_image.csv' for i in (2, 3)]}
    for rule, paths in rf_runs.items():
        if not all(os.path.isfile(f) for f in paths):
            continue
        for key in ('psnr', 'ssim', 'lpips', 'psnr_gtmean'):
            them = [per_image_csv(f, key) for f in paths]
            ours = ours_val['lolv2_real'](key) if rule == 'val' else ours_final['lolv2_real'](key)
            name = f'lolv2_A_minus_retinexformer3_val_{key}' if rule == 'val' else f'lolv2_A_final_minus_retinexformer3_final_{key}'
            out[name] = boot(ours, [[t[f] for f in files] for t in them], groups)
            # the same with two seeds: runs 1 and 2 share the official seed 100 and differ only by GPU nondeterminism,
            # so their per-image mean is one seed, run 3 (seed 200) the other
            seed100 = [(them[0][f] + them[1][f]) / 2 for f in files]
            out[name.replace('retinexformer3', 'retinexformer2s')] = boot(ours, [seed100, [them[2][f] for f in files]], groups)

    # brightness control: native control minus gamma after the fact, and minus gain (GT-mean), per seed and image
    for model in ('A', 'C'):
        for sets, label in ((['lolv1'], 'lolv1'), (['lsrw_Nikon', 'lsrw_Huawei'], 'lsrw')):
            per_seed, names = None, []
            for s in sets:
                with open(os.path.join(SC, f'{s}_{model}.json')) as fh:
                    ck = json.load(fh)['per_checkpoint']
                names += [r['file'] for r in ck[0]['rows']]
                block = {k: np.array([[r[k] for r in c['rows']] for c in ck])
                         for k in ('native_psnr', 'post_gamma_psnr', 'auto_psnr_gtmean')}
                per_seed = block if per_seed is None else {k: np.concatenate([per_seed[k], v], 1) for k, v in block.items()}
            g = lolv1_groups(names) if label == 'lolv1' else np.arange(per_seed['native_psnr'].shape[1])
            # the three quantities come from the same checkpoint, so seeds are resampled jointly (b = 0)
            out[f'{label}_{model}_native_minus_gamma_psnr'] = boot(per_seed['native_psnr'] - per_seed['post_gamma_psnr'], 0 * g, g)
            out[f'{label}_{model}_native_minus_gain_psnr'] = boot(per_seed['native_psnr'] - per_seed['auto_psnr_gtmean'], 0 * g, g)

    # brightness control by search: one-number global stage minus the full model, both rendered at the reference
    # brightness through their own gamma (audit/scalar_control.py)
    # with the seeds 789 and 1011 of both (files *_v20.json) when available; suffix _3seeds: the original three seeds
    def control_rows(path, key, files_=None):
        cps = json.load(open(path))['per_checkpoint']
        files_ = files_ or [r['file'] for r in cps[0]['rows']]
        return np.array([[{r['file']: r[key] for r in c['rows']}[f] for f in files_] for c in cps]), files_
    for sets, label in ((['lolv1'], 'lolv1'), (['lsrw_Nikon', 'lsrw_Huawei'], 'lsrw')):
        if not all(os.path.isfile(os.path.join(SC, f'{s}_{m}.json')) for s in sets for m in ('gamma', 'A')):
            continue
        add = all(os.path.isfile(os.path.join(SC, f'{s}_{m}_v20.json')) for s in sets for m in ('gamma', 'A'))
        for key in ('native_psnr', 'native_ssim', 'native_lpips', 'native_delta_e2000'):
            for suffix, use in (('', add), ('_3seeds', False)):
                if suffix == '' and not add:
                    continue
                arr = {}
                for m in ('gamma', 'A'):
                    blocks = []
                    for s in sets:
                        base, fl = control_rows(os.path.join(SC, f'{s}_{m}.json'), key)
                        if use:
                            base = np.concatenate([base, control_rows(os.path.join(SC, f'{s}_{m}_v20.json'), key, fl)[0]], 0)
                        blocks.append(base)
                    arr[m] = np.concatenate(blocks, 1)
                g_ = lolv1_groups(fl) if label == 'lolv1' else np.arange(arr['A'].shape[1])
                d = arr['gamma'].mean(1) - arr['A'].mean(1)
                out[f'{label}_gammastage_minus_A_{key}{suffix}'] = dict(
                    boot(arr['gamma'], arr['A'], g_), per_seed=d.tolist(), n_negative=int((d < 0).sum()), n_pairs=len(d))

    # same-information control (audit/distribution_control.py): reference targets supplied in the model minus
    # histogram matching after the fact; the chroma transform switched off at test time minus the automatic output
    for label in ('lolv1', 'lolv2'):
        path = os.path.join(ROOT, 'audit', f'distribution_control_{label}.json')
        if not os.path.isfile(path):
            continue
        with open(path) as fh:
            dc = json.load(fh)
        g = None
        if label == 'lolv2':
            g = [scene[highs[r['file'].replace('normal', '')]] for r in dc[0]['rows']]
        for model, sl in (('A', slice(0, 3)), ('C', slice(3, 6))):
            ck = dc[sl]
            if len(ck) < 3:
                continue
            arr = lambda k: np.array([[r[k] for r in c['rows']] for c in ck])
            gg = g if g is not None else lolv1_groups([r['file'] for r in ck[0]['rows']])
            zero = np.zeros((1, len(gg)))
            for name, a_key, b_key in (('oracle_full_minus_post_hist64_chroma', 'oracle_full', 'post_hist64_chroma'),
                                       ('oracle_lum_minus_post_hist64', 'oracle_lum', 'post_hist64'),
                                       ('chroma_off_minus_auto', 'chroma_off', 'auto')):
                for metric in ('psnr', 'ssim', 'lpips'):
                    out[f'{label}_{model}_{name}_{metric}'] = boot(arr(f'{a_key}_{metric}') - arr(f'{b_key}_{metric}'), zero, gg)

    # ablations on the LOLv1 test set (seeds 42, 123, 456; 150 epochs): variant minus its reference
    full, files = runs_csv([('run4', 42), ('run7a', 123), ('run7a', 456)], 'lolv1')
    g = lolv1_groups(files)
    for cfg, part in (('lolv1_curve', 'run18a'), ('lolv1_nogain', 'run18a'), ('lolv1_nochroma', 'run18b'),
                      ('lolv1_nosplit', 'run18a')):
        v, _ = runs_csv([('run11', 42), (part, 123), (part, 456)], cfg, files)
        out[f'ablation_{cfg}_minus_full_test_psnr'] = boot(v, full, g)
        if cfg != 'lolv1_curve':
            out[f'ablation_{cfg}_minus_full_test_oracle_psnr'] = boot(
                runs_csv([('run11', 42), (part, 123), (part, 456)], cfg, files, 'oracle_psnr')[0],
                runs_csv([('run4', 42), ('run7a', 123), ('run7a', 456)], 'lolv1', files, 'oracle_psnr')[0], g)
    ema, _ = runs_csv([('run8', 42), ('run9', 123), ('run18b', 456)], 'lolv1_ema', files)
    nodist, _ = runs_csv([('run9', 42), ('run9', 123), ('run18b', 456)], 'lolv1_ema_nodist', files)
    out['ablation_ema_nodist_minus_ema_test_psnr'] = boot(nodist, ema, g)
    out['ablation_ema_nodist_minus_ema_test_oracle_psnr'] = boot(
        runs_csv([('run9', 42), ('run9', 123), ('run18b', 456)], 'lolv1_ema_nodist', files, 'oracle_psnr')[0],
        runs_csv([('run8', 42), ('run9', 123), ('run18b', 456)], 'lolv1_ema', files, 'oracle_psnr')[0], g)
    # global stage: one-number stage and direct curve against the full model, selected and final-epoch checkpoints,
    # with the additional seeds of audit/PROTOCOL_five_seeds.md when available (run20, run21*)
    def extra(cfg, seeds=(789, 1011, 1213, 1415, 1617, 1819, 2021)):
        found = []
        for s in seeds:
            hits = sorted(glob.glob(f'{RUNS}/run2*/results/{cfg}_seed{s}_per_image.csv'))
            if hits:
                found.append((hits[0].split(os.sep)[-3], s))
        return found
    seeds_of = {'lolv1': [('run4', 42), ('run7a', 123), ('run7a', 456)],
                'lolv1_gamma': [('run19', 42), ('run19', 123), ('run19', 456)],
                'lolv1_curve': [('run11', 42), ('run18a', 123), ('run18a', 456)]}
    def seed_matched(v, ref, runs_v, runs_ref):
        """per-seed mean differences of seed-matched pairs (sign test of the protocol)"""
        sv, sr = [s for _, s in runs_v], [s for _, s in runs_ref]
        d = [float(v[sv.index(s)].mean() - ref[sr.index(s)].mean()) for s in sv if s in sr]
        return {'per_seed': d, 'n_negative': sum(x < 0 for x in d), 'n_pairs': len(d)}
    fin = lambda c, runs, key: np.array([[per_image_csv(f'{RUNS}/{r}/results_final/{c}_final_seed{s}_per_image.csv', key)[f]
                                          for f in files] for r, s in runs])
    for cfg in ('lolv1_gamma', 'lolv1_curve'):
        for key in ('psnr', 'ssim', 'lpips', 'psnr_gtmean', 'delta_e2000'):
            # all seeds available (primary, five seeds) and the original three seeds (suffix _3seeds)
            for suffix, add in (('', True), ('_3seeds', False)):
                runs_ref = seeds_of['lolv1'] + (extra('lolv1') if add else [])
                runs_v = seeds_of[cfg] + (extra(cfg) if add else [])
                ref, _ = runs_csv(runs_ref, 'lolv1', files, key)
                v, _ = runs_csv(runs_v, cfg, files, key)
                out[f'global_{cfg}_minus_full_selected_{key}{suffix}'] = dict(boot(v, ref, g), **seed_matched(v, ref, runs_v, runs_ref))
                try:
                    vf, rf = fin(cfg, runs_v, key), fin('lolv1', runs_ref, key)
                    out[f'global_{cfg}_minus_full_final_{key}{suffix}'] = dict(boot(vf, rf, g), **seed_matched(vf, rf, runs_v, runs_ref))
                except FileNotFoundError:
                    pass
    for cfg in ('lolv1_gamma', 'lolv1_detach'):          # second review (v19), when available
        if os.path.isfile(f'{RUNS}/run19/results/{cfg}_seed42_per_image.csv'):
            for key in ('psnr', 'ssim', 'lpips', 'psnr_gtmean', 'delta_e2000'):
                f_, _ = runs_csv([('run4', 42), ('run7a', 123), ('run7a', 456)], 'lolv1', files, key)
                v, _ = runs_csv([('run19', 42), ('run19', 123), ('run19', 456)], cfg, files, key)
                out[f'ablation_{cfg}_minus_full_test_{key}'] = boot(v, f_, g)

    # fourth review (v21), when available. Scene-disjoint validation (sdval: the 24 validation pairs share no scene
    # with the training pairs) and training without the 21 pairs that re-capture LOLv1 test scenes (sdtrain), against
    # each other and against the standard split; the test images whose scene has training re-captures and the
    # others separately
    three = lambda run: [(run, 42), (run, 123), (run, 456)]
    finals = lambda runs, cfg, fs, key='psnr': np.array([[per_image_csv(
        f'{RUNS}/{r}/results_final/{cfg}_final_seed{s}_per_image.csv', key)[f] for f in fs] for r, s in runs])
    keys4 = ('psnr', 'ssim', 'lpips', 'psnr_gtmean')
    if os.path.isfile(f'{RUNS}/run21g1/results/lolv1_sdtrain_seed42_per_image.csv'):
        with open(os.path.join(ROOT, 'audit', 'scene_clusters_lolv1.json')) as fh:
            sc = json.load(fh)['scene']
        train_scenes = {v for k, v in sc.items() if k.startswith('train/')}
        recap = np.array([sc[f'test/{f}'] in train_scenes for f in files1])
        out['_lolv1_test_images_with_training_recaptures'] = [f for f, r in zip(files1, recap) if r]   # not an interval
        with open(os.path.join(ROOT, 'audit', 'scene_clusters_lolv1_viewpoint.json')) as fh:
            vp = json.load(fh)
        with open(os.path.join(ROOT, 'audit', 'scene_clusters_lolv1.json')) as fh:
            old = json.load(fh)
        g1_train = set(old['scene_disjoint_train']) | set(old['scene_disjoint_validation'])
        vp_train = {}
        for k, v in vp['scene'].items():
            if k.startswith('train/'):
                vp_train.setdefault(v, []).append(k[len('train/'):])
        removed_all = np.array([bool(vp_train.get(vp['scene'][f'test/{f}'])) and
                                not (set(vp_train[vp['scene'][f'test/{f}']]) & g1_train) for f in files1])
        out['_lolv1_test_images_with_all_recaptures_removed_in_g1'] = [f for f, r in zip(files1, removed_all) if r]
        std = seeds_v1['A']
        for key in keys4:
            for tag, get in (('selected', lambda runs, cfg: runs_csv(runs, cfg, files1, key)[0]),
                             ('final', lambda runs, cfg: finals(runs, cfg, files1, key))):
                sdt, sdv, ref = get(three('run21g1'), 'lolv1_sdtrain'), get(three('run21g1'), 'lolv1_sdval'), get(std, 'lolv1')
                out[f'lolv1_sdtrain_minus_sdval_{tag}_{key}'] = boot(sdt, sdv, g1)
                out[f'lolv1_sdval_minus_standard_{tag}_{key}'] = boot(sdv, ref, g1)
                out[f'lolv1_sdtrain_minus_standard_{tag}_{key}'] = boot(sdt, ref, g1)
                for part, mask in (('recaptured', recap), ('novel', ~recap)):
                    out[f'lolv1_sdtrain_minus_sdval_{tag}_{key}_{part}'] = boot(sdt[:, mask], sdv[:, mask], g1[mask])
                # with the viewpoint clusters (audit/scene_clusters.py --deep 0.95), the removal missed three
                # re-captures (training 81 and 82 of test 79, 494 of test 493): the test images whose re-captures were
                # all removed against the other three (79, 493 with re-captures still in training; 179 novel)
                for part, mask in (('allremoved', removed_all), ('notremoved', ~removed_all)):
                    out[f'lolv1_sdtrain_minus_sdval_{tag}_{key}_{part}'] = boot(sdt[:, mask], sdv[:, mask], g1[mask])
    if os.path.isfile(f'{RUNS}/run21g2/results/lolv2_real_sdval_seed42_per_image.csv'):
        for key in keys4:
            out[f'lolv2_sdval_minus_standard_selected_{key}'] = boot(runs_csv(three('run21g2'), 'lolv2_real_sdval', files_v2, key)[0],
                                                                     runs_csv(seeds, 'lolv2_real', files_v2, key)[0], groups)
            out[f'lolv2_sdval_minus_standard_final_{key}'] = boot(finals(three('run21g2'), 'lolv2_real_sdval', files_v2, key),
                                                                  finals(seeds, 'lolv2_real', files_v2, key), groups)
    # zero-mean luminance correction (DDA-LFNet-C with the mean of dY removed) minus DDA-LFNet-C
    if os.path.isfile(f'{RUNS}/run21h/results/lolv1_tf_anneal_zmdy_seed42_per_image.csv'):
        for key in keys4 + ('oracle_psnr',):
            out[f'lolv1_zmdy_minus_C_selected_{key}'] = boot(runs_csv(three('run21h'), 'lolv1_tf_anneal_zmdy', files1, key)[0],
                                                             runs_csv(seeds_v1['C'], 'lolv1_tf_anneal', files1, key)[0], g1)
            if key != 'oracle_psnr':
                out[f'lolv1_zmdy_minus_C_final_{key}'] = boot(finals(three('run21h'), 'lolv1_tf_anneal_zmdy', files1, key),
                                                              finals(seeds_v1['C'], 'lolv1_tf_anneal', files1, key), g1)
    # component ablations on LOLv2-Real (three seeds each; seeds are spread over the parts F1-F3, all in run21f)
    for cfg in ('lolv2_real_curve', 'lolv2_real_gamma', 'lolv2_real_nosplit', 'lolv2_real_nogain'):
        if not os.path.isfile(f'{RUNS}/run21f/results/{cfg}_seed456_per_image.csv'):
            continue
        for key in keys4 + ('delta_e2000', 'oracle_psnr'):
            if key == 'oracle_psnr' and cfg.endswith('_curve'):
                continue
            out[f'v2ablation_{cfg}_minus_full_selected_{key}'] = boot(runs_csv(three('run21f'), cfg, files_v2, key)[0],
                                                                      runs_csv(seeds, 'lolv2_real', files_v2, key)[0], groups)
            if key != 'oracle_psnr':
                out[f'v2ablation_{cfg}_minus_full_final_{key}'] = boot(finals(three('run21f'), cfg, files_v2, key),
                                                                       finals(seeds, 'lolv2_real', files_v2, key), groups)

    with open(args.output, 'w') as fh:
        json.dump(out, fh, indent=1)
    for k, v in out.items():
        if k.startswith('_'):
            print(k, v)
            continue
        print(f"{k:48s} {v['mean']:+.3f}  [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  uncorrected "
              f"[{v['ci95_uncorrected'][0]:+.3f}, {v['ci95_uncorrected'][1]:+.3f}]  scenes only "
              f"[{v['ci95_scenes_only'][0]:+.3f}, {v['ci95_scenes_only'][1]:+.3f}]  ({v['n_images']} images, "
              f"{v['n_scenes']} scenes, seeds {v['n_seeds']})")


if __name__ == '__main__':
    sys.exit(main())
