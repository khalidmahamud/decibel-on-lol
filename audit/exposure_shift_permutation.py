#!/usr/bin/env python
"""Is the LOLv2-Real exposure shift (test references darker than training references) plausible under a random
scene-level split, and where does it come from?

  observed     mean luminance (Rec. 601 luma) of the 100 test references minus that of the 689 training references;
  permutation  the same statistic for random test sets drawn as whole scenes from all LOLv2-Real scenes (training and
               test together), (a) as many scenes as the real test set, (b) scenes added in random order until the
               test set has at least as many pairs as the real one; one-sided p = share of draws at least as dark;
  provenance   the test references split into the 86 pairs that are LOLv1 training pairs and the other 14; and, on
               LOLv1, whether the 86 (every LOLv1 training image of their scenes) are darker than random sets of whole
               LOLv1 training scenes with at least as many pairs.

Scenes: audit/scene_clusters_*_viewpoint.json (thumbnails or reference features), with the thumbnail-only clusters
as a check.

    python audit/exposure_shift_permutation.py --data <LLIE_DATASETS> --output audit/exposure_shift_permutation.json
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def luma(path):
    return float((np.asarray(Image.open(path).convert('RGB'), np.float64) / 255 @ [0.299, 0.587, 0.114]).mean())


def permute(lum, scene, is_test, n_draw, rng):
    """lum, scene, is_test over all images; returns observed shift, and the shifts of random scene-level test sets"""
    ids = np.unique(scene)
    members = {s: np.flatnonzero(scene == s) for s in ids}
    obs = lum[is_test].mean() - lum[~is_test].mean()
    n_scenes, n_pairs = len(np.unique(scene[is_test])), int(is_test.sum())
    tot, cnt = lum.sum(), len(lum)
    ssum = np.array([lum[members[s]].sum() for s in ids])
    scnt = np.array([len(members[s]) for s in ids])
    a, b = np.empty(n_draw), np.empty(n_draw)
    for i in range(n_draw):
        perm = rng.permutation(len(ids))
        t = perm[:n_scenes]
        st, ct = ssum[t].sum(), scnt[t].sum()
        a[i] = st / ct - (tot - st) / (cnt - ct)
        c = np.cumsum(scnt[perm])
        k = int(np.searchsorted(c, n_pairs)) + 1
        t = perm[:k]
        st, ct = ssum[t].sum(), scnt[t].sum()
        b[i] = st / ct - (tot - st) / (cnt - ct)
    return obs, n_scenes, n_pairs, a, b


def describe(obs, draws):
    return {'p_one_sided': float((np.sum(draws <= obs) + 1) / (len(draws) + 1)), 'null_mean': float(draws.mean()),
            'null_sd': float(draws.std()), 'null_q01': float(np.quantile(draws, 0.01)),
            'null_min': float(draws.min())}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--draws', type=int, default=100000)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    rng = np.random.default_rng(0)
    v2 = os.path.join(args.data, 'LOL-v2', 'Real_captured')
    v1 = os.path.join(args.data, 'LOLdataset')
    tr = sorted(os.listdir(os.path.join(v2, 'Train', 'Low')))
    te = sorted(os.listdir(os.path.join(v2, 'Test', 'Low')))
    l_tr = [luma(os.path.join(v2, 'Train', 'Normal', f.replace('low', 'normal'))) for f in tr]
    l_te = [luma(os.path.join(v2, 'Test', 'Normal', f.replace('low', 'normal'))) for f in te]
    lum = np.array(l_tr + l_te)
    is_test = np.array([False] * len(tr) + [True] * len(te))
    out = {'test_mean': float(np.mean(l_te)), 'train_mean': float(np.mean(l_tr)), 'draws': args.draws}
    for tag, fname in (('viewpoint', 'scene_clusters_lolv2_viewpoint.json'), ('thumbnail', 'scene_clusters_lolv2.json')):
        sc = json.load(open(os.path.join(ROOT, 'audit', fname)))['scene']
        scene = np.array([sc[f'train/{f}'] for f in tr] + [sc[f'test/{f}'] for f in te])
        obs, ns, npairs, a, b = permute(lum, scene, is_test, args.draws, rng)
        out[f'lolv2_{tag}'] = {'observed_shift': float(obs), 'n_scenes_total': int(len(np.unique(scene))),
                               'n_test_scenes': ns, 'n_test_pairs': npairs,
                               'same_number_of_scenes': describe(obs, a), 'same_number_of_pairs': describe(obs, b)}
        print(f"LOLv2-Real ({tag}, {len(np.unique(scene))} scenes, {ns} in test): shift {obs:+.3f}; "
              f"random {ns} scenes p {out[f'lolv2_{tag}']['same_number_of_scenes']['p_one_sided']:.5f} "
              f"(null mean {a.mean():+.3f}, sd {a.std():.3f}); >= {npairs} pairs p "
              f"{out[f'lolv2_{tag}']['same_number_of_pairs']['p_one_sided']:.5f}")

    # provenance: the 86 test pairs that are LOLv1 training pairs against the other 14
    split = json.load(open(os.path.join(ROOT, 'audit', 'recall_split_lolv1.json')))
    seen = np.array([f in split['lolv2_test_input_identical'] for f in te])
    l_te = np.array(l_te)
    out['lolv2_test_by_origin'] = {'lolv1_training_pairs': {'n': int(seen.sum()), 'mean': float(l_te[seen].mean())},
                                   'other': {'n': int((~seen).sum()), 'mean': float(l_te[~seen].mean())}}
    print(f"LOLv2-Real test references: {seen.sum()} LOLv1 training pairs mean {l_te[seen].mean():.3f}, "
          f"other {(~seen).sum()} mean {l_te[~seen].mean():.3f}")

    # on LOLv1: are the 86 (whole scenes) darker than random sets of whole LOLv1 training scenes?
    v1_files = sorted(os.listdir(os.path.join(v1, 'our485', 'high')))
    l1 = np.array([luma(os.path.join(v1, 'our485', 'high', f)) for f in v1_files])
    chosen = {m for ms in split['lolv2_test_input_identical'].values() for m in ms}
    in86 = np.array([f in chosen for f in v1_files])
    for tag, fname in (('viewpoint', 'scene_clusters_lolv1_viewpoint.json'), ('thumbnail', 'scene_clusters_lolv1.json')):
        sc = json.load(open(os.path.join(ROOT, 'audit', fname)))['scene']
        scene = np.array([sc[f'train/{f}'] for f in v1_files])
        whole = all(set(np.flatnonzero(scene == s)) <= set(np.flatnonzero(in86)) for s in np.unique(scene[in86]))
        obs, ns, npairs, a, b = permute(l1, scene, in86, args.draws, rng)
        out[f'lolv1_{tag}'] = {'mean_86': float(l1[in86].mean()), 'mean_other': float(l1[~in86].mean()),
                               'n_86': int(in86.sum()), 'the_86_are_whole_scenes': bool(whole),
                               'observed_difference': float(obs), 'n_scenes_86': ns,
                               'same_number_of_scenes': describe(obs, a), 'same_number_of_pairs': describe(obs, b)}
        print(f"LOLv1 ({tag}): the {in86.sum()} (whole scenes: {whole}, {ns} scenes) mean {l1[in86].mean():.3f} against "
              f"{l1[~in86].mean():.3f}, difference {obs:+.3f}; random scene sets p "
              f"{out[f'lolv1_{tag}']['same_number_of_scenes']['p_one_sided']:.5f} / "
              f"{out[f'lolv1_{tag}']['same_number_of_pairs']['p_one_sided']:.5f}")
    json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
