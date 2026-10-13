#!/usr/bin/env python
"""Training lists for the recall test with retraining: LOLv1 without the pairs that are LOLv2-Real test pairs.

86 LOLv1 training pairs are LOLv2-Real test pairs (identical inputs; identical references). The check below
confirms that they are also every LOLv1 training image of the LOLv2-Real test scenes (scene clusters of
audit/scene_clusters_lolv1.json) and every LOLv1 training pair whose reference is identical to a LOLv2-Real test
reference, so a model trained without them has seen none of the 100 LOLv2-Real test scenes. Two arms differ only in
these pairs (configs/lolv1_v2val.yaml with them, configs/lolv1_nov2test.yaml without), with one validation split:
the standard one (val_fraction 0.05, split_seed 0) minus the 4 of the 86 pairs it contains.

Identity: mean absolute difference of 64 x 64 grey thumbnails below 0.05 (of 255); identical files give 0 (the
script prints the nearest non-identical distance, 0.11).

    python audit/recall_split.py --data <LLIE_DATASETS> --output audit/recall_split_lolv1.json
"""
import argparse
import collections
import json
import os
import random

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def grey_thumb(path):
    return np.asarray(Image.open(path).convert('L').resize((64, 64), Image.BILINEAR), np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    v1 = os.path.join(args.data, 'LOLdataset')
    v2 = os.path.join(args.data, 'LOL-v2', 'Real_captured', 'Test')
    key = lambda f: int(os.path.splitext(f)[0])
    train = sorted(os.listdir(os.path.join(v1, 'our485', 'low')), key=key)
    # the standard validation split of ddalfnet.data.datasets.split_train_val (pairs in sorted file-name order)
    order = list(range(len(train)))
    names = sorted(train)
    random.Random(0).shuffle(order)
    val = {names[i] for i in order[:max(1, round(len(names) * 0.05))]}

    low = np.stack([grey_thumb(os.path.join(v1, 'our485', 'low', f)) for f in train])
    high = np.stack([grey_thumb(os.path.join(v1, 'our485', 'high', f)) for f in train])
    test_low = np.stack([grey_thumb(os.path.join(v1, 'eval15', 'low', f)) for f in sorted(os.listdir(os.path.join(v1, 'eval15', 'low')))])
    test_names = sorted(os.listdir(os.path.join(v1, 'eval15', 'low')))
    inputs, refs, v1test, nearest_other = {}, {}, {}, []
    for f in sorted(os.listdir(os.path.join(v2, 'Low'))):
        lo = grey_thumb(os.path.join(v2, 'Low', f))
        hi = grey_thumb(os.path.join(v2, 'Normal', f.replace('low', 'normal')))
        dl, dh = np.abs(low - lo).mean((1, 2)), np.abs(high - hi).mean((1, 2))
        inputs[f] = [train[i] for i in np.flatnonzero(dl < 0.05)]
        refs[f] = [train[i] for i in np.flatnonzero(dh < 0.05)]
        nearest_other.append(float(np.sort(dl)[1] if inputs[f] else dl.min()))
        dt = np.abs(test_low - lo).mean((1, 2))
        if dt.min() < 0.05:
            v1test[f] = test_names[int(dt.argmin())]
    removed = sorted({m for v in inputs.values() for m in v}, key=key)

    # checks: references, and the scene clusters
    assert {m for v in refs.values() for m in v} <= set(removed)
    sc = json.load(open(os.path.join(ROOT, 'audit', 'scene_clusters_lolv1.json')))['scene']
    members = collections.defaultdict(set)
    for k, s in sc.items():
        members[s].add(k)
    scenes = {sc['train/' + m] for m in removed} | {sc['test/' + t] for t in v1test.values()}
    in_scenes = sorted({k[len('train/'):] for s in scenes for k in members[s] if k.startswith('train/')}, key=key)
    assert in_scenes == removed, set(in_scenes) ^ set(removed)

    out = {'description': __doc__.split('\n\n')[1].replace('\n', ' '),
           'removed': removed,
           'validation': sorted(val - set(removed), key=key),
           'train_without_v2test': sorted(set(train) - set(removed) - val, key=key),
           'standard_validation_in_removed': sorted(val & set(removed), key=key),
           'lolv2_test_input_identical': {f: v for f, v in inputs.items() if v},
           'lolv2_test_reference_identical': {f: v for f, v in refs.items() if v},
           'lolv2_test_input_is_lolv1_test': v1test,
           'n_lolv2_test_scenes_in_lolv1': len(scenes)}
    print(f"removed {len(removed)} (in {len(scenes)} scenes), validation {len(out['validation'])}, "
          f"training without them {len(out['train_without_v2test'])}; LOLv2-Real test inputs identical to a LOLv1 "
          f"training input {len(out['lolv2_test_input_identical'])}, references identical to a LOLv1 training reference "
          f"{len(out['lolv2_test_reference_identical'])}, inputs that are LOLv1 test inputs {len(v1test)}; "
          f"nearest non-identical thumbnail distance {min(nearest_other):.2f}")
    with open(args.output, 'w') as fh:
        json.dump(out, fh, indent=1)


if __name__ == '__main__':
    main()
