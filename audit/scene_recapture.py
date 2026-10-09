"""Re-captured scenes in LOLv1 and whether they explain how well networks track the reference exposure.

Each query input (the validation split used for checkpoint selection, and the test set) is matched to its nearest
training input by the mean squared difference of brightness-normalised 24 x 36 RGB thumbnails (mean scaled to 0.45).
A query is a re-capture of a training scene when that distance is below 0.01; re-captures are typically the
neighbouring file (test 22 / training 21), the remaining queries are 0.03 or more away. Scene recall is then
tested directly: the reference brightness of the nearest training scene is used as the prediction of the query's
reference brightness (R^2 of the mean luminance and of its logarithm, RMS log error).

    python audit/scene_recapture.py --data <LLIE_DATASETS> --output audit/scene_recapture.json
    python audit/scene_recapture.py --data <LLIE_DATASETS> --dataset lolv2_real --output audit/scene_recapture_lolv2.json

On LOLv2-Real the same criterion is applied between its training and test inputs (its test set repeats scenes with
different input exposures; the thumbnails are brightness-normalised, so those count as one scene).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ddalfnet.data import find_pairs, load_rgb, to_tensor  # noqa: E402
from ddalfnet.data.datasets import split_train_val  # noqa: E402

THRESHOLD = 0.01


def thumbnail(path):
    x = to_tensor(load_rgb(path))[None]
    x = x / x.mean().clamp_min(1e-3) * 0.45
    return F.interpolate(x.clamp(0, 1), size=(24, 36), mode='area').flatten().numpy()


def luminance(path):
    y = to_tensor(load_rgb(path))
    return float((0.299 * y[0] + 0.587 * y[1] + 0.114 * y[2]).mean())


def r2(pred, ref):
    return float(1 - ((pred - ref) ** 2).sum() / ((ref - ref.mean()) ** 2).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--dataset', default='lolv1', choices=['lolv1', 'lolv2_real'])
    args = p.parse_args()
    if args.dataset == 'lolv1':
        root = os.path.join(args.data, 'LOLdataset')
        train, val = split_train_val(find_pairs(root, 'our485/low', 'our485/high'), 0.05, 0)
        test = find_pairs(root, 'eval15/low', 'eval15/high')
    else:
        root = os.path.join(args.data, 'LOL-v2', 'Real_captured')
        train, val = split_train_val(find_pairs(root, 'Train/Low', 'Train/Normal'), 0.05, 0)
        test = find_pairs(root, 'Test/Low', 'Test/Normal')
    feats = np.stack([thumbnail(lo) for lo, _ in train])
    lum = np.array([luminance(hi) for _, hi in train])
    out = {'threshold': THRESHOLD}
    for split, pairs in (('validation', val), ('test', test)):
        q = np.stack([thumbnail(lo) for lo, _ in pairs])
        ref = np.array([luminance(hi) for _, hi in pairs])
        d = ((q[:, None] - feats[None]) ** 2).mean(-1)
        nn = d.argmin(1)
        recalled = lum[nn]
        recap = d.min(1) < THRESHOLD
        rel = recalled / ref - 1
        out[split] = {
            'n': len(pairs), 'recaptures': int(recap.sum()),
            'recaptures_within_5pct_brightness': int((recap & (np.abs(rel) <= 0.05)).sum()),
            'recall_r2': r2(recalled, ref), 'recall_r2_log': r2(np.log(recalled), np.log(ref)),
            'recall_rms_log_error': float(np.sqrt(np.mean(np.log(recalled / ref) ** 2))),
            'recall_r2_log_recaptures_only': r2(np.log(recalled[recap]), np.log(ref[recap])),
            'rows': [{'file': os.path.basename(lo), 'nearest_training': os.path.basename(train[j][0]),
                      'distance': float(d[i, j]), 'recapture': bool(recap[i]), 'reference_luminance': float(ref[i]),
                      'nearest_reference_luminance': float(lum[j])} for i, ((lo, _), j) in enumerate(zip(pairs, nn))],
        }
        s = out[split]
        # how well the threshold separates: the largest re-capture distance and the smallest other distance
        dm = np.sort(d.min(1))
        s['nearest_distance_quantiles'] = {str(q): float(np.quantile(dm, q)) for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)}
        s['largest_recapture_distance'] = float(dm[dm < THRESHOLD].max()) if recap.any() else None
        s['smallest_other_distance'] = float(dm[dm >= THRESHOLD].min()) if (~recap).any() else None
        print(f"{split:10s} nearest-distance: largest below the threshold {s['largest_recapture_distance']}, "
              f"smallest above it {s['smallest_other_distance']}")
        print(f"{split:10s} {s['recaptures']}/{s['n']} re-captures ({s['recaptures_within_5pct_brightness']} within 5 % "
              f"reference brightness); scene recall: R^2 {s['recall_r2']:+.2f}, R^2 (log) {s['recall_r2_log']:+.2f}, "
              f"RMS log error {s['recall_rms_log_error']:.3f}; re-captures only R^2 (log) "
              f"{s['recall_r2_log_recaptures_only']:+.2f}")
    with open(args.output, 'w') as fh:
        json.dump(out, fh, indent=1)


if __name__ == '__main__':
    main()
