#!/usr/bin/env python
"""Distances behind the LOLv1 / LOLv2-Real overlap counts (scripts/check_overlap.py criterion: 64 x 64 grayscale
thumbnails, mean absolute difference on a 0-255 scale, identical below 0.05). For each comparison: how many query
images have an identical counterpart, the largest distance among those, and the smallest nearest-neighbour distance
among the others, i.e. how wide the gap is that the threshold falls into.

    python audit/overlap_distances.py --data <LLIE_DATASETS> [--output audit/overlap_distances.json]
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from check_overlap import list_images, thumbnail  # noqa: E402

THRESHOLD = 0.05


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--output')
    args = p.parse_args()
    v1 = os.path.join(args.data, 'LOLdataset')
    v2 = os.path.join(args.data, 'LOL-v2', 'Real_captured')
    d = {'v1 train low': f'{v1}/our485/low', 'v1 train high': f'{v1}/our485/high', 'v1 test low': f'{v1}/eval15/low',
         'v1 test high': f'{v1}/eval15/high', 'v2 train low': f'{v2}/Train/Low', 'v2 test low': f'{v2}/Test/Low',
         'v2 train high': f'{v2}/Train/Normal', 'v2 test high': f'{v2}/Test/Normal'}
    thumbs = {k: np.stack([thumbnail(f) for f in list_images([v])]) for k, v in d.items()}
    comparisons = [('v1 test low', ['v2 train low', 'v2 test low']), ('v1 test high', ['v2 train high', 'v2 test high']),
                   ('v2 test low', ['v1 train low']), ('v2 test high', ['v1 train high']),
                   ('v1 train low', ['v2 train low']), ('v2 test low', ['v2 train low'])]
    out = {'threshold': THRESHOLD, 'comparisons': []}
    for q, refs in comparisons:
        r = np.concatenate([thumbs[k] for k in refs])
        dist = np.array([np.abs(r - t).mean(axis=(1, 2)).min() for t in thumbs[q]])
        ident = dist < THRESHOLD
        row = {'query': q, 'against': refs, 'n': len(dist), 'identical': int(ident.sum()),
               'largest_identical': float(dist[ident].max()) if ident.any() else None,
               'smallest_other': float(dist[~ident].min()) if (~ident).any() else None,
               'nearest_quantiles': {str(k): float(np.quantile(dist, k)) for k in (0, 0.5, 1)}}
        out['comparisons'].append(row)
        print(f"{q:13s} vs {' + '.join(refs):26s}: {row['identical']:3d}/{row['n']} below {THRESHOLD} "
              f"(largest {row['largest_identical']}), smallest other {row['smallest_other']}")
    if args.output:
        json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
