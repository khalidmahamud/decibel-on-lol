#!/usr/bin/env python
"""Exact-identity check of the LOLv1 / LOLv2-Real overlap counts: the comparisons of audit/overlap_distances.py,
with images counted as identical when their decoded pixels are equal (SHA-256 of the RGB uint8 array) and, separately,
when their files are byte-identical, against the thumbnail criterion (64 x 64 grayscale, mean absolute difference
below 0.05 on a 0-255 scale). Also checks that each LOLv2-Real test pair counted as a LOLv1 training pair
(audit/recall_split_lolv1.json) matches that pair exactly.

    python audit/overlap_hashes.py --data <LLIE_DATASETS> [--output audit/overlap_hashes.json]
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from check_overlap import list_images  # noqa: E402


def pixel_hash(path):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(Image.open(path).convert('RGB'))).tobytes()).hexdigest()


def file_hash(path):
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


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
    files = {k: list_images([v]) for k, v in d.items()}
    px = {k: [pixel_hash(f) for f in v] for k, v in files.items()}
    fb = {k: [file_hash(f) for f in v] for k, v in files.items()}
    thumb = {c['query'] + ' | ' + ', '.join(c['against']): c['identical']
             for c in json.load(open(os.path.join(ROOT, 'audit', 'overlap_distances.json')))['comparisons']}
    comparisons = [('v1 test low', ['v2 train low', 'v2 test low']), ('v1 test high', ['v2 train high', 'v2 test high']),
                   ('v2 test low', ['v1 train low']), ('v2 test high', ['v1 train high']),
                   ('v1 train low', ['v2 train low']), ('v2 test low', ['v2 train low'])]
    out = {'comparisons': []}
    for q, refs in comparisons:
        rp = set().union(*[px[r] for r in refs])
        rf = set().union(*[fb[r] for r in refs])
        key = q + ' | ' + ', '.join(refs)
        row = {'query': q, 'against': refs, 'n': len(px[q]), 'thumbnail_identical': thumb.get(key),
               'pixel_identical': sum(h in rp for h in px[q]), 'file_identical': sum(h in rf for h in fb[q])}
        out['comparisons'].append(row)
        print(f"{key:45s} n {row['n']:4d}  thumbnail {row['thumbnail_identical']}  pixels {row['pixel_identical']}  "
              f"files {row['file_identical']}")
    # the 86 pairs of the recall test: input and reference of each LOLv2-Real test pair equal to one LOLv1 training pair
    split = json.load(open(os.path.join(ROOT, 'audit', 'recall_split_lolv1.json')))
    v1_pairs = {pixel_hash(f): pixel_hash(f.replace(f'{os.sep}low{os.sep}', f'{os.sep}high{os.sep}'))
                for f in files['v1 train low']}
    both = 0
    for f in split['lolv2_test_input_identical']:
        lo = pixel_hash(os.path.join(v2, 'Test', 'Low', f))
        hi = pixel_hash(os.path.join(v2, 'Test', 'Normal', f.replace('low', 'normal')))
        both += v1_pairs.get(lo) == hi
    out['recall_pairs'] = {'n': len(split['lolv2_test_input_identical']), 'input_and_reference_pixel_identical': both}
    v1_refs = set(px['v1 train high'])
    out['recall_reference_identical'] = {
        'n': len(split['lolv2_test_reference_identical']),
        'pixel_identical': sum(pixel_hash(os.path.join(v2, 'Test', 'Normal', f.replace('low', 'normal'))) in v1_refs
                               for f in split['lolv2_test_reference_identical'])}
    print('86 pairs, input and reference pixel-identical to the same LOLv1 training pair:', both, '/', out['recall_pairs']['n'])
    print('references counted as identical to a LOLv1 training reference, pixel-identical:',
          out['recall_reference_identical']['pixel_identical'], '/', out['recall_reference_identical']['n'])
    if args.output:
        json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
