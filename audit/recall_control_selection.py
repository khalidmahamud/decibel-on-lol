#!/usr/bin/env python
"""Which way does test-set selection of the control weights bias the recall estimate? In the training-pair recall
test (audit/recall_crossdataset.py) the control is each method's LOLv2-Real weights, which for most methods were
selected on the LOLv2-Real test set, i.e. mostly (86 of 100) on the trained-on pairs. For the two models we retrained
on LOLv2-Real under our protocol (Retinexformer, run12rf and runs 2 and 3 of run24protocol; IAT, run b of run24protocol), compare the gap between the 86
and the other 14 test pairs at the checkpoint selected on our validation pairs and at the checkpoint with the best test
PSNR (analysis only). A wider gap under test-set selection lowers the difference in differences: the estimate is then
biased towards zero.

    python audit/recall_control_selection.py --data <LLIE_DATASETS> --output audit/recall_control_selection.json
"""
import argparse
import csv
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = {  # model: (validation-selected, test-selected) per-image scores on the LOLv2-Real test set
    'Retinexformer (150k it., test-selected at 25k)': (
        'kaggle_runs/run12rf/retrained/retinexformer_retrained_lolv2_real_per_image.csv',
        'kaggle_runs/run24protocol/selection_control/rf25000_per_image.csv'),
    'Retinexformer run 2 (same seed, test-selected at 20k)': (
        'kaggle_runs/run24protocol/rf_lolv2_run2/scores/rfval10000_per_image.csv',
        'kaggle_runs/run24protocol/rf_lolv2_run2/scores/rf20000_per_image.csv'),
    'Retinexformer run 3 (seed 200, test-selected at 105k)': (
        'kaggle_runs/run24protocol/rf_lolv2_run3/scores/rfval18000_per_image.csv',
        'kaggle_runs/run24protocol/rf_lolv2_run3/scores/rf105000_per_image.csv'),
    'IAT (run b, test-selected at epoch 121)': (
        'kaggle_runs/run24protocol/iat_lolv2/scores/iat_lolv2_run1b_best_Epoch_per_image.csv',
        'kaggle_runs/run24protocol/selection_control/iat121_per_image.csv')}


def read(path, key):
    with open(os.path.join(ROOT, path)) as fh:
        return {r['file'].replace('normal', '').replace('low', ''): float(r[key]) for r in csv.DictReader(fh)}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--output')
    args = p.parse_args()
    files = sorted(os.listdir(os.path.join(args.data, 'LOL-v2', 'Real_captured', 'Test', 'Low')))
    keys = [f.replace('low', '') for f in files]
    split = json.load(open(os.path.join(ROOT, 'audit', 'recall_split_lolv1.json')))
    seen = np.array([f in split['lolv2_test_input_identical'] for f in files])
    out = {}
    for model, (val, test) in RUNS.items():
        out[model] = {}
        for key in ('psnr', 'psnr_gtmean'):
            V = np.array([read(val, key)[k] for k in keys])
            T = np.array([read(test, key)[k] for k in keys])
            r = out[model][key] = {
                'mean_validation_selected': float(V.mean()), 'mean_test_selected': float(T.mean()),
                'gap_seen_minus_unseen_validation_selected': float(V[seen].mean() - V[~seen].mean()),
                'gap_seen_minus_unseen_test_selected': float(T[seen].mean() - T[~seen].mean()),
                'selection_gain_seen': float((T - V)[seen].mean()), 'selection_gain_unseen': float((T - V)[~seen].mean())}
            r['bias_of_recall_estimate'] = r['gap_seen_minus_unseen_validation_selected'] - r['gap_seen_minus_unseen_test_selected']
            print(f"{model:48s} {key:11s} selection gain seen {r['selection_gain_seen']:+.2f}, unseen "
                  f"{r['selection_gain_unseen']:+.2f}; recall estimate shifted by {r['bias_of_recall_estimate']:+.2f} dB")
    if args.output:
        json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
