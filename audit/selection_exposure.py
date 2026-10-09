#!/usr/bin/env python
"""Item 4 of audit/PROTOCOL_five_seeds.md: does selecting the checkpoint on the test set pick a better test exposure?
For each run trained with --monitor_test, the test PSNR and test exposure error (RMS over images of the log mean
luminance of the output against the reference), logged at every validation step, are compared at the
validation-selected checkpoint and at the test-selected one (highest logged test PSNR, analysis only).

    python audit/selection_exposure.py kaggle_runs/run20/runs/lolv1_seed789 ... [--output audit/selection_exposure.json]
"""
import argparse
import json
import os


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('runs', nargs='+')
    p.add_argument('--output')
    args = p.parse_args()
    rows = []
    for run in args.runs:
        h = json.load(open(os.path.join(run, 'history.json')))
        mon = {r['epoch']: r for r in h['history']['monitor']}
        val_sel = mon[h['best_epoch']]
        test_sel = max(mon.values(), key=lambda r: r['psnr'])
        final = mon[max(mon)]
        rows.append({'run': run, 'val_selected_epoch': h['best_epoch'], 'test_selected_epoch': test_sel['epoch'],
                     'val_selected_psnr': val_sel['psnr'], 'test_selected_psnr': test_sel['psnr'], 'final_psnr': final['psnr'],
                     'val_selected_exposure_rms': val_sel['exposure_rms'],
                     'test_selected_exposure_rms': test_sel['exposure_rms'], 'final_exposure_rms': final['exposure_rms']})
        r = rows[-1]
        print(f"{run}: val-selected ep {r['val_selected_epoch']} PSNR {r['val_selected_psnr']:.2f} exposure "
              f"{r['val_selected_exposure_rms']:.3f} | test-selected ep {r['test_selected_epoch']} PSNR "
              f"{r['test_selected_psnr']:.2f} exposure {r['test_selected_exposure_rms']:.3f} | final PSNR "
              f"{r['final_psnr']:.2f} exposure {r['final_exposure_rms']:.3f}")
    if args.output:
        with open(args.output, 'w') as fh:
            json.dump(rows, fh, indent=1)


if __name__ == '__main__':
    main()
