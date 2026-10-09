#!/usr/bin/env python
"""Test PSNR of every saved checkpoint of the retrained Retinexformer on LOLv2-Real (analysis only: what selecting the
checkpoint on the test set would give). Checkpoints were saved every 5k iterations (validation ran every 1k), so the
highest value is a lower bound on test-set selection at every validation step. Each checkpoint was run with
baselines/run_baselines.py --weights retinexformer=<net_g_IT.pth> and scored with scripts/score_outputs.py --no_lpips
--name rfIT; this script collects the summaries.

    python audit/retinexformer_checkpoints.py <scores dir> [--output audit/retinexformer_checkpoints.json]
"""
import argparse
import glob
import json
import os
import re


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('scores')
    p.add_argument('--output')
    args = p.parse_args()
    rows = []
    for f in glob.glob(os.path.join(args.scores, 'rf*_summary.json')):
        d = json.load(open(f))
        rows.append({'iteration': int(re.search(r'rf(\d+)_summary', f).group(1)),
                     **{k: d[k] for k in ('psnr', 'ssim', 'delta_e2000', 'psnr_gtmean', 'ssim_gtmean')}})
    rows.sort(key=lambda r: r['iteration'])
    for r in rows:
        print(f"{r['iteration']:6d}  PSNR {r['psnr']:.2f}  SSIM {r['ssim']:.3f}  GT-mean {r['psnr_gtmean']:.2f}")
    best = max(rows, key=lambda r: r['psnr'])
    jumps = [abs(b['psnr'] - a['psnr']) for a, b in zip(rows, rows[1:])]
    out = {'checkpoints': rows, 'test_selected': best, 'max_consecutive_change_psnr': max(jumps),
           'final': rows[-1]}
    print(f"test-selected: {best['iteration']} it., PSNR {best['psnr']:.2f}, GT-mean {best['psnr_gtmean']:.2f}; "
          f"largest change between consecutive checkpoints {max(jumps):.2f} dB")
    if args.output:
        json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
