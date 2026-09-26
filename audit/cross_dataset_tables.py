#!/usr/bin/env python
"""Cross-dataset tables (LSRW pooled over 39 matched pairs; unpaired NIQE/BRISQUE) from per-image score files.

    python audit/cross_dataset_tables.py <scores folder>
"""
import json, csv, os, numpy as np
import sys
S = sys.argv[1]  # folder holding scores_x/ and scores_lsrw/ from score_outputs.py and evaluate.py
X, L = f'{S}/scores_x', f'{S}/scores_lsrw'
print('== unpaired (LOLv1 weights): per dataset NIQE/BRISQUE | pooled per-image | unweighted mean of datasets')
for m in ['retinexformer', 'hvi_cidnet_wperc_official', 'hvi_cidnet_wperc_raw', 'hvi_cidnet_woperc_official',
          'hvi_cidnet_woperc_raw', 'ours_lolv1_seed42', 'ours_lolv1_tf_anneal_seed42']:
    r = [json.load(open(f'{X}/{m}_{d}_summary.json')) for d in ['dicm', 'lime', 'mef', 'npe']]
    n = np.array([x['num_images'] for x in r])
    out = []
    for k in ['niqe', 'brisque']:
        v = np.array([x[k] for x in r]); out.append((v, (v * n).sum() / n.sum(), v.mean()))
    print(f'{m:30s}', ' '.join(f'{a:.2f}/{b:.1f}' for a, b in zip(out[0][0], out[1][0])),
          f'| pooled {out[0][1]:.2f}/{out[1][1]:.2f} | unweighted {out[0][2]:.2f}/{out[1][2]:.2f}', 'n', n.tolist())
def pooled(prefix, d):
    rows = []
    for cam in ['huawei', 'nikon']:
        rows += list(csv.DictReader(open(f'{d}/{prefix}_{cam}_per_image.csv')))
    ks = ['psnr', 'ssim', 'lpips', 'delta_e2000', 'psnr_gtmean', 'ssim_gtmean']
    return len(rows), {k: np.mean([float(r[k]) for r in rows]) for k in ks}
for title, d, ms in [('LSRW, LOLv1 weights', L, ['retinexformer_lsrw', 'hvi_cidnet_wperc_official_lsrw', 'hvi_cidnet_wperc_raw_lsrw',
                        'hvi_cidnet_woperc_official_lsrw', 'hvi_cidnet_woperc_raw_lsrw', 'ours_lolv1_seed42_lsrw', 'ours_lolv1_tf_anneal_seed42_lsrw']),
                     ('LSRW, LOLv2 weights', X, ['retinexformer_v2_lsrw', 'hvi_cidnet_bestPSNR_official_v2_lsrw', 'hvi_cidnet_bestPSNR_raw_v2_lsrw',
                        'hvi_cidnet_bestSSIM_official_v2_lsrw', 'hvi_cidnet_bestSSIM_raw_v2_lsrw', 'ours_lolv2_real_seed42_v2_lsrw'])]:
    print('==', title, ': PSNR SSIM LPIPS dE PSNRgm SSIMgm')
    for m in ms:
        if not os.path.exists(f'{d}/{m}_huawei_per_image.csv'):
            print(m, 'MISSING'); continue
        n, v = pooled(m, d)
        print(f'{m:40s} n={n}', ' '.join(f'{x:.3f}' for x in v.values()))
