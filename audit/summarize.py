import json, os, numpy as np
D = os.path.dirname(os.path.abspath(__file__))
R = os.path.expanduser('~/Downloads/Research/Datasets')
# LOLv2-Real test images whose low-light input is NOT in LOLv1 (from check_overlap)
clean = set(json.load(open(f'{D}/clean_lolv2.json'))) if os.path.exists(f'{D}/clean_lolv2.json') else set()

runs = {s: json.load(open(f'{D}/reeval_seed{s}.json')) for s in (42, 123, 456) if os.path.exists(f'{D}/reeval_seed{s}.json')}
protocols = [('paper_protocol', 'psnr_pyiqa', 'ssim_pyiqa'),
             ('resize512_no_gtmean', 'psnr', 'ssim_rgb'),
             ('native_no_gtmean', 'psnr', 'ssim_rgb'),
             ('native_gtmean_standard', 'psnr', 'ssim_rgb')]
for ds in ('lolv2_real', 'lolv1_eval15'):
    for subset in (['all'] + (['clean'] if ds == 'lolv2_real' and clean else [])):
        print(f'\n== {ds} [{subset}]  (mean ± std over seeds; per-seed = mean over images)')
        for proto, pk, sk in protocols:
            per_seed = []
            for s, res in runs.items():
                rows = [r for r in res.get(ds, []) if subset == 'all' or r['file'] in clean]
                if not rows: continue
                per_seed.append([np.mean([r[proto][k] for r in rows]) for k in (pk, sk, 'lpips')] + [len(rows)])
            if not per_seed: continue
            a = np.array(per_seed)
            print(f'  {proto:24s} PSNR {a[:,0].mean():6.2f}±{a[:,0].std():.2f}  SSIM {a[:,1].mean():.3f}±{a[:,1].std():.3f}  '
                  f'LPIPS {a[:,2].mean():.3f}  (seeds={len(a)}, n={int(a[0,3])})')
