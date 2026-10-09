#!/usr/bin/env python
"""LaTeX rows of the paired-difference table: mean difference and 95 % bootstrap interval (scenes and seeds resampled,
seed variance corrected; audit/bootstrap.py) for every comparison quoted in the results. Intervals with a bound within
0.1 dB (0.001 for SSIM and LPIPS) of zero, as printed, are marked as borderline (dagger).

    python audit/intervals_table.py [audit/bootstrap.json]
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ROWS = [  # (group, comparison, data, metric, key)
    ('Global stage', 'one-number stage $-$ full model, selected', 'v1', 'PSNR', 'global_lolv1_gamma_minus_full_selected_psnr'),
    ('Global stage', 'one-number stage $-$ full model, final epoch', 'v1', 'PSNR', 'global_lolv1_gamma_minus_full_final_psnr'),
    ('Global stage', 'one-number stage $-$ full model, selected', 'v1', 'GT-mean', 'global_lolv1_gamma_minus_full_selected_psnr_gtmean'),
    ('Global stage', 'one-number stage $-$ full model, final epoch', 'v1', 'GT-mean', 'global_lolv1_gamma_minus_full_final_psnr_gtmean'),
    ('Global stage', 'direct curve $-$ full model, selected', 'v1', 'PSNR', 'global_lolv1_curve_minus_full_selected_psnr'),
    ('Global stage', 'direct curve $-$ full model, final epoch', 'v1', 'PSNR', 'global_lolv1_curve_minus_full_final_psnr'),
    ('Components', 'without band split $-$ full model', 'v1', 'PSNR', 'ablation_lolv1_nosplit_minus_full_test_psnr'),
    ('Components', 'without band split $-$ full model', 'v1', 'exp.-cond.', 'ablation_lolv1_nosplit_minus_full_test_oracle_psnr'),
    ('Components', 'without gain transfer $-$ full model', 'v1', 'PSNR', 'ablation_lolv1_nogain_minus_full_test_psnr'),
    ('Components', 'without chroma transform $-$ full model', 'v1', 'PSNR', 'ablation_lolv1_nochroma_minus_full_test_psnr'),
    ('Training', 'DDA-LFNet-C $-$ DDA-LFNet, selected', 'v1', 'PSNR', 'lolv1_C_minus_A_psnr'),
    ('Training', 'DDA-LFNet-C $-$ DDA-LFNet, final epoch', 'v1', 'PSNR', 'lolv1_C_minus_A_final_psnr'),
    ('Training', 'DDA-LFNet-C $-$ DDA-LFNet, selected', 'v2', 'PSNR', 'lolv2_C_minus_A_psnr'),
    ('Training', 'DDA-LFNet-C $-$ DDA-LFNet, final epoch', 'v2', 'PSNR', 'lolv2_C_minus_A_final_psnr'),
    ('Training', 'DDA-LFNet-C $-$ DDA-LFNet', 'v1', 'exp.-cond.', 'lolv1_C_minus_A_oracle_psnr'),
    ('Training', 'DDA-LFNet-C $-$ DDA-LFNet', 'v2', 'exp.-cond.', 'lolv2_C_minus_A_oracle_psnr'),
    ('Training', 'detached predictor $-$ full model', 'v1', 'PSNR', 'ablation_lolv1_detach_minus_full_test_psnr'),
    ('Training', '$\\lambda_d=0$ $-$ $\\lambda_d=1$ (both EMA)', 'v1', 'PSNR', 'ablation_ema_nodist_minus_ema_test_psnr'),
    ('Training', '$\\lambda_d=0$ $-$ $\\lambda_d=1$ (both EMA)', 'v1', 'exp.-cond.', 'ablation_ema_nodist_minus_ema_test_oracle_psnr'),
    ('Control', 'in model $-$ after the fact, DDA-LFNet', 'v1', 'PSNR', 'lolv1_A_oracle_full_minus_post_hist64_chroma_psnr'),
    ('Control', 'in model $-$ after the fact, DDA-LFNet', 'v2', 'PSNR', 'lolv2_A_oracle_full_minus_post_hist64_chroma_psnr'),
    ('Control', 'in model $-$ after the fact, DDA-LFNet-C', 'v1', 'PSNR', 'lolv1_C_oracle_full_minus_post_hist64_chroma_psnr'),
    ('Control', 'in model $-$ after the fact, DDA-LFNet-C', 'v2', 'PSNR', 'lolv2_C_oracle_full_minus_post_hist64_chroma_psnr'),
    ('Control', 'in model $-$ after the fact, DDA-LFNet', 'v1', 'LPIPS', 'lolv1_A_oracle_full_minus_post_hist64_chroma_lpips'),
    ('Control', 'in model $-$ after the fact, DDA-LFNet', 'v2', 'LPIPS', 'lolv2_A_oracle_full_minus_post_hist64_chroma_lpips'),
    ('Control', 'in model $-$ after the fact, DDA-LFNet-C', 'v1', 'LPIPS', 'lolv1_C_oracle_full_minus_post_hist64_chroma_lpips'),
    ('Control', 'in model $-$ after the fact, DDA-LFNet-C', 'v2', 'LPIPS', 'lolv2_C_oracle_full_minus_post_hist64_chroma_lpips'),
    ('Control', 'luminance only, in model $-$ after, DDA-LFNet', 'v1', 'PSNR', 'lolv1_A_oracle_lum_minus_post_hist64_psnr'),
    ('Control', 'luminance only, in model $-$ after, DDA-LFNet-C', 'v1', 'PSNR', 'lolv1_C_oracle_lum_minus_post_hist64_psnr'),
    ('Control', 'luminance only, in model $-$ after, DDA-LFNet', 'v2', 'PSNR', 'lolv2_A_oracle_lum_minus_post_hist64_psnr'),
    ('Control', 'luminance only, in model $-$ after, DDA-LFNet-C', 'v2', 'PSNR', 'lolv2_C_oracle_lum_minus_post_hist64_psnr'),
    ('Control', 'luminance only, in model $-$ after, DDA-LFNet', 'v1', 'LPIPS', 'lolv1_A_oracle_lum_minus_post_hist64_lpips'),
    ('Control', 'luminance only, in model $-$ after, DDA-LFNet-C', 'v1', 'LPIPS', 'lolv1_C_oracle_lum_minus_post_hist64_lpips'),
    ('Control', 'luminance only, in model $-$ after, DDA-LFNet', 'v2', 'LPIPS', 'lolv2_A_oracle_lum_minus_post_hist64_lpips'),
    ('Control', 'luminance only, in model $-$ after, DDA-LFNet-C', 'v2', 'LPIPS', 'lolv2_C_oracle_lum_minus_post_hist64_lpips'),
    ('Control', 'native $\\gamma$ $-$ gamma after the fact, DDA-LFNet', 'v1', 'PSNR', 'lolv1_A_native_minus_gamma_psnr'),
    ('Control', 'native $\\gamma$ $-$ gamma after the fact, DDA-LFNet-C', 'v1', 'PSNR', 'lolv1_C_native_minus_gamma_psnr'),
    ('Control', 'native $\\gamma$ $-$ gain after the fact, DDA-LFNet-C', 'v1', 'PSNR', 'lolv1_C_native_minus_gain_psnr'),
    ('Control', 'native $\\gamma$ $-$ gamma after the fact, DDA-LFNet', 'LSRW', 'PSNR', 'lsrw_A_native_minus_gamma_psnr'),
    ('Control', 'native $\\gamma$ $-$ gamma after the fact, DDA-LFNet-C', 'LSRW', 'PSNR', 'lsrw_C_native_minus_gamma_psnr'),
    ('Control', 'native $\\gamma$ $-$ gain after the fact, DDA-LFNet', 'LSRW', 'PSNR', 'lsrw_A_native_minus_gain_psnr'),
    ('Control', 'native $\\gamma$ $-$ gain after the fact, DDA-LFNet-C', 'LSRW', 'PSNR', 'lsrw_C_native_minus_gain_psnr'),
    ('Control', 'chroma transform off $-$ on, DDA-LFNet', 'v1', 'PSNR', 'lolv1_A_chroma_off_minus_auto_psnr'),
    ('Control', 'one-number stage $-$ full model, both with $\\gamma$ search', 'v1', 'PSNR', 'lolv1_gammastage_minus_A_native_psnr'),
    ('Control', 'one-number stage $-$ full model, both with $\\gamma$ search', 'LSRW', 'PSNR', 'lsrw_gammastage_minus_A_native_psnr'),
    ('Retinexformer', 'DDA-LFNet $-$ Retinexformer, both validation-selected', 'v2', 'PSNR', 'lolv2_A_minus_retinexformer_val_psnr'),
    ('Retinexformer', 'DDA-LFNet $-$ Retinexformer, both validation-selected', 'v2', 'SSIM', 'lolv2_A_minus_retinexformer_val_ssim'),
    ('Retinexformer', 'DDA-LFNet $-$ Retinexformer, both validation-selected', 'v2', 'LPIPS', 'lolv2_A_minus_retinexformer_val_lpips'),
    ('Retinexformer', 'DDA-LFNet $-$ Retinexformer, both validation-selected', 'v2', 'GT-mean', 'lolv2_A_minus_retinexformer_val_psnr_gtmean'),
    ('Retinexformer', 'DDA-LFNet $-$ Retinexformer, both final', 'v2', 'PSNR', 'lolv2_A_final_minus_retinexformer_final_psnr'),
    ('Retinexformer', 'DDA-LFNet $-$ Retinexformer, both final', 'v2', 'SSIM', 'lolv2_A_final_minus_retinexformer_final_ssim'),
    ('Retinexformer', 'DDA-LFNet $-$ Retinexformer, both final', 'v2', 'LPIPS', 'lolv2_A_final_minus_retinexformer_final_lpips'),
    ('Retinexformer', 'DDA-LFNet $-$ Retinexformer, both final', 'v2', 'GT-mean', 'lolv2_A_final_minus_retinexformer_final_psnr_gtmean'),
]


def fmt(v, metric):
    return f'{v:+.3f}' if metric in ('SSIM', 'LPIPS') else f'{v:+.2f}'


def main(path=os.path.join(ROOT, 'audit', 'bootstrap.json')):
    b = json.load(open(path))
    last = None
    for group, comp, data, metric, key in ROWS:
        if key not in b:
            print(f'% missing {key}', file=sys.stderr)
            continue
        r = b[key]
        lo, hi = r['ci95']
        tol, nd = (0.001, 3) if metric in ('SSIM', 'LPIPS') else (0.1, 2)
        mark = '$^\\dagger$' if round(min(abs(lo), abs(hi)), nd) <= tol else ''  # judged on the printed bound
        if group != last:
            if last is not None:
                print('\\midrule')
            print(f'\\multicolumn{{6}}{{l}}{{\\emph{{{group}}}}} \\\\')
            last = group
        na, nb = r['n_seeds']
        seeds = str(na) if group == 'Control' else (str(na) if na == nb else f'{na} vs {nb}')
        print(f'\\quad {comp} & {data} & {metric} & {fmt(r["mean"], metric)} & '
              f'$[{fmt(lo, metric)}, {fmt(hi, metric)}]${mark} & {seeds} \\\\')


if __name__ == '__main__':
    main(*sys.argv[1:])
