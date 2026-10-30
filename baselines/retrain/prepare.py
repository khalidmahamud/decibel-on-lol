#!/usr/bin/env python
"""Prepare retraining of baselines under our protocol on LOLv2-Real.

Builds the SAME split our model uses (5 % of the official training pairs held out for validation, split_seed 0:
655 training / 34 validation pairs) in the two layouts the official codes expect, and writes training configs
derived from the official ones with ONLY these changes: data paths (training = our training part, validation =
our held-out part instead of the test set), GPU count / per-GPU batch (effective batch unchanged), data-loader
workers, checkpoint frequency and, for quick tests only, the number of iterations.

    python baselines/retrain/prepare.py --lolv2 <.../Real_captured> --repos <dir with the three repos> --out <work dir> [--gpus 2] [--quick]

With --lolv1 <.../LOLdataset> instead, only Retinexformer is prepared, on LOLv1 (its official RetinexFormer_LOL_v1.yml;
our split of our485: 461 training / 24 validation pairs, split_seed 0, as for DDA-LFNet). With --split
audit/recall_split_lolv1.json and --arm, the recall split instead: its 20 validation pairs, and training with
(--arm with, 465 pairs) or without (--arm without, 379 pairs) the 86 LOLv1 training pairs that are LOLv2-Real test pairs.

Also writes retinexformer_dda.yml: the Retinexformer configuration with DDA-LFNet's global stage as a front-end
(network RetinexFormerDDA, model ImageCleanDDAModel adding the distribution loss; files in baselines/plugin/), stopped
after --dda_iters iterations (the learning-rate schedule is unchanged, so the first iterations are identical in
setting to the plain Retinexformer run).
"""
import argparse
import json
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ddalfnet.data import find_pairs  # noqa: E402
from ddalfnet.data.datasets import split_train_val  # noqa: E402


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath(src), dst)


def basicsr_config(src, out_path, data, gpus, quick, workers):
    with open(src) as f:
        opt = yaml.safe_load(f)
    tr, va = opt['datasets']['train'], opt['datasets']['val']
    tr['dataroot_lq'], tr['dataroot_gt'] = f'{data}/Train/Low', f'{data}/Train/Normal'
    va['dataroot_lq'], va['dataroot_gt'] = f'{data}/Val/Low', f'{data}/Val/Normal'
    total_batch = tr['batch_size_per_gpu']
    tr['batch_size_per_gpu'] = total_batch // max(gpus, 1)                  # effective batch unchanged
    tr['mini_batch_sizes'] = [b // max(gpus, 1) for b in tr.get('mini_batch_sizes', [total_batch])]
    tr['num_worker_per_gpu'] = workers
    opt['num_gpu'] = gpus
    opt['logger']['save_checkpoint_freq'] = 5000
    opt['logger']['use_tb_logger'] = False
    opt['logger'].pop('wandb', None)
    if quick:
        opt['train']['total_iter'] = 20
        opt['val']['val_freq'] = 10
        opt['logger']['save_checkpoint_freq'] = 10
        opt['logger']['print_freq'] = 5
        tr['gt_size'], tr['gt_sizes'] = 128, [128]
    with open(out_path, 'w') as f:
        yaml.safe_dump(opt, f, sort_keys=False)
    return opt


def prepare_lolv1(args):
    pairs = find_pairs(args.lolv1, 'our485/low', 'our485/high')
    if args.split:
        rs = json.load(open(args.split))
        name = lambda pr: os.path.basename(pr[0])
        val = [pr for pr in pairs if name(pr) in set(rs['validation'])]
        keep = set(rs['train_without_v2test']) if args.arm == 'without' else {name(pr) for pr in pairs} - set(rs['validation'])
        train = [pr for pr in pairs if name(pr) in keep]
        assert len(val) == len(rs['validation']) and len(train) == len(keep), 'split mismatch'
        print(f'LOLv1 recall split, arm {args.arm}: {len(train)} training / {len(val)} validation pairs')
    else:
        train, val = split_train_val(pairs, 0.05, 0)
        print(f'LOLv1 split: {len(train)} training / {len(val)} validation pairs (seed 0, as for DDA-LFNet)')
    same = os.path.join(args.out, 'data_samename')     # basicsr layout of LOLv2 (Low/Normal), identical names
    for part, pairs in (('Train', train), ('Val', val)):
        for lo, hi in pairs:
            link(lo, f'{same}/{part}/Low/{os.path.basename(lo)}'); link(hi, f'{same}/{part}/Normal/{os.path.basename(hi)}')
    cfg = os.path.join(args.out, 'configs'); os.makedirs(cfg, exist_ok=True)
    basicsr_config(f'{args.repos}/Retinexformer/Options/RetinexFormer_LOL_v1.yml', f'{cfg}/retinexformer.yml',
                   same, args.gpus, args.quick, args.workers)
    print('configs in', cfg)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--lolv2', help='.../Real_captured')
    p.add_argument('--lolv1', help='.../LOLdataset: prepare Retinexformer on LOLv1 instead')
    p.add_argument('--repos', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--gpus', type=int, default=1, help='GPUs for Retinexformer (Multinex always uses 1)')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--quick', action='store_true')
    p.add_argument('--dda_iters', type=int, default=30000, help='iterations of the Retinexformer + DDA front-end run')
    p.add_argument('--split', help='with --lolv1: recall split (audit/recall_split_lolv1.json)')
    p.add_argument('--arm', choices=['with', 'without'], help='with --split: training with or without the 86 pairs')
    args = p.parse_args()
    if bool(args.split) != bool(args.arm) or (args.split and not args.lolv1):
        p.error('--split and --arm go together, with --lolv1')
    if args.lolv1:
        return prepare_lolv1(args)
    train, val = split_train_val(find_pairs(args.lolv2, 'Train/Low', 'Train/Normal'), 0.05, 0)
    print(f'split: {len(train)} training / {len(val)} validation pairs (seed 0, as for DDA-LFNet)')
    same = os.path.join(args.out, 'data_samename')     # basicsr: identical names in Low and Normal
    orig = os.path.join(args.out, 'data_iat')          # IAT: original low*/normal* names
    for part, pairs in (('Train', train), ('Val', val)):
        for lo, hi in pairs:
            key = os.path.basename(lo)[3:]                                 # 'low00001.png' -> '00001.png'
            link(lo, f'{same}/{part}/Low/{key}'); link(hi, f'{same}/{part}/Normal/{key}')
            link(lo, f'{orig}/{part}/Low/{os.path.basename(lo)}'); link(hi, f'{orig}/{part}/Normal/{os.path.basename(hi)}')
    cfg = os.path.join(args.out, 'configs'); os.makedirs(cfg, exist_ok=True)
    basicsr_config(f'{args.repos}/Retinexformer/Options/RetinexFormer_LOL_v2_real.yml', f'{cfg}/retinexformer.yml',
                   same, args.gpus, args.quick, args.workers)
    opt = basicsr_config(f'{args.repos}/Retinexformer/Options/RetinexFormer_LOL_v2_real.yml',
                         f'{cfg}/retinexformer_dda.yml', same, args.gpus, args.quick, args.workers)
    opt['name'] = opt['name'] + '_DDA'
    opt['model_type'] = 'ImageCleanDDAModel'
    opt['network_g']['type'] = 'RetinexFormerDDA'
    opt['train']['dist_weight'] = 1.0
    if not args.quick:
        opt['train']['total_iter'] = args.dda_iters
    with open(f'{cfg}/retinexformer_dda.yml', 'w') as f:
        yaml.safe_dump(opt, f, sort_keys=False)
    basicsr_config(f'{args.repos}/Multinex/Options/Multinex_LOL-v2-real.yaml', f'{cfg}/multinex.yml',
                   same, 1, args.quick, args.workers)
    with open(f'{cfg}/iat_args.txt', 'w') as f:
        f.write(f'--img_path {orig}/Train/Low/ --img_val_path {orig}/Val/Low/ --num_epochs {2 if args.quick else 200}')
    print('configs in', cfg)


if __name__ == '__main__':
    main()
