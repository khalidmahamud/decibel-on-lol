#!/usr/bin/env python
"""Prepare retraining of the two smallest supervised baselines, IAT and MobileIE, under our protocol.

Both official training configurations select the checkpoint on the LOL test set (IAT: best PSNR on eval15 /
the LOLv2-Real test set, kept in a variable named SSIM_mean because its validation() returns SSIM, PSNR and the
training scripts unpack PSNR, SSIM; MobileIE: best PSNR on eval15). Here they train on OUR training part and select on OUR
held-out validation part (5 % of the official training pairs, split_seed 0, as for DDA-LFNet); everything else is
the official recipe. To measure what test-set selection is worth, every run also keeps its weights at regular
intervals (IAT every epoch, MobileIE every 10 epochs), which are scored on the test set afterwards
(baselines/retrain/score_checkpoints.py, analysis only).

    python baselines/retrain/prepare_small.py --dataset lolv1 --data <LOLdataset> --repos <dir with the repos> --out <work dir>
    python baselines/retrain/prepare_small.py --dataset lolv2_real --data <Real_captured> --repos ... --out ...

Recall test with retraining (notebook kaggle_recall_iat.ipynb): IAT alone on the training/validation lists of
audit/recall_split_lolv1.json, with (--arm with) or without (--arm without) the 86 LOLv1 training pairs that are
LOLv2-Real test pairs, as configs/lolv1_v2val.yaml and configs/lolv1_nov2test.yaml for DDA-LFNet:

    python baselines/retrain/prepare_small.py --dataset lolv1 --data <LOLdataset> --repos ... --out <work>/with \
        --split audit/recall_split_lolv1.json --arm with --iat_only --epochs 150

Writes under <out>/<dataset>: the split as symlinks (IAT and MobileIE layouts), IAT's training patches for LOLv1
(its LOL_patch.py: ten random 256 x 256 patches per training image), configs/iat_args.txt, a MobileIE repository
copy per run with its config/lle.yaml pointed at our split, and IAT training scripts that additionally save every
epoch's weights (and, on LOLv2-Real, accumulate two batches of 4 into the official batch of 8 to fit a 16 GB GPU);
in MobileIE's main.py, the hard-coded GPU 5 is replaced by the caller's choice.
"""
import argparse
import os
import shutil
import subprocess
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ddalfnet.data import find_pairs  # noqa: E402
from ddalfnet.data.datasets import split_train_val  # noqa: E402

LAYOUT = {'lolv1': ('our485/low', 'our485/high'), 'lolv2_real': ('Train/Low', 'Train/Normal')}


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath(src), dst)


def iat_with_checkpoints(repo, script, accumulate=1):
    """copy of an IAT training script that also saves the weights after every epoch's validation and, with
    accumulate > 1, forms each batch of the official size from `accumulate` smaller batches (gradient accumulation;
    the number of optimiser and scheduler steps per epoch and the loss scale are unchanged)"""
    src = open(os.path.join(repo, script)).read()
    edits = [('    if SSIM_mean > ssim_high:',
              "    torch.save(model.state_dict(), os.path.join(config.snapshots_folder, 'epoch%d.pth' % (epoch + 1)))"
              "  # added: every epoch, for the selection analysis\n    if SSIM_mean > ssim_high:")]
    if accumulate > 1:
        edits += [('        optimizer.zero_grad()\n', ''),
                  ('        loss.backward()\n', f'        (loss / {accumulate}).backward()  # added: gradient accumulation\n'),
                  ('        optimizer.step()\n        scheduler.step()\n',
                   f'        if (iteration + 1) % {accumulate} == 0 or iteration + 1 == len(train_loader):\n'
                   '            optimizer.step()\n            scheduler.step()\n            optimizer.zero_grad()\n'),
                  ('model.train()\nprint(', 'optimizer.zero_grad()\nmodel.train()\nprint(')]
    for old, new in edits:
        if src.count(old) != 1:
            raise RuntimeError(f'unexpected layout of {script}: {old!r}')
        src = src.replace(old, new)
    out = script.replace('.py', '_ckpt.py')
    with open(os.path.join(repo, out), 'w') as fh:
        fh.write(src)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--dataset', required=True, choices=list(LAYOUT))
    p.add_argument('--data', required=True, help='LOLdataset (lolv1) or Real_captured (lolv2_real)')
    p.add_argument('--repos', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--quick', action='store_true', help='2 IAT epochs, 3 MobileIE epochs, to test the pipeline')
    p.add_argument('--split', help='recall split (audit/recall_split_lolv1.json): its validation list, and training '
                                   'pairs with (--arm with) or without (--arm without) the 86 LOLv2-Real test pairs')
    p.add_argument('--arm', choices=['with', 'without'])
    p.add_argument('--iat_only', action='store_true')
    p.add_argument('--epochs', type=int, default=200, help='IAT epochs (official: 200)')
    args = p.parse_args()
    low, high = LAYOUT[args.dataset]
    if args.split:
        import json
        rs = json.load(open(args.split))
        pairs = find_pairs(args.data, low, high)
        name = lambda pr: os.path.basename(pr[0])
        val = [pr for pr in pairs if name(pr) in set(rs['validation'])]
        keep = set(rs['train_without_v2test']) if args.arm == 'without' else {name(pr) for pr in pairs} - set(rs['validation'])
        train = [pr for pr in pairs if name(pr) in keep]
        assert len(val) == len(rs['validation']) and (args.arm == 'with' or len(train) == len(keep)), 'split mismatch'
    else:
        train, val = split_train_val(find_pairs(args.data, low, high), 0.05, 0)
    print(f'{args.dataset}: {len(train)} training / {len(val)} validation pairs (seed 0, as for DDA-LFNet)')
    root = os.path.join(args.out, args.dataset)
    # folder names contain 'low'/'high' (LOLv1) or 'Low'/'Normal' (LOLv2) exactly once: IAT derives the reference
    # path by replacing them
    v1 = args.dataset == 'lolv1'
    lo_dir, hi_dir = ('low', 'high') if v1 else ('Low', 'Normal')
    for part, pairs in (('Train', train), ('Val', val)):
        for lo, hi in pairs:
            # IAT layout: original names (LOLv2: low00001.png / normal00001.png)
            link(lo, f'{root}/split/{part}/{lo_dir}/{os.path.basename(lo)}')
            link(hi, f'{root}/split/{part}/{hi_dir}/{os.path.basename(hi)}')
            # MobileIE layout: the same name in input and reference folders
            key = os.path.basename(lo)
            link(lo, f'{root}/same/{part}/input/{key}')
            link(hi, f'{root}/same/{part}/target/{key}')
    cfg = os.path.join(root, 'configs')
    os.makedirs(cfg, exist_ok=True)

    iat_repo = os.path.join(args.repos, 'Illumination-Adaptive-Transformer', 'IAT_enhance')
    epochs = 2 if args.quick else args.epochs
    if v1:
        patches = f'{root}/iat_patch'
        if not os.path.isdir(f'{patches}/low'):
            subprocess.run([sys.executable, 'LOL_patch.py', '--src_dir', f'{root}/split/Train', '--tar_dir', patches,
                            '--type', 'LOL-V1', '--num_cores', '2'], cwd=iat_repo, check=True, stdout=subprocess.DEVNULL)
        script = iat_with_checkpoints(iat_repo, 'train_lol_v1_patch.py')
        iat_args = f'--img_path {patches}/low/ --img_val_path {root}/split/Val/low/ --num_epochs {epochs}'
    else:
        # official: batches of 8 full-size (600 x 400) images, which need more memory than a 16 GB T4 has (out of
        # memory in the first epoch); two accumulated batches of 4 give the same batches of 8 per optimiser step
        # (only the batch statistics of the two BatchNorm layers in IAT's global branch are over 4 images)
        script = iat_with_checkpoints(iat_repo, 'train_lol_v2.py', accumulate=2)
        iat_args = (f'--img_path {root}/split/Train/Low/ --img_val_path {root}/split/Val/Low/ --num_epochs {epochs}'
                    ' --batch_size 4')
    with open(f'{cfg}/iat_script.txt', 'w') as fh:
        fh.write(script)
    with open(f'{cfg}/iat_args.txt', 'w') as fh:
        fh.write(iat_args)

    if args.iat_only:
        print('prepared', root)
        return
    mob_repo = os.path.join(args.repos, 'MobileIE')
    with open(os.path.join(mob_repo, 'config', 'lle.yaml')) as fh:
        opt = yaml.safe_load(fh)
    opt['train'].update(train_inp=f'{root}/same/Train/input', train_gt=f'{root}/same/Train/target',
                        valid_inp=f'{root}/same/Val/input', valid_gt=f'{root}/same/Val/target', save_every=10)
    if args.quick:
        opt['train'].update(epoch=3, warmup_epoch=1, save_every=1)
    for r in range(1, args.runs + 1):
        d = os.path.join(root, f'mobileie_run{r}')
        if not os.path.isdir(d):
            shutil.copytree(mob_repo, d, ignore=shutil.ignore_patterns('experiments', 'figs', 'pretrain', '.git'))
        os.makedirs(os.path.join(d, 'experiments'), exist_ok=True)
        # MobileIE's main.py selects GPU 5 unconditionally ("No CUDA GPUs are available" on a 2-GPU machine); keep the
        # device chosen by the caller (CUDA_VISIBLE_DEVICES) instead -- no other change to its code
        main_py = os.path.join(d, 'main.py')
        src = open(main_py).read()
        pin, keep = "os.environ['CUDA_VISIBLE_DEVICES'] = '5'", "os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')"
        if pin in src:
            if src.count(pin) != 1:
                raise RuntimeError('unexpected layout of MobileIE main.py')
            with open(main_py, 'w') as fh:
                fh.write(src.replace(pin, keep + '  # changed: was ' + repr(pin)))
        elif keep not in src:
            raise RuntimeError('unexpected layout of MobileIE main.py')
        with open(os.path.join(d, 'config', 'lle.yaml'), 'w') as fh:
            yaml.safe_dump(opt, fh, sort_keys=False)
    print('prepared', root)


if __name__ == '__main__':
    main()
