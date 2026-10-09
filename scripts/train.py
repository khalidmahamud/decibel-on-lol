#!/usr/bin/env python
"""Train DDA-LFNet.

    python scripts/train.py --config configs/lolv1.yaml --seed 42
    python scripts/train.py --config configs/lolv1.yaml --seed 42 --resume runs/lolv1_seed42/latest.pth
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from ddalfnet import DDALFNet  # noqa: E402
from ddalfnet.data import create_dataloaders  # noqa: E402
from ddalfnet.engine import Trainer  # noqa: E402
from ddalfnet.utils import load_config, set_seed  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description='Train DDA-LFNet')
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int, default=None, help='overrides the config seed')
    parser.add_argument('--data_root', default=None, help='overrides data.root')
    parser.add_argument('--output_dir', default=None, help='defaults to <output_dir>/<config>_seed<seed>')
    parser.add_argument('--resume', default=None, help='path to latest.pth')
    parser.add_argument('--epochs', type=int, default=None, help='overrides training.epochs')
    parser.add_argument('--num_workers', type=int, default=None, help='overrides data.num_workers')
    parser.add_argument('--monitor_test', action='store_true',
                        help='also score the test set at every validation, logged for analysis only '
                             '(never used for checkpoint selection)')
    parser.add_argument('--keep_val_checkpoints', action='store_true',
                        help='also save the weights at every validation step (analysis only)')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.seed is not None:
        config['seed'] = args.seed
    if args.data_root:
        config['data']['root'] = args.data_root
    if args.epochs:
        config['training']['epochs'] = args.epochs
    if args.num_workers is not None:
        config['data']['num_workers'] = args.num_workers
    if args.keep_val_checkpoints:
        config['training']['keep_val_checkpoints'] = True
    seed = config['seed']
    set_seed(seed)

    name = os.path.splitext(os.path.basename(args.config))[0]
    output_dir = args.output_dir or os.path.join(config.get('output_dir', './runs'), f'{name}_seed{seed}')
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f"Device {device} | seed {seed} | output {output_dir}")

    d = config['data']
    train_loader, val_loader, test_loader = create_dataloaders(
        data_root=d['root'], train_dir=d['train_dir'], test_dir=d['test_dir'],
        low_folder=d['low_folder'], high_folder=d['high_folder'],
        batch_size=config['training']['batch_size'], patch_size=d['patch_size'],
        patches_per_image=d['patches_per_image'], augment=d['augment'],
        val_fraction=d['val_fraction'], split_seed=d['split_seed'],
        num_workers=d['num_workers'], seed=seed,
        val_list=d.get('val_list'), train_list=d.get('train_list'),
    )

    model = DDALFNet(**config['model'])
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.3f}M")

    trainer = Trainer(model, train_loader, val_loader, config, output_dir, device,
                      monitor_loader=test_loader if args.monitor_test else None)
    if args.resume:
        trainer.resume(args.resume)
    trainer.train()


if __name__ == '__main__':
    main()
