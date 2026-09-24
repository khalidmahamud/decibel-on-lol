#!/usr/bin/env python
"""Training script for FrequencyGAN."""

import argparse
import os
import sys

import yaml

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from freqgan import FrequencyGAN, Trainer
from freqgan.data import create_dataloaders
from freqgan.utils import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description='Train FrequencyGAN')
    parser.add_argument(
        '--config', type=str, required=True,
        help='Path to config file'
    )
    parser.add_argument(
        '--resume', type=str, default=None,
        help='Path to checkpoint to resume'
    )
    parser.add_argument(
        '--seed', type=int, default=None,
        help='Override seed from config'
    )
    parser.add_argument(
        '--gpu', type=int, default=0,
        help='GPU device ID'
    )
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load and merge config files."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Handle base config inheritance
    if '_base_' in config:
        base_path = os.path.join(os.path.dirname(config_path), config['_base_'])
        base_config = load_config(base_path)
        # Merge configs (child overrides parent)
        for key, value in config.items():
            if key != '_base_':
                if isinstance(value, dict) and key in base_config:
                    base_config[key].update(value)
                else:
                    base_config[key] = value
        config = base_config

    return config


def main():
    args = parse_args()
    config = load_config(args.config)

    # Override seed if provided
    seed = args.seed if args.seed is not None else config.get('seed', 42)
    set_seed(seed)

    # Setup device
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Create dataloaders
    train_loader, test_loader = create_dataloaders(
        data_root=config['data']['root'],
        batch_size=config['training']['batch_size'],
        img_size=config['data']['img_size'],
        patch_size=config['data']['patch_size'],
        patches_per_image=config['data']['patches_per_image'],
        low_folder=config['data'].get('low_folder', 'input'),
        high_folder=config['data'].get('high_folder', 'target'),
        train_dir=config['data'].get('train_dir', 'Train'),
        test_dir=config['data'].get('test_dir', 'Test'),
        augment=config['data'].get('augment', True),
        num_workers=config['data'].get('num_workers', 4)
    )

    # Create model
    model = FrequencyGAN(
        lr_g=config['training']['lr_g'],
        lr_d=config['training']['lr_d'],
        num_bands=config['model']['num_bands'],
        lpips_net=config['model'].get('lpips_net', 'alex')
    )

    # Create trainer
    checkpoint_dir = f"{config['paths']['checkpoint_dir']}_seed{seed}"
    result_dir = f"{config['paths']['result_dir']}_seed{seed}"

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        checkpoint_dir=checkpoint_dir,
        result_dir=result_dir,
        log_dir=config['paths'].get('log_dir', './logs'),
        device=device,
        log_interval=config['training'].get('log_interval', 100)
    )

    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train
    trainer.train(
        num_epochs=config['training']['epochs'],
        validate_every=config['training'].get('validate_every', 10)
    )

    trainer.export_model()
    print(f"Training complete! Model saved to: {checkpoint_dir}")


if __name__ == '__main__':
    main()
