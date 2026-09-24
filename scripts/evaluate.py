#!/usr/bin/env python
"""Evaluation script for FrequencyGAN."""

import argparse
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from freqgan.engine import validate_model


def load_config(config_path: str) -> dict:
    """Load and merge config files."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    if '_base_' in config:
        base_path = os.path.join(os.path.dirname(config_path), config['_base_'])
        base_config = load_config(base_path)
        for key, value in config.items():
            if key == '_base_':
                continue
            if isinstance(value, dict) and key in base_config:
                base_config[key].update(value)
            else:
                base_config[key] = value
        return base_config
    return config


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate FrequencyGAN')
    parser.add_argument(
        '--checkpoint', type=str, required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--config', type=str, default=None,
        help='Path to config file (e.g. configs/lolv1.yaml). '
             'If provided, data_root/dataset are read from the config.'
    )
    parser.add_argument(
        '--dataset', type=str, default=None,
        choices=['lolv1', 'lolv2', 'sice', 'dicm', 'lime', 'mef', 'npe', 'vv'],
        help='Dataset to evaluate on (optional if --config is provided)'
    )
    parser.add_argument(
        '--data_root', type=str, default=None,
        help='Path to dataset root (optional if --config is provided)'
    )
    parser.add_argument(
        '--output', type=str, default='./evaluation_results',
        help='Output directory'
    )
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument(
        '--use_gt_mean', action='store_true',
        help='Adjust generated image mean to match ground truth mean before computing metrics'
    )
    parser.add_argument(
        '--resize_for_metrics', action='store_true',
        help='Resize images to 512x512 for metric computation (default: keep original resolution)'
    )
    return parser.parse_args()


def main():
    args = parse_args()

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'

    # Dataset configurations (fallback when no config file)
    dataset_configs = {
        'lolv1': {'low_folder': 'low', 'high_folder': 'high', 'type': 'paired'},
        'lolv2': {'low_folder': 'Low', 'high_folder': 'Normal', 'type': 'paired'},
        'sice': {'low_folder': 'test', 'high_folder': 'target', 'type': 'paired'},
        'dicm': {'type': 'unpaired'},
        'lime': {'type': 'unpaired'},
        'mef': {'type': 'unpaired'},
        'npe': {'type': 'unpaired'},
        'vv': {'type': 'unpaired'},
    }

    if args.config:
        config = load_config(args.config)
        data_cfg = config.get('data', {})
        root = args.data_root or data_cfg.get('root', '')
        test_dir = data_cfg.get('test_dir', 'Test')
        data_root = os.path.join(root, test_dir)
        low_folder = data_cfg.get('low_folder', 'input')
        high_folder = data_cfg.get('high_folder', 'target')
        # Infer dataset name from config filename if not provided
        dataset_name = args.dataset
        if not dataset_name:
            dataset_name = os.path.splitext(os.path.basename(args.config))[0]
        dataset_type = dataset_configs.get(dataset_name, {}).get('type', 'paired')
    else:
        if not args.dataset or not args.data_root:
            print("Error: --dataset and --data_root are required when --config is not provided.")
            sys.exit(1)
        dataset_name = args.dataset
        data_root = args.data_root
        cfg = dataset_configs[dataset_name]
        low_folder = cfg.get('low_folder', 'input')
        high_folder = cfg.get('high_folder', 'target')
        dataset_type = cfg['type']

    metrics = validate_model(
        model_path=args.checkpoint,
        dataset=dataset_name,
        data_root=data_root,
        low_folder=low_folder,
        high_folder=high_folder,
        dataset_type=dataset_type,
        ref_dir=os.path.join(
            data_root, high_folder
        ) if dataset_type == 'paired' else None,
        batch_size=args.batch_size,
        device=device,
        result_dir=args.output,
        use_gt_mean=args.use_gt_mean,
        resize_for_metrics=args.resize_for_metrics
    )

    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")


if __name__ == '__main__':
    main()
