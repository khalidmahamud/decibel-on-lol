"""Validation and evaluation functions."""

import os
import json
import logging
from datetime import datetime
from typing import Optional, Dict, Any

import numpy as np
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False

try:
    import pyiqa
    PYIQA_AVAILABLE = True
except ImportError:
    PYIQA_AVAILABLE = False

from ..data import PairedImageDataset, UnpairedImageDataset, FIDImageDataset
from ..models import FrequencyGAN


def setup_logging(log_dir: str = 'logs') -> logging.Logger:
    """Setup logging for validation."""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(
        log_dir,
        f'validation_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    )

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        '%(asctime)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.handlers = []
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def validate_model(
    model_path: str,
    dataset: str = '',
    data_root: str = '',
    low_folder: str = "input",
    high_folder: str = 'target',
    dataset_type: str = 'paired',
    ref_dir: Optional[str] = None,
    batch_size: int = 32,
    device: str = 'cuda',
    result_dir: str = 'validation_results',
    use_gt_mean: bool = False,
    resize_for_metrics: bool = False
) -> Dict[str, Any]:
    """
    Comprehensive validation function.

    Args:
        model_path: Path to model checkpoint
        dataset: Dataset name for logging
        data_root: Root directory of dataset
        low_folder: Name of low-light image folder
        high_folder: Name of normal-light image folder
        dataset_type: 'paired' or 'unpaired'
        ref_dir: Reference directory for FID computation
        batch_size: Batch size for processing
        device: Device to use
        result_dir: Directory for saving results
        use_gt_mean: Adjust generated image mean to match ground truth mean
        resize_for_metrics: Whether to resize images for metrics

    Returns:
        Dictionary with validation metrics
    """
    logger = setup_logging()
    logger.info(
        f"Starting validation: model={model_path}, "
        f"dataset_type={dataset_type}, use_gt_mean={use_gt_mean}, "
        f"resize_for_metrics={resize_for_metrics}"
    )

    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'

    os.makedirs(result_dir, exist_ok=True)

    # Setup transform
    if resize_for_metrics:
        transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
    else:
        transform = transforms.Compose([
            transforms.Lambda(lambda img: transforms.functional.resize(
                img,
                [((img.size[1] + 31) // 32) * 32, ((img.size[0] + 31) // 32) * 32]
            )),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    # Load model
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model = FrequencyGAN(
            num_bands=checkpoint.get('config', {}).get('model', {}).get('num_bands', 3),
            lpips_net=checkpoint.get('config', {}).get('model', {}).get('lpips_net', 'alex')
        )
        model.generator.load_state_dict(checkpoint['generator_state_dict'])
        model.eval().to(device)
        logger.info(f"Model loaded successfully on {device}")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

    metrics = {}

    if dataset_type == 'paired':
        # Create save directories
        save_dir_gen = os.path.join(result_dir, 'generated')
        os.makedirs(save_dir_gen, exist_ok=True)

        # Load dataset
        paired_dataset = PairedImageDataset(
            data_root, low_folder, high_folder, transform
        )
        paired_loader = DataLoader(
            paired_dataset, batch_size=batch_size,
            shuffle=False, num_workers=4
        )

        # Initialize metric functions
        if LPIPS_AVAILABLE:
            lpips_loss_fn = lpips.LPIPS(net='alex').to(device)
        if PYIQA_AVAILABLE:
            psnr_loss_fn = pyiqa.create_metric('psnr', device=device)
            ssim_loss_fn = pyiqa.create_metric('ssim', device=device)

        metrics = {'psnr': [], 'ssim': [], 'lpips': []}
        img_count = 0

        with torch.no_grad():
            for batch in paired_loader:
                low_imgs = batch['low'].to(device)
                high_imgs = batch['high'].to(device)

                gen_result = model.generate(low_imgs)
                gen_imgs = gen_result['enhanced']

                if use_gt_mean:
                    gen_means = gen_imgs.mean(dim=[2, 3], keepdim=True)
                    gt_means = high_imgs.mean(dim=[2, 3], keepdim=True)
                    gen_imgs = torch.clamp(gen_imgs + (gt_means - gen_means), -1.0, 1.0)

                gen_imgs_01 = torch.clamp((gen_imgs + 1) / 2, 0, 1)
                high_imgs_01 = torch.clamp((high_imgs + 1) / 2, 0, 1)

                if PYIQA_AVAILABLE:
                    metrics['psnr'].append(
                        psnr_loss_fn(gen_imgs_01, high_imgs_01).mean().item()
                    )
                    metrics['ssim'].append(
                        ssim_loss_fn(gen_imgs_01, high_imgs_01).mean().item()
                    )
                if LPIPS_AVAILABLE:
                    metrics['lpips'].append(
                        lpips_loss_fn(gen_imgs, high_imgs).mean().item()
                    )

                # Save generated images
                for i in range(gen_imgs_01.size(0)):
                    gen_pil = transforms.ToPILImage()(gen_imgs_01[i].cpu())
                    gen_pil.save(
                        os.path.join(save_dir_gen, f'{dataset}_gen_{img_count:04d}.png')
                    )
                    img_count += 1

        final_metrics = {
            'psnr': np.mean(metrics['psnr']) if metrics['psnr'] else 0.0,
            'psnr_std': np.std(metrics['psnr']) if metrics['psnr'] else 0.0,
            'ssim': np.mean(metrics['ssim']) if metrics['ssim'] else 0.0,
            'ssim_std': np.std(metrics['ssim']) if metrics['ssim'] else 0.0,
            'lpips': np.mean(metrics['lpips']) if metrics['lpips'] else 0.0,
            'lpips_std': np.std(metrics['lpips']) if metrics['lpips'] else 0.0,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_path': model_path,
            'dataset_type': 'paired',
            'use_gt_mean': use_gt_mean,
            'resize_for_metrics': resize_for_metrics,
        }

    else:
        # Unpaired dataset
        save_dir_enhanced = os.path.join(result_dir, 'enhanced')
        os.makedirs(save_dir_enhanced, exist_ok=True)

        unpaired_dataset = UnpairedImageDataset(data_root, transform)
        unpaired_loader = DataLoader(
            unpaired_dataset, batch_size=batch_size,
            shuffle=False, num_workers=4
        )

        if PYIQA_AVAILABLE:
            niqe_loss_fn = pyiqa.create_metric('niqe', device=device)
            brisque_loss_fn = pyiqa.create_metric('brisque', device=device)

        metrics = {'niqe': [], 'brisque': []}
        img_count = 0

        with torch.no_grad():
            for batch in unpaired_loader:
                input_imgs = batch.to(device)

                gen_result = model.generate(input_imgs)
                enhanced_imgs = gen_result['enhanced']

                enhanced_imgs_01 = torch.clamp((enhanced_imgs + 1) / 2, 0, 1)

                if PYIQA_AVAILABLE:
                    metrics['niqe'].append(
                        niqe_loss_fn(enhanced_imgs_01).mean().item()
                    )
                    metrics['brisque'].append(
                        brisque_loss_fn(enhanced_imgs_01).mean().item()
                    )

                for i in range(enhanced_imgs_01.size(0)):
                    transforms.ToPILImage()(enhanced_imgs_01[i].cpu()).save(
                        os.path.join(save_dir_enhanced, f'{dataset}_enhanced_{img_count:04d}.png')
                    )
                    img_count += 1

        final_metrics = {
            'niqe': np.mean(metrics['niqe']) if metrics['niqe'] else 0.0,
            'niqe_std': np.std(metrics['niqe']) if metrics['niqe'] else 0.0,
            'brisque': np.mean(metrics['brisque']) if metrics['brisque'] else 0.0,
            'brisque_std': np.std(metrics['brisque']) if metrics['brisque'] else 0.0,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_path': model_path,
            'dataset_type': 'unpaired',
            'resize_for_metrics': resize_for_metrics,
        }

    # Save results
    result_path = os.path.join(
        result_dir,
        f'validation_results_{dataset_type}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    )
    with open(result_path, 'w') as f:
        json.dump(final_metrics, f, indent=2)

    logger.info(f"Validation results saved to {result_path}")

    return final_metrics
