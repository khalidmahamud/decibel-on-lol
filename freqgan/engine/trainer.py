"""Training engine for FrequencyGAN."""

import os
import json
import time
import logging
from datetime import datetime
from collections import defaultdict
from typing import Optional, Dict, Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm

from ..metrics import ImageQualityMetrics


class Trainer:
    """
    Trainer for FrequencyGAN with comprehensive logging and checkpointing.
    """

    def __init__(
        self,
        model,
        train_loader: DataLoader,
        test_loader: DataLoader,
        checkpoint_dir: str = 'checkpoints',
        result_dir: str = 'results',
        log_dir: str = 'logs',
        device: str = 'cuda',
        log_interval: int = 50
    ):
        """
        Args:
            model: FrequencyGAN model instance
            train_loader: Training data loader
            test_loader: Validation data loader
            checkpoint_dir: Directory for saving checkpoints
            result_dir: Directory for saving results
            log_dir: Directory for logs
            device: Device to use ('cuda' or 'cpu')
            log_interval: Logging interval (batches)
        """
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.checkpoint_dir = checkpoint_dir
        self.result_dir = result_dir
        self.log_dir = log_dir
        self.log_interval = log_interval

        # Create directories
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(result_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # Initialize metrics
        self.metrics = ImageQualityMetrics(device)

        # Training state
        self.current_epoch = 0
        self.completed_epochs = 0
        self.best_psnr = -float('inf')
        self.best_ssim = -float('inf')
        self.best_delta_e = float('inf')

        # Patch statistics
        self.patch_stats = {
            'total_patches_processed': 0,
            'patches_per_epoch': len(train_loader),
            'avg_patch_size': getattr(
                train_loader.dataset.datasets[0]
                if hasattr(train_loader.dataset, 'datasets')
                else train_loader.dataset,
                'patch_size', 128
            )
        }

        # History tracking
        self.history = {
            'training': defaultdict(list),
            'validation': defaultdict(list),
            'epoch_times': [],
            'learning_rates': {'generator': [], 'discriminator': []},
            'best_metrics': {},
            'config': {},
            'validation_epochs': [],
            'color_stability': defaultdict(list),
            'metrics': defaultdict(list),
        }

        # Session management
        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self._setup_logging()

        # Move model to device
        self.model.to(self.device)
        self._save_config()

    def _setup_logging(self):
        """Setup logging."""
        log_file = os.path.join(self.log_dir, 'training.log')

        logger = logging.getLogger(__name__)
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)

        formatter = logging.Formatter(
            '%(asctime)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        logger.setLevel(logging.INFO)
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

        self.logger = logger
        self.logger.info(f"Training session started: {self.session_id}")

    def _save_config(self):
        """Save model configuration."""
        self.history['config'] = {
            'model': {
                'architecture': 'FrequencyGAN',
                'num_bands': getattr(
                    self.model.generator.freq_decomp, 'num_bands', 3
                ),
            },
            'loss_weights': {
                'lambda_l1': getattr(self.model, 'lambda_l1', 50.0),
                'lambda_chroma': getattr(self.model, 'lambda_chroma', 80.0),
                'lambda_histogram': getattr(self.model, 'lambda_histogram', 50.0),
                'lambda_lpips': getattr(self.model, 'lambda_lpips', 8.0),
                'lambda_adv': getattr(self.model, 'lambda_adv', 2.0),
                'lambda_saturation': getattr(self.model, 'lambda_saturation', 50.0),
            },
            'dataset': {
                'train_batches': len(self.train_loader),
                'test_batches': len(self.test_loader),
            },
            'training_start': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'session_id': self.session_id,
        }

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save training checkpoint."""
        checkpoint = {
            'generator_state_dict': self.model.generator.state_dict(),
            'discriminator_state_dict': self.model.discriminator.state_dict(),
            'optimizer_G_state_dict': self.model.optimizer_G.state_dict(),
            'optimizer_D_state_dict': self.model.optimizer_D.state_dict(),
            'scheduler_G_state_dict': self.model.scheduler_G.state_dict(),
            'scheduler_D_state_dict': self.model.scheduler_D.state_dict(),
            'current_epoch': epoch,
            'completed_epochs': epoch + 1,
            'best_psnr': self.best_psnr,
            'best_ssim': self.best_ssim,
            'best_delta_e': self.best_delta_e,
            'history': dict(self.history),
            'patch_stats': self.patch_stats,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'session_id': self.session_id,
            'config': self.history['config'],
        }

        latest_path = os.path.join(self.checkpoint_dir, 'latest_checkpoint.pth')
        torch.save(checkpoint, latest_path)

        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best_checkpoint.pth')
            torch.save(checkpoint, best_path)
            self.logger.info(
                f"NEW BEST MODEL! PSNR: {self.best_psnr:.4f} | "
                f"SSIM: {self.best_ssim:.4f} | DeltaE: {self.best_delta_e:.4f}"
            )

        if (epoch + 1) % 50 == 0:
            epoch_path = os.path.join(
                self.checkpoint_dir,
                f'checkpoint_epoch_{epoch+1:04d}.pth'
            )
            torch.save(checkpoint, epoch_path)

        self._save_history_json()

    def _save_history_json(self):
        """Save training history as JSON."""
        history_path = os.path.join(self.result_dir, 'training_history.json')

        json_history = {
            'training': dict(self.history['training']),
            'validation': dict(self.history['validation']),
            'epoch_times': self.history['epoch_times'],
            'learning_rates': self.history['learning_rates'],
            'validation_epochs': self.history.get('validation_epochs', []),
            'best_metrics': {
                'best_psnr': float(self.best_psnr) if self.best_psnr != -float('inf') else None,
                'best_ssim': float(self.best_ssim) if self.best_ssim != -float('inf') else None,
                'best_delta_e': float(self.best_delta_e) if self.best_delta_e != float('inf') else None,
            },
            'config': self.history['config'],
            'completed_epochs': self.completed_epochs,
            'session_id': self.session_id,
        }

        with open(history_path, 'w') as f:
            json.dump(json_history, f, indent=2, default=str)

    def load_checkpoint(self, checkpoint_path: str) -> bool:
        """Load checkpoint and restore training state."""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        self.logger.info(f"Loading checkpoint: {checkpoint_path}")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False
        )

        self.model.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.model.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.model.optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
        self.model.optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])

        if 'scheduler_G_state_dict' in checkpoint:
            self.model.scheduler_G.load_state_dict(checkpoint['scheduler_G_state_dict'])
        if 'scheduler_D_state_dict' in checkpoint:
            self.model.scheduler_D.load_state_dict(checkpoint['scheduler_D_state_dict'])

        self.completed_epochs = checkpoint.get('completed_epochs', 0)
        self.current_epoch = checkpoint.get('current_epoch', 0)
        self.best_psnr = checkpoint.get('best_psnr', -float('inf'))
        self.best_ssim = checkpoint.get('best_ssim', -float('inf'))
        self.best_delta_e = checkpoint.get('best_delta_e', float('inf'))

        self.patch_stats.update(checkpoint.get('patch_stats', {}))

        if 'history' in checkpoint:
            self.history = checkpoint['history']
            for key in ['training', 'validation', 'color_stability', 'metrics']:
                if key not in self.history:
                    self.history[key] = defaultdict(list)
                else:
                    self.history[key] = defaultdict(list, self.history.get(key, {}))

        self.logger.info(f"Checkpoint loaded: {self.completed_epochs} epochs completed")

        return True

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.generator.train()
        self.model.discriminator.train()

        epoch_losses = defaultdict(list)
        epoch_start = time.time()
        patch_count = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}", leave=False)

        for batch_idx, batch in enumerate(pbar):
            low_imgs = batch['low'].to(self.device)
            high_imgs = batch['high'].to(self.device)

            batch_size = low_imgs.shape[0]
            patch_count += batch_size
            self.patch_stats['total_patches_processed'] += batch_size

            # Normalize to [-1, 1]
            low_imgs = low_imgs * 2.0 - 1.0
            high_imgs = high_imgs * 2.0 - 1.0

            # Training step
            losses = self.model.train_step(low_imgs, high_imgs)

            for key, value in losses.items():
                epoch_losses[key].append(
                    value if isinstance(value, (int, float)) else value.item()
                )

            pbar.set_postfix({
                'G': f"{np.mean(epoch_losses['g_loss'][-10:]):.4f}",
                'D': f"{np.mean(epoch_losses['d_loss'][-10:]):.4f}",
            })

            if (batch_idx + 1) % self.log_interval == 0:
                recent = min(self.log_interval, len(epoch_losses['g_loss']))
                avg_g = np.mean(epoch_losses['g_loss'][-recent:])
                avg_d = np.mean(epoch_losses['d_loss'][-recent:])
                self.logger.info(
                    f"  [{batch_idx+1}/{len(self.train_loader)}] "
                    f"G: {avg_g:.4f} | D: {avg_d:.4f}"
                )

        # Calculate epoch averages
        epoch_avg = {key: np.mean(values) for key, values in epoch_losses.items()}

        # Store in history
        for key, value in epoch_avg.items():
            self.history['training'][key].append(value)

        self.history['metrics']['patches_per_epoch'].append(patch_count)

        # Learning rates
        self.history['learning_rates']['generator'].append(
            self.model.optimizer_G.param_groups[0]['lr']
        )
        self.history['learning_rates']['discriminator'].append(
            self.model.optimizer_D.param_groups[0]['lr']
        )

        # Update learning rates
        self.model.update_learning_rates()

        # Track time
        epoch_time = time.time() - epoch_start
        self.history['epoch_times'].append(epoch_time)

        self.logger.info(
            f"EPOCH {epoch + 1} | Time: {epoch_time:.1f}s | "
            f"G: {epoch_avg['g_loss']:.4f} | D: {epoch_avg['d_loss']:.4f}"
        )

        return epoch_avg

    def validate(self, epoch: Optional[int] = None) -> Dict[str, float]:
        """Validate model on full images."""
        self.model.generator.eval()
        self.model.discriminator.eval()

        val_metrics = {'psnr': [], 'ssim': [], 'delta_e': []}

        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Validating", leave=False):
                low_imgs = batch['low'].to(self.device)
                high_imgs = batch['high'].to(self.device)

                low_imgs = low_imgs * 2.0 - 1.0
                high_imgs = high_imgs * 2.0 - 1.0

                gen_result = self.model.generate(low_imgs)
                enhanced = gen_result['enhanced']

                batch_metrics = self.metrics.calculate_metrics(enhanced, high_imgs)
                val_metrics['psnr'].append(batch_metrics['psnr'])
                val_metrics['ssim'].append(batch_metrics['ssim'])
                val_metrics['delta_e'].append(batch_metrics['delta_e'])

        final_metrics = {
            'psnr': np.mean(val_metrics['psnr']),
            'ssim': np.mean(val_metrics['ssim']),
            'delta_e': np.mean(val_metrics['delta_e']),
            'psnr_std': np.std(val_metrics['psnr']),
            'ssim_std': np.std(val_metrics['ssim']),
            'delta_e_std': np.std(val_metrics['delta_e']),
        }

        self.logger.info(
            f"VALIDATION | PSNR: {final_metrics['psnr']:.4f} | "
            f"SSIM: {final_metrics['ssim']:.4f} | DeltaE: {final_metrics['delta_e']:.4f}"
        )

        return final_metrics

    def train(
        self,
        num_epochs: int,
        validate_every: int = 5,
        checkpoint_path: Optional[str] = None
    ):
        """Main training loop."""
        start_epoch = 0

        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
            start_epoch = self.completed_epochs

        if start_epoch >= num_epochs:
            self.logger.info(f"Already completed {start_epoch} epochs.")
            return

        self.logger.info(f"Training from epoch {start_epoch + 1} to {num_epochs}")

        for epoch in range(start_epoch, num_epochs):
            self.train_epoch(epoch)
            self.completed_epochs = epoch + 1

            if (epoch + 1) % validate_every == 0 or epoch == num_epochs - 1:
                val_metrics = self.validate(epoch)

                for key in ['psnr', 'ssim', 'delta_e']:
                    if key in val_metrics:
                        self.history['validation'][key].append(val_metrics[key])

                self.history['validation_epochs'].append(epoch + 1)

                is_best = False
                if val_metrics['psnr'] > self.best_psnr:
                    self.best_psnr = val_metrics['psnr']
                    is_best = True
                if val_metrics['ssim'] > self.best_ssim:
                    self.best_ssim = val_metrics['ssim']
                    is_best = True
                if val_metrics['delta_e'] < self.best_delta_e:
                    self.best_delta_e = val_metrics['delta_e']
                    is_best = True

                if is_best:
                    self.history['best_metrics']['best_epoch'] = epoch + 1

                self.save_checkpoint(epoch, is_best=is_best)
            else:
                self.save_checkpoint(epoch, is_best=False)

        self.logger.info(
            f"TRAINING COMPLETED! "
            f"Best PSNR: {self.best_psnr:.4f} | "
            f"Best SSIM: {self.best_ssim:.4f} | "
            f"Best DeltaE: {self.best_delta_e:.4f}"
        )

    def export_model(self, export_path: Optional[str] = None) -> str:
        """Export generator for inference."""
        if export_path is None:
            export_path = os.path.join(self.checkpoint_dir, 'generator_export.pth')

        export_dict = {
            'generator_state_dict': self.model.generator.state_dict(),
            'config': self.history.get('config', {}),
            'best_metrics': {
                'psnr': self.best_psnr,
                'ssim': self.best_ssim,
                'delta_e': self.best_delta_e,
            },
            'completed_epochs': self.completed_epochs,
            'export_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }

        torch.save(export_dict, export_path)
        self.logger.info(f"Model exported to {export_path}")

        return export_path
