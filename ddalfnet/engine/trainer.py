"""Training loop with validation-based checkpoint selection and exact resume."""

import copy
import json
import math
import os
import random
import time
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..losses import EnhancementLoss


def rng_state() -> dict:
    state = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def _log_luminance(img: torch.Tensor) -> float:
    return float(torch.log((0.299 * img[:, 0] + 0.587 * img[:, 1] + 0.114 * img[:, 2]).mean().clamp_min(1e-6)))


@torch.no_grad()
def validate_scores(model: torch.nn.Module, loader: DataLoader, device: str):
    """Mean per-image PSNR at native resolution (used only for checkpoint selection) and the RMS error of the
    log mean luminance of the output against the reference (exposure error; logged for analysis only)."""
    model.eval()
    scores, log_err = [], []
    for batch in loader:
        out = model(batch['low'].to(device))['output'].clamp(0, 1)
        high = batch['high'].to(device)
        mse = torch.mean((out - high) ** 2)
        scores.append(float(10 * torch.log10(1.0 / mse)))
        log_err.append(_log_luminance(out) - _log_luminance(high))
    model.train()
    return float(np.mean(scores)), float(np.sqrt(np.mean(np.square(log_err))))


def validate_psnr(model: torch.nn.Module, loader: DataLoader, device: str) -> float:
    return validate_scores(model, loader, device)[0]


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        config: dict,
        output_dir: str,
        device: str = 'cuda',
        monitor_loader: Optional[DataLoader] = None,
    ):
        """``monitor_loader`` (optional) is scored at every validation for
        analysis only (e.g. the test set); it never affects checkpoint selection."""
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.output_dir = output_dir
        self.device = device
        os.makedirs(output_dir, exist_ok=True)

        t = config['training']
        self.epochs = t['epochs']
        self.validate_every = t.get('validate_every', 5)
        self.grad_clip = t.get('grad_clip', 1.0)
        # probability that a training sample uses closed-form global targets instead of predictions
        self.teacher_forcing = t.get('teacher_forcing', 0.0)
        # if > 0: teacher forcing decays linearly to 0 at this fraction of training
        # (the local stage then finishes training on predicted global parameters)
        self.teacher_forcing_anneal = t.get('teacher_forcing_anneal', 0.0)
        # predictor trained only by its own parameter losses, without teacher forcing (ablation)
        self.detach_predictor = t.get('detach_predictor', False)
        self.monitor_loader = monitor_loader
        # exponential moving average of the weights (0 = off); used for validation and saved as 'model'
        self.ema_decay = t.get('ema_decay', 0.0)
        # also save the weights at every validation step (analysis of checkpoint selection; no effect on training)
        self.keep_val_checkpoints = t.get('keep_val_checkpoints', False)
        self.ema = None
        if self.ema_decay > 0:
            self.ema = copy.deepcopy(self.model).eval()
            for p in self.ema.parameters():
                p.requires_grad_(False)

        self.criterion = EnhancementLoss(model.split, **config.get('loss', {})).to(device)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=t['lr'], betas=(0.9, 0.999),
                                          weight_decay=t.get('weight_decay', 0.0))
        total_steps = self.epochs * len(train_loader)
        warmup = min(t.get('warmup_steps', 1000), total_steps // 10)
        min_ratio = t.get('min_lr', 1e-6) / t['lr']

        def schedule(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, total_steps - warmup)
            return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, schedule)

        self.start_epoch = 0
        self.best_psnr = -float('inf')
        self.best_epoch = None
        self.history = {'train': [], 'val': [], 'monitor': []}

    # ------------------------------------------------------------------ checkpoints
    @torch.no_grad()
    def update_ema(self) -> None:
        for e, p in zip(self.ema.parameters(), self.model.parameters()):
            e.mul_(self.ema_decay).add_(p.detach(), alpha=1 - self.ema_decay)
        for e, b in zip(self.ema.buffers(), self.model.buffers()):
            e.copy_(b)

    @property
    def eval_model(self) -> torch.nn.Module:
        return self.ema if self.ema is not None else self.model

    def save(self, name: str, epoch: int) -> None:
        torch.save({
            'model': self.eval_model.state_dict(),
            'model_train': self.model.state_dict() if self.ema is not None else None,
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'epoch': epoch,
            'best_psnr': self.best_psnr,
            'best_epoch': self.best_epoch,
            'history': self.history,
            'config': self.config,
            'rng': rng_state(),
        }, os.path.join(self.output_dir, name))

    def resume(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if self.ema is not None:
            self.ema.load_state_dict(ckpt['model'])
            self.model.load_state_dict(ckpt['model_train'])
        else:
            self.model.load_state_dict(ckpt['model'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.scheduler.load_state_dict(ckpt['scheduler'])
        self.start_epoch = ckpt['epoch'] + 1
        self.best_psnr = ckpt['best_psnr']
        self.best_epoch = ckpt['best_epoch']
        self.history = ckpt['history']
        self.history.setdefault('monitor', [])
        set_rng_state(ckpt['rng'])
        print(f"Resumed from {path}: next epoch {self.start_epoch + 1}/{self.epochs}")

    # ------------------------------------------------------------------ training
    def teacher_forcing_prob(self, epoch: int) -> float:
        if self.teacher_forcing_anneal <= 0:
            return self.teacher_forcing
        return self.teacher_forcing * max(0.0, 1.0 - epoch / (self.teacher_forcing_anneal * self.epochs))

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        p_tf = self.teacher_forcing_prob(epoch)
        sums, n = {}, 0
        for batch in tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{self.epochs}", leave=False):
            low, high = batch['low'].to(self.device), batch['high'].to(self.device)
            if self.teacher_forcing > 0:
                targets = self.model.global_targets(low, high)
                teacher = dict(targets, mask=torch.rand(low.shape[0], device=low.device) < p_tf)
                # the global head learns only from its own parameter targets
                out = self.model(low, teacher=teacher, detach_predictor=True)
                terms = self.criterion(out, high, targets)
            elif self.detach_predictor:
                targets = self.model.global_targets(low, high)
                terms = self.criterion(self.model(low, detach_predictor=True), high, targets)
            else:
                terms = self.criterion(self.model(low), high)
            self.optimizer.zero_grad(set_to_none=True)
            terms['total'].backward()
            if self.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            self.scheduler.step()
            if self.ema is not None:
                self.update_ema()
            for k, v in terms.items():
                sums[k] = sums.get(k, 0.0) + v.item()
            n += 1
        avg = {k: v / n for k, v in sums.items()}
        if self.teacher_forcing > 0:
            avg['teacher_forcing'] = p_tf
        return avg

    def train(self) -> None:
        for epoch in range(self.start_epoch, self.epochs):
            start = time.time()
            losses = self.train_epoch(epoch)
            losses.update(epoch=epoch + 1, lr=self.optimizer.param_groups[0]['lr'], seconds=time.time() - start)
            self.history['train'].append(losses)
            msg = f"epoch {epoch + 1}/{self.epochs} loss {losses['total']:.4f} ({losses['seconds']:.0f}s)"

            last = epoch == self.epochs - 1
            if self.val_loader is not None and ((epoch + 1) % self.validate_every == 0 or last):
                val, val_exposure = validate_scores(self.eval_model, self.val_loader, self.device)
                self.history['val'].append({'epoch': epoch + 1, 'psnr': val, 'exposure_rms': val_exposure})
                msg += f" | val PSNR {val:.3f}"
                if val > self.best_psnr:
                    self.best_psnr, self.best_epoch = val, epoch + 1
                    self.save('best.pth', epoch)
                    msg += " (best)"
                if self.keep_val_checkpoints:
                    os.makedirs(os.path.join(self.output_dir, 'val_checkpoints'), exist_ok=True)
                    torch.save({'model': self.eval_model.state_dict(), 'config': self.config, 'epoch': epoch},
                               os.path.join(self.output_dir, 'val_checkpoints', f'epoch{epoch + 1:03d}.pth'))
                if self.monitor_loader is not None:
                    mon, mon_exposure = validate_scores(self.eval_model, self.monitor_loader, self.device)
                    self.history['monitor'].append({'epoch': epoch + 1, 'psnr': mon, 'exposure_rms': mon_exposure})
                    msg += f" | monitor PSNR {mon:.3f} (analysis only, not used for selection)"
            print(msg, flush=True)

            self.save('latest.pth', epoch)
            with open(os.path.join(self.output_dir, 'history.json'), 'w') as f:
                json.dump({'history': self.history, 'best_psnr': self.best_psnr,
                           'best_epoch': self.best_epoch}, f, indent=1)

        if self.val_loader is None:
            self.save('best.pth', self.epochs - 1)  # no validation split: use the final model
        print(f"Done. Best val PSNR {self.best_psnr:.3f} at epoch {self.best_epoch}")
