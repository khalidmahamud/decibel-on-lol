"""Main FrequencyGAN model combining generator and discriminator."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .generator import Generator
from .discriminator import Discriminator
from ..losses import (
    SaturationLoss,
    ChromaPreservationLoss,
    HistogramLoss,
    LPIPSPerceptualLoss,
)
from ..utils.helpers import boost_vibrancy


class FrequencyGAN(nn.Module):
    """
    FrequencyGAN with saturation loss and improved color handling.

    Combines a frequency-aware generator with a patch discriminator
    for low-light image enhancement.
    """

    def __init__(
        self,
        lr_g: float = 8e-4,
        lr_d: float = 4e-4,
        num_bands: int = 3,
        lpips_net: str = 'alex'
    ):
        """
        Args:
            lr_g: Generator learning rate
            lr_d: Discriminator learning rate
            num_bands: Number of frequency bands
            lpips_net: LPIPS backbone network
        """
        super().__init__()

        self.lr_g = lr_g
        self.lr_d = lr_d

        # Networks
        self.generator = Generator(num_bands=num_bands)
        self.discriminator = Discriminator()

        # Optimizers
        self.optimizer_G = torch.optim.Adam(
            self.generator.parameters(),
            lr=lr_g,
            betas=(0.5, 0.999),
            weight_decay=1e-5
        )
        self.optimizer_D = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=lr_d,
            betas=(0.5, 0.999),
            weight_decay=2e-5
        )

        # Learning rate schedulers
        self.scheduler_G = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_G, T_max=1000, eta_min=8e-5
        )
        self.scheduler_D = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_D, T_max=800, eta_min=1e-6
        )

        # Loss functions
        self.l1_loss = nn.L1Loss()
        self.l2_loss = nn.MSELoss()
        self.chroma_loss = ChromaPreservationLoss()
        self.histogram_loss = HistogramLoss()
        self.lpips_loss = LPIPSPerceptualLoss(net=lpips_net)
        self.saturation_loss = SaturationLoss()

        # Loss weights
        self.lambda_l1 = 50.0
        self.lambda_chroma = 80.0
        self.lambda_histogram = 50.0
        self.lambda_lpips = 8.0
        self.lambda_adv = 2.0
        self.lambda_saturation = 50.0

        # Training control
        self.d_train_ratio = 1
        self.g_train_ratio = 1
        self.step_count = 0

    def should_train_discriminator(self) -> bool:
        """Check if discriminator should be trained this step."""
        return self.step_count % self.d_train_ratio == 0

    def should_train_generator(self) -> bool:
        """Check if generator should be trained this step."""
        return self.step_count % self.g_train_ratio == 0

    def update_training_ratios(self, d_loss: float, g_adv_loss: float):
        """Dynamically adjust training ratios based on loss balance."""
        if d_loss < 0.02:
            self.d_train_ratio = max(1, self.d_train_ratio + 1)
            if d_loss < 0.01:
                self.d_train_ratio = min(4, self.d_train_ratio + 1)
        elif d_loss > 1.0:
            self.d_train_ratio = min(3, self.d_train_ratio + 1)

        if g_adv_loss > 1.5:
            self.g_train_ratio = 1
        elif g_adv_loss < 0.3:
            self.g_train_ratio = 2

    def train_discriminator(
        self,
        low_images: torch.Tensor,
        high_images: torch.Tensor
    ) -> dict:
        """Train discriminator for one step."""
        if not self.should_train_discriminator():
            return {"d_loss": 0.0, "d_real": 0.0, "d_fake": 0.0}

        self.optimizer_D.zero_grad()

        low_images = torch.clamp(low_images, -1.0, 1.0)
        high_images = torch.clamp(high_images, -1.0, 1.0)

        low_01 = (low_images + 1.0) / 2.0

        with torch.no_grad():
            gen_result = self.generator(low_01)
            enhanced = gen_result["enhanced"]

        # Add noise for stability
        noise_std = 0.02
        high_images_noisy = high_images + torch.randn_like(high_images) * noise_std
        enhanced_noisy = enhanced + torch.randn_like(enhanced) * noise_std

        real_pred = self.discriminator(high_images_noisy)
        fake_pred = self.discriminator(enhanced_noisy.detach())

        # Label smoothing
        real_target = torch.ones_like(real_pred) * (0.9 + 0.1 * torch.rand_like(real_pred))
        fake_target = torch.zeros_like(fake_pred) * (0.1 * torch.rand_like(fake_pred))

        real_loss = F.mse_loss(real_pred, real_target)
        fake_loss = F.mse_loss(fake_pred, fake_target)

        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()

        torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), 0.5)
        self.optimizer_D.step()

        return {
            "d_loss": d_loss.item(),
            "d_real": real_loss.item(),
            "d_fake": fake_loss.item(),
        }

    def train_generator(
        self,
        low_images: torch.Tensor,
        high_images: torch.Tensor
    ) -> dict:
        """Train generator for one step."""
        if not self.should_train_generator():
            return {
                "g_loss": 0.0, "g_l1": 0.0, "g_chroma": 0.0,
                "g_histogram": 0.0, "g_lpips": 0.0, "g_adv": 0.0,
                "g_saturation": 0.0
            }

        self.optimizer_G.zero_grad()

        low_images = torch.clamp(low_images, -1.0, 1.0)
        high_images = torch.clamp(high_images, -1.0, 1.0)

        low_01 = (low_images + 1.0) / 2.0
        high_01 = (high_images + 1.0) / 2.0

        gen_result = self.generator(low_01)
        enhanced = gen_result["enhanced"]
        enhanced_01 = (enhanced + 1.0) / 2.0

        # Content losses
        g_l1_loss = self.l1_loss(enhanced_01, high_01)
        g_chroma_loss = self.chroma_loss(enhanced_01, high_01)
        g_histogram_loss = self.histogram_loss(enhanced_01, high_01)
        g_lpips_loss = self.lpips_loss(enhanced_01, high_01)
        g_saturation_loss = self.saturation_loss(enhanced_01, high_01)

        # Adversarial loss
        fake_pred = self.discriminator(enhanced)
        g_adv_loss = F.mse_loss(fake_pred, torch.ones_like(fake_pred))

        # Total loss
        g_loss = (
            self.lambda_l1 * g_l1_loss +
            self.lambda_chroma * g_chroma_loss +
            self.lambda_histogram * g_histogram_loss +
            self.lambda_lpips * g_lpips_loss +
            self.lambda_adv * g_adv_loss +
            self.lambda_saturation * g_saturation_loss
        )

        g_loss.backward()

        torch.nn.utils.clip_grad_norm_(self.generator.parameters(), 0.5)
        self.optimizer_G.step()

        return {
            "g_loss": g_loss.item(),
            "g_l1": g_l1_loss.item(),
            "g_chroma": g_chroma_loss.item(),
            "g_histogram": g_histogram_loss.item(),
            "g_lpips": g_lpips_loss.item(),
            "g_adv": g_adv_loss.item(),
            "g_saturation": g_saturation_loss.item(),
        }

    def train_step(
        self,
        low_images: torch.Tensor,
        high_images: torch.Tensor
    ) -> dict:
        """Perform one training step."""
        self.step_count += 1

        d_loss_dict = self.train_discriminator(low_images, high_images)
        g_loss_dict = self.train_generator(low_images, high_images)

        if d_loss_dict["d_loss"] > 0 and g_loss_dict["g_adv"] > 0:
            self.update_training_ratios(
                d_loss_dict["d_loss"],
                g_loss_dict["g_adv"]
            )

        return {**g_loss_dict, **d_loss_dict}

    def update_learning_rates(self):
        """Update learning rate schedulers."""
        self.scheduler_G.step()
        self.scheduler_D.step()

    def generate(self, low_images: torch.Tensor) -> dict:
        """Generate enhanced images."""
        self.generator.eval()
        with torch.no_grad():
            low_images = torch.clamp(low_images, -1.0, 1.0)
            low_01 = (low_images + 1.0) / 2.0
            result = self.generator(low_01)
            final_output = result["histogram_aligned"]
            # Apply vibrancy boost
            final_output = boost_vibrancy(
                final_output,
                saturation_factor=1.2,
                contrast_factor=1.1
            )
        self.generator.train()
        return result

    def get_current_learning_rates(self) -> dict:
        """Get current learning rates."""
        return {
            "lr_g": self.optimizer_G.param_groups[0]['lr'],
            "lr_d": self.optimizer_D.param_groups[0]['lr']
        }

    def get_training_status(self) -> dict:
        """Get training status information."""
        return {
            "d_train_ratio": self.d_train_ratio,
            "g_train_ratio": self.g_train_ratio,
            "step_count": self.step_count
        }

    def compute_color_metrics(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> dict:
        """Compute color statistics for debugging."""
        with torch.no_grad():
            pred_mean = pred.mean(dim=[2, 3])
            target_mean = target.mean(dim=[2, 3])

            color_error = torch.abs(pred_mean - target_mean).mean()

            delta_e = torch.sqrt(
                (pred_mean[:, 0] - target_mean[:, 0])**2 +
                (pred_mean[:, 1] - target_mean[:, 1])**2 +
                (pred_mean[:, 2] - target_mean[:, 2])**2
            ).mean()

            return {
                "pred_mean_r": pred_mean[:, 0].mean().item(),
                "pred_mean_g": pred_mean[:, 1].mean().item(),
                "pred_mean_b": pred_mean[:, 2].mean().item(),
                "target_mean_r": target_mean[:, 0].mean().item(),
                "target_mean_g": target_mean[:, 1].mean().item(),
                "target_mean_b": target_mean[:, 2].mean().item(),
                "color_error": color_error.item(),
                "delta_e": delta_e.item(),
            }

    def compute_histogram_metrics(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> dict:
        """Compute histogram metrics using Wasserstein distance."""
        with torch.no_grad():
            if pred.min() < 0:
                pred = (pred + 1.0) / 2.0
            if target.min() < 0:
                target = (target + 1.0) / 2.0

            hist_loss_module = self.histogram_loss

            pred_y = torch.clamp(
                (pred * hist_loss_module.rgb_to_y).sum(dim=1, keepdim=True), 0, 1
            )
            pred_cb = torch.clamp(
                (pred * hist_loss_module.rgb_to_cb).sum(dim=1, keepdim=True) + 0.5, 0, 1
            )
            pred_cr = torch.clamp(
                (pred * hist_loss_module.rgb_to_cr).sum(dim=1, keepdim=True) + 0.5, 0, 1
            )

            target_y = torch.clamp(
                (target * hist_loss_module.rgb_to_y).sum(dim=1, keepdim=True), 0, 1
            )
            target_cb = torch.clamp(
                (target * hist_loss_module.rgb_to_cb).sum(dim=1, keepdim=True) + 0.5, 0, 1
            )
            target_cr = torch.clamp(
                (target * hist_loss_module.rgb_to_cr).sum(dim=1, keepdim=True) + 0.5, 0, 1
            )

            wasserstein_distances = []
            for pred_ch, target_ch in zip(
                [pred_y, pred_cb, pred_cr],
                [target_y, target_cb, target_cr]
            ):
                pred_hist = hist_loss_module.compute_soft_histogram(pred_ch)
                target_hist = hist_loss_module.compute_soft_histogram(target_ch)
                w_dist = hist_loss_module.wasserstein_distance(pred_hist, target_hist)
                wasserstein_distances.append(w_dist.item())

            return {
                "hist_wasserstein_y": wasserstein_distances[0],
                "hist_wasserstein_cb": wasserstein_distances[1],
                "hist_wasserstein_cr": wasserstein_distances[2],
                "hist_wasserstein_mean": sum(wasserstein_distances) / 3
            }

    def compute_lpips_metrics(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> dict:
        """Compute LPIPS perceptual quality metric."""
        with torch.no_grad():
            lpips_score = self.lpips_loss(pred, target)
            return {"lpips_distance": lpips_score.item()}
