"""Image quality metrics including PSNR, SSIM, and DeltaE."""

from typing import Dict
import numpy as np
import torch


class ImageQualityMetrics:
    """
    Enhanced image quality metrics calculator with DeltaE color difference.

    Computes PSNR, SSIM, and CIE DeltaE (color accuracy) metrics.
    """

    def __init__(self, device: str = 'cuda'):
        """
        Args:
            device: Device to run computations on
        """
        if device == 'cuda' and not torch.cuda.is_available():
            device = 'cpu'
        self.device = device
        self._register_xyz_matrices()

    def _register_xyz_matrices(self):
        """Register RGB to XYZ conversion matrices."""
        # sRGB to XYZ matrix (D65 illuminant)
        self.rgb_to_xyz_matrix = torch.tensor([
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041]
        ], device=self.device, dtype=torch.float32)

        # XYZ to LAB reference white point (D65)
        self.xyz_white = torch.tensor(
            [95.047, 100.0, 108.883],
            device=self.device,
            dtype=torch.float32
        )

    def calculate_psnr(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        max_val: float = 1.0
    ) -> torch.Tensor:
        """Calculate Peak Signal-to-Noise Ratio."""
        mse = torch.mean((img1 - img2) ** 2)
        if mse == 0:
            return torch.tensor(float('inf'))
        return 20 * torch.log10(max_val / torch.sqrt(mse))

    def calculate_ssim(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        window_size: int = 11,
        max_val: float = 1.0
    ) -> torch.Tensor:
        """Calculate Structural Similarity Index."""
        C1 = (0.01 * max_val) ** 2
        C2 = (0.03 * max_val) ** 2

        # Create Gaussian kernel
        kernel_1d = torch.exp(
            -0.5 * (torch.arange(
                window_size, dtype=torch.float32, device=img1.device
            ) - window_size // 2) ** 2 / (1.5 ** 2)
        )
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = kernel_1d.unsqueeze(0) * kernel_1d.unsqueeze(1)
        kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)

        # Convert to grayscale if RGB
        if img1.shape[1] == 3:
            img1 = 0.299 * img1[:, 0:1] + 0.587 * img1[:, 1:2] + 0.114 * img1[:, 2:3]
            img2 = 0.299 * img2[:, 0:1] + 0.587 * img2[:, 1:2] + 0.114 * img2[:, 2:3]

        pad = window_size // 2

        # Compute means
        mu1 = torch.nn.functional.conv2d(img1, kernel_2d, padding=pad, groups=1)
        mu2 = torch.nn.functional.conv2d(img2, kernel_2d, padding=pad, groups=1)

        # Crop to valid region
        mu1 = mu1[:, :, pad:-pad, pad:-pad]
        mu2 = mu2[:, :, pad:-pad, pad:-pad]

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        # Compute variances and covariance
        sigma1_sq = torch.nn.functional.conv2d(
            img1 ** 2, kernel_2d, padding=pad, groups=1
        )[:, :, pad:-pad, pad:-pad] - mu1_sq
        sigma2_sq = torch.nn.functional.conv2d(
            img2 ** 2, kernel_2d, padding=pad, groups=1
        )[:, :, pad:-pad, pad:-pad] - mu2_sq
        sigma12 = torch.nn.functional.conv2d(
            img1 * img2, kernel_2d, padding=pad, groups=1
        )[:, :, pad:-pad, pad:-pad] - mu1_mu2

        # Compute SSIM
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return ssim_map.mean()

    def rgb_to_xyz(self, rgb: torch.Tensor) -> torch.Tensor:
        """Convert RGB to XYZ color space."""
        rgb = torch.clamp(rgb, 0, 1)

        # Apply gamma correction (sRGB to linear RGB)
        linear_rgb = torch.where(
            rgb <= 0.04045,
            rgb / 12.92,
            torch.pow((rgb + 0.055) / 1.055, 2.4)
        )

        # Convert to XYZ
        b, c, h, w = linear_rgb.shape
        rgb_flat = linear_rgb.permute(0, 2, 3, 1).reshape(-1, 3)
        xyz_flat = torch.matmul(rgb_flat, self.rgb_to_xyz_matrix.T) * 100
        xyz = xyz_flat.reshape(b, h, w, 3).permute(0, 3, 1, 2)

        return xyz

    def xyz_to_lab(self, xyz: torch.Tensor) -> torch.Tensor:
        """Convert XYZ to LAB color space."""
        xyz_norm = xyz / self.xyz_white.view(1, 3, 1, 1)

        def f(t):
            delta = 6/29
            return torch.where(
                t > delta**3,
                torch.pow(t, 1/3),
                t/(3*delta**2) + 4/29
            )

        fx = f(xyz_norm[:, 0:1])
        fy = f(xyz_norm[:, 1:2])
        fz = f(xyz_norm[:, 2:3])

        L = 116 * fy - 16
        a = 500 * (fx - fy)
        b = 200 * (fy - fz)

        return torch.cat([L, a, b], dim=1)

    def calculate_delta_e(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor
    ) -> torch.Tensor:
        """Calculate DeltaE (CIE76) color difference in LAB space."""
        xyz1 = self.rgb_to_xyz(img1)
        xyz2 = self.rgb_to_xyz(img2)

        lab1 = self.xyz_to_lab(xyz1)
        lab2 = self.xyz_to_lab(xyz2)

        delta_L = lab1[:, 0:1] - lab2[:, 0:1]
        delta_a = lab1[:, 1:2] - lab2[:, 1:2]
        delta_b = lab1[:, 2:3] - lab2[:, 2:3]

        delta_e = torch.sqrt(delta_L**2 + delta_a**2 + delta_b**2)

        return delta_e.mean()

    def calculate_metrics(
        self,
        pred_imgs: torch.Tensor,
        target_imgs: torch.Tensor
    ) -> Dict[str, float]:
        """
        Calculate PSNR, SSIM, and DeltaE metrics.

        Args:
            pred_imgs: Predicted images in [-1, 1] range
            target_imgs: Target images in [-1, 1] range

        Returns:
            Dictionary with psnr, ssim, and delta_e values
        """
        # Normalize to [0, 1]
        pred_01 = torch.clamp((pred_imgs + 1.0) / 2.0, 0.0, 1.0)
        target_01 = torch.clamp((target_imgs + 1.0) / 2.0, 0.0, 1.0)

        psnr_values = []
        ssim_values = []
        delta_e_values = []

        for i in range(pred_01.shape[0]):
            psnr = self.calculate_psnr(pred_01[i:i+1], target_01[i:i+1])
            ssim = self.calculate_ssim(pred_01[i:i+1], target_01[i:i+1])
            delta_e = self.calculate_delta_e(pred_01[i:i+1], target_01[i:i+1])

            psnr_values.append(psnr.item())
            ssim_values.append(ssim.item())
            delta_e_values.append(delta_e.item())

        return {
            'psnr': np.mean(psnr_values),
            'ssim': np.mean(ssim_values),
            'delta_e': np.mean(delta_e_values),
        }
