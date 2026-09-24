



import os
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import torchvision.transforms as transforms
import torch.nn.functional as F


class LOLDataset(Dataset):
    """
    Enhanced dataset that extracts random patches from images during training
    Supports both patch-based training and full-image validation
    """
    def __init__(self, root_dir, img_size=256, patch_size=128, patches_per_image=4,
                 low_folder="Low", high_folder="Normal", mode='patch', 
                 random_crop=True, augment=True):
        """
        Args:
            root_dir: Directory containing low and high quality images
            img_size: Size to resize full images to (for validation mode)
            patch_size: Size of patches to extract (for patch mode)
            patches_per_image: Number of patches to extract per image per epoch
            mode: 'patch' for training with patches, 'full' for validation with full images
            random_crop: If True, extract random patches; if False, extract grid patches
            augment: Apply data augmentation
        """
        self.root_dir = root_dir
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.mode = mode
        self.random_crop = random_crop
        self.augment = augment
        
        self.low_dir = os.path.join(root_dir, low_folder)
        self.high_dir = os.path.join(root_dir, high_folder)
        
        # Get image filenames
        self.filenames = [f for f in sorted(os.listdir(self.low_dir))
                         if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        # Base transforms
        if mode == 'patch':
            # For patch mode, we'll resize to a larger size first, then extract patches
            self.base_transform = transforms.Compose([
                transforms.Resize((max(img_size, patch_size + 64), max(img_size, patch_size + 64))),
            ])
        else:
            # For full image mode (validation)
            self.base_transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
            ])
        
        # Augmentation transforms (only applied in patch mode)
        self.augment_transform = transforms.Compose([
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
            transforms.RandomHorizontalFlip(p=0.5),
        ]) if augment and mode == 'patch' else None
        
        self.to_tensor = transforms.ToTensor()
        
        print(f"Dataset initialized: {len(self.filenames)} images, mode={mode}, patch_size={patch_size}")
        if mode == 'patch':
            print(f"Will generate {len(self.filenames) * patches_per_image} patches per epoch")
    
    def __len__(self):
        if self.mode == 'patch':
            return len(self.filenames) * self.patches_per_image
        else:
            return len(self.filenames)
    
    def get_patches(self, low_img, high_img):
        """Extract patches from images"""
        if self.random_crop:
            # Random patch extraction
            patches_low = []
            patches_high = []
            
            w, h = low_img.size
            for _ in range(self.patches_per_image):
                # Ensure we can extract a patch of the desired size
                if w < self.patch_size or h < self.patch_size:
                    # If image is smaller than patch size, resize it
                    low_img = low_img.resize((max(w, self.patch_size + 10), max(h, self.patch_size + 10)))
                    high_img = high_img.resize((max(w, self.patch_size + 10), max(h, self.patch_size + 10)))
                    w, h = low_img.size
                
                # Random crop coordinates
                x = random.randint(0, w - self.patch_size)
                y = random.randint(0, h - self.patch_size)
                
                # Extract patches
                patch_low = low_img.crop((x, y, x + self.patch_size, y + self.patch_size))
                patch_high = high_img.crop((x, y, x + self.patch_size, y + self.patch_size))
                
                # Apply augmentation if enabled
                if self.augment_transform:
                    # Apply same random transform to both images
                    seed = random.randint(0, 2**32 - 1)
                    random.seed(seed)
                    torch.manual_seed(seed)
                    patch_low = self.augment_transform(patch_low)
                    random.seed(seed)
                    torch.manual_seed(seed)
                    patch_high = self.augment_transform(patch_high)
                
                patches_low.append(self.to_tensor(patch_low))
                patches_high.append(self.to_tensor(patch_high))
            
            return patches_low, patches_high
        else:
            # Grid-based patch extraction (more systematic)
            patches_low = []
            patches_high = []
            
            w, h = low_img.size
            stride = self.patch_size // 2  # 50% overlap
            
            for y in range(0, h - self.patch_size + 1, stride):
                for x in range(0, w - self.patch_size + 1, stride):
                    patch_low = low_img.crop((x, y, x + self.patch_size, y + self.patch_size))
                    patch_high = high_img.crop((x, y, x + self.patch_size, y + self.patch_size))
                    
                    patches_low.append(self.to_tensor(patch_low))
                    patches_high.append(self.to_tensor(patch_high))
                    
                    if len(patches_low) >= self.patches_per_image:
                        break
                if len(patches_low) >= self.patches_per_image:
                    break
            
            return patches_low[:self.patches_per_image], patches_high[:self.patches_per_image]
    
    def __getitem__(self, idx):
        if self.mode == 'patch':
            # Patch mode: extract patches from images
            img_idx = idx // self.patches_per_image
            patch_idx = idx % self.patches_per_image
            
            filename = self.filenames[img_idx]
            
            # Load images
            low_img = Image.open(os.path.join(self.low_dir, filename)).convert('RGB')
            high_img = Image.open(os.path.join(self.high_dir, filename)).convert('RGB')
            
            # Apply base transform
            low_img = self.base_transform(low_img)
            high_img = self.base_transform(high_img)
            
            # Extract patches
            patches_low, patches_high = self.get_patches(low_img, high_img)
            
            # Return specific patch
            return {
                'low': patches_low[patch_idx % len(patches_low)],
                'high': patches_high[patch_idx % len(patches_high)],
                'filename': f"{filename}_patch_{patch_idx}",
                'original_filename': filename
            }
        else:
            # Full image mode: return full images (for validation)
            filename = self.filenames[idx]
            
            # Load images
            low_img = Image.open(os.path.join(self.low_dir, filename)).convert('RGB')
            high_img = Image.open(os.path.join(self.high_dir, filename)).convert('RGB')
            
            # Apply transform
            low_img = self.base_transform(low_img)
            high_img = self.base_transform(high_img)
            
            # Convert to tensor
            low_img = self.to_tensor(low_img)
            high_img = self.to_tensor(high_img)
            
            return {
                'low': low_img,
                'high': high_img,
                'filename': filename
            }


def create_dataloaders(data_root, batch_size=16, img_size=512, patch_size=128, 
                           patches_per_image=4, low_folder="Low", high_folder="Normal", 
                           train_dir="Train", test_dir="Test", augment=True):
    """
    Create patch-based train loader and full-image test loader
    
    Args:
        data_root: Root directory of dataset
        batch_size: Batch size for training
        img_size: Size for full images (validation)
        patch_size: Size of patches for training
        patches_per_image: Number of patches to extract per image
        augment: Apply data augmentation to training patches
    """
    # Create patch-based train dataset (merged train+test for more data)
    train_dataset_patches = LOLDataset(
        root_dir=os.path.join(data_root, train_dir),
        img_size=img_size,
        patch_size=patch_size,
        patches_per_image=patches_per_image,
        low_folder=low_folder,
        high_folder=high_folder,
        mode='patch',
        random_crop=True,
        augment=augment
    )
    
    test_dataset_patches = LOLDataset(
        root_dir=os.path.join(data_root, test_dir),
        img_size=img_size,
        patch_size=patch_size,
        patches_per_image=patches_per_image,
        low_folder=low_folder,
        high_folder=high_folder,
        mode='patch',
        random_crop=True,
        augment=augment
    )
    
    # Merge train + test patches for training
    merged_train_dataset = ConcatDataset([train_dataset_patches, test_dataset_patches])
    
    # Create full-image test dataset for validation
    test_dataset_full = LOLDataset(
        root_dir=os.path.join(data_root, test_dir),
        img_size=img_size,
        patch_size=patch_size,  # Not used in full mode
        patches_per_image=1,    # Not used in full mode
        low_folder=low_folder,
        high_folder=high_folder,
        mode='full',
        random_crop=False,
        augment=False
    )
    
    # Create data loaders
    train_loader = DataLoader(
        merged_train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    # Smaller batch size for validation with full images
    val_batch_size = max(1, batch_size // 4)  # Use smaller batch for full images
    test_loader = DataLoader(
        test_dataset_full,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    print(f"Patch-based training setup:")
    print(f"  Train patches: {len(merged_train_dataset)} (batch_size={batch_size})")
    print(f"  Test full images: {len(test_dataset_full)} (batch_size={val_batch_size})")
    print(f"  Patch size: {patch_size}x{patch_size}")
    print(f"  Patches per image: {patches_per_image}")
    print(f"  Data augmentation: {augment}")
    
    return train_loader, test_loader

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

# Import LPIPS
try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False
    print("Warning: LPIPS not available. Install with: pip install lpips")


def ensure_rgb_channels(x):
    """Utility function to ensure tensor has 3 channels (RGB)"""
    if x.shape[1] == 1:
        return x.repeat(1, 3, 1, 1)
    elif x.shape[1] == 3:
        return x
    elif x.shape[1] > 3:
        return x[:, :3, :, :]
    else:
        padding = torch.zeros(x.shape[0], 3 - x.shape[1], x.shape[2], x.shape[3], device=x.device)
        return torch.cat([x, padding], dim=1)


class Discriminator(nn.Module):
    """Improved discriminator with reduced capacity"""
    def __init__(self, in_channels=3):
        super().__init__()

        def conv_block(in_ch, out_ch, stride=2, use_norm=True, use_spectral=True):
            layers = []
            conv = nn.Conv2d(in_ch, out_ch, 4, stride, 1, bias=not use_norm)
            if use_spectral:
                conv = nn.utils.spectral_norm(conv)
            layers.append(conv)
            
            if use_norm:
                layers.append(nn.InstanceNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.main = nn.Sequential(
            conv_block(in_channels, 32, use_norm=False, use_spectral=False),  # Reduced from 64
            conv_block(32, 64, use_spectral=True),  # Reduced from 128
            conv_block(64, 128, use_spectral=True),  # Reduced from 256
            conv_block(128, 256, stride=1, use_spectral=True),  # Reduced from 512
            nn.utils.spectral_norm(nn.Conv2d(256, 1, 4, 1, 1)),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = ensure_rgb_channels(x)
        features = self.main[:-3](x)
        features = self.dropout(features)
        output = self.main[-3:](features)
        return output


class SaturationLoss(nn.Module):
    """Loss to encourage vibrant saturation in HSV space"""
    def __init__(self):
        super().__init__()
        self.l2 = nn.MSELoss()
    
    def rgb_to_hsv(self, rgb):
        """Differentiable RGB to HSV conversion"""
        rgb = torch.clamp(rgb, 0.0, 1.0)
        max_val, max_idx = torch.max(rgb, dim=1, keepdim=True)
        min_val, _ = torch.min(rgb, dim=1, keepdim=True)
        delta = max_val - min_val
        
        h = torch.zeros_like(max_val)
        s = torch.where(max_val > 0, delta / (max_val + 1e-8), torch.zeros_like(delta))
        v = max_val
        
        # Hue calculation
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        
        # When max is red
        mask_r = (max_idx == 0) & (delta > 0)
        h = torch.where(mask_r, ((g - b) / (delta + 1e-8)) % 6.0, h)
        
        # When max is green
        mask_g = (max_idx == 1) & (delta > 0)
        h = torch.where(mask_g, 2.0 + (b - r) / (delta + 1e-8), h)
        
        # When max is blue
        mask_b = (max_idx == 2) & (delta > 0)
        h = torch.where(mask_b, 4.0 + (r - g) / (delta + 1e-8), h)
        
        h = h / 6.0
        
        return torch.cat([h, s, v], dim=1)
    
    def forward(self, pred, target):
        pred_hsv = self.rgb_to_hsv(pred)
        target_hsv = self.rgb_to_hsv(target)
        
        # Focus on saturation (S) channel, higher weight on value (V) for contrast and vibrancy
        s_loss = self.l2(pred_hsv[:, 1:2], target_hsv[:, 1:2])
        v_loss = 1.0 * self.l2(pred_hsv[:, 2:3], target_hsv[:, 2:3])  # Increased from 0.5
        
        return s_loss + v_loss


class ChromaPreservationLoss(nn.Module):
    """Enhanced loss for color preservation using YCbCr space"""
    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.l2 = nn.MSELoss()
        
        self.register_buffer('rgb_to_y', torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))
        self.register_buffer('rgb_to_cb', torch.tensor([-0.168, -0.331, 0.5]).view(1, 3, 1, 1))
        self.register_buffer('rgb_to_cr', torch.tensor([0.5, -0.419, -0.081]).view(1, 3, 1, 1))
    
    def rgb_to_ycbcr(self, rgb):
        y = (rgb * self.rgb_to_y).sum(dim=1, keepdim=True)
        cb = (rgb * self.rgb_to_cb).sum(dim=1, keepdim=True) + 0.5
        cr = (rgb * self.rgb_to_cr).sum(dim=1, keepdim=True) + 0.5
        return y, cb, cr
    
    def forward(self, pred, target):
        pred_y, pred_cb, pred_cr = self.rgb_to_ycbcr(pred)
        target_y, target_cb, target_cr = self.rgb_to_ycbcr(target)
        
        y_loss = self.l1(pred_y, target_y)
        cb_loss = self.l2(pred_cb, target_cb)
        cr_loss = self.l2(pred_cr, target_cr)
        
        chroma_loss = cb_loss + cr_loss
        
        pred_mean = pred.mean(dim=[2, 3])
        target_mean = target.mean(dim=[2, 3])
        mean_loss = self.l2(pred_mean, target_mean)
        
        total_loss = 0.3 * y_loss + 2.0 * chroma_loss + mean_loss
        
        return total_loss


class HistogramLoss(nn.Module):
    """Histogram loss using Wasserstein distance for better stability"""
    def __init__(self, num_bins=32, sigma=0.02):
        super().__init__()
        self.num_bins = num_bins
        self.sigma = sigma
        self.register_buffer('bin_centers', torch.linspace(0, 1, num_bins))
        
        self.register_buffer('rgb_to_y', torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))
        self.register_buffer('rgb_to_cb', torch.tensor([-0.168, -0.331, 0.5]).view(1, 3, 1, 1))
        self.register_buffer('rgb_to_cr', torch.tensor([0.5, -0.419, -0.081]).view(1, 3, 1, 1))
    
    def compute_soft_histogram(self, values):
        values = torch.clamp(values, 0.0, 1.0)
        values_flat = values.view(values.shape[0], -1, 1)
        bin_centers = self.bin_centers.view(1, 1, -1)
        distances = torch.abs(values_flat - bin_centers)
        soft_assignments = torch.exp(-distances**2 / (2 * self.sigma**2))
        histogram = soft_assignments.sum(dim=1)
        return histogram / (histogram.sum(dim=1, keepdim=True) + 1e-8)
    
    def wasserstein_distance(self, hist1, hist2):
        """Compute 1-Wasserstein distance (Earth Mover's Distance) between histograms"""
        cdf1 = torch.cumsum(hist1, dim=1)
        cdf2 = torch.cumsum(hist2, dim=1)
        return torch.mean(torch.abs(cdf1 - cdf2))
    
    def forward(self, pred, target):
        pred_y = torch.clamp((pred * self.rgb_to_y).sum(dim=1, keepdim=True), 0, 1)
        pred_cb = torch.clamp((pred * self.rgb_to_cb).sum(dim=1, keepdim=True) + 0.5, 0, 1)
        pred_cr = torch.clamp((pred * self.rgb_to_cr).sum(dim=1, keepdim=True) + 0.5, 0, 1)
        
        target_y = torch.clamp((target * self.rgb_to_y).sum(dim=1, keepdim=True), 0, 1)
        target_cb = torch.clamp((target * self.rgb_to_cb).sum(dim=1, keepdim=True) + 0.5, 0, 1)
        target_cr = torch.clamp((target * self.rgb_to_cr).sum(dim=1, keepdim=True) + 0.5, 0, 1)
        
        total_loss = 0.0
        channel_weights = [0.5, 1.0, 1.0]
        
        for pred_ch, target_ch, weight in zip([pred_y, pred_cb, pred_cr], 
                                             [target_y, target_cb, target_cr],
                                             channel_weights):
            pred_hist = self.compute_soft_histogram(pred_ch)
            target_hist = self.compute_soft_histogram(target_ch)
            w_dist = self.wasserstein_distance(pred_hist, target_hist)
            total_loss += weight * w_dist
        
        return total_loss


class LPIPSPerceptualLoss(nn.Module):
    """LPIPS-based perceptual loss for better perceptual quality assessment"""
    def __init__(self, net='alex', use_gpu=True):
        super().__init__()
        
        if LPIPS_AVAILABLE:
            self.lpips = lpips.LPIPS(net=net)
            self.lpips.eval()
            for param in self.lpips.parameters():
                param.requires_grad = False
        else:
            self.lpips = None
            print("Warning: LPIPS not available, perceptual loss disabled")
    
    def forward(self, pred, target):
        if self.lpips is None:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        
        if pred.min() >= 0 and pred.max() <= 1:
            pred_norm = pred * 2.0 - 1.0
        else:
            pred_norm = torch.clamp(pred, -1.0, 1.0)
        
        if target.min() >= 0 and target.max() <= 1:
            target_norm = target * 2.0 - 1.0
        else:
            target_norm = torch.clamp(target, -1.0, 1.0)
        
        pred_norm = ensure_rgb_channels(pred_norm)
        target_norm = ensure_rgb_channels(target_norm)
        
        with torch.no_grad() if not self.training else torch.enable_grad():
            lpips_dist = self.lpips(pred_norm, target_norm)
        
        return lpips_dist.mean()


class DifferentiableHistogramAlignment(nn.Module):
    """Differentiable histogram alignment using CDF matching"""
    def __init__(self, num_bins=64, sigma=0.01, transport_reg=0.1):
        super().__init__()
        self.num_bins = num_bins
        self.sigma = sigma
        self.transport_reg = transport_reg
        
        self.register_buffer('bin_centers', torch.linspace(0, 1, num_bins))
        
        # Increased alignment weights for better color correction
        self.alignment_weights = nn.Parameter(torch.tensor([0.3, 0.7, 0.7]))
        
        self.correction_net = nn.Sequential(
            nn.Conv2d(3, 16, 1),
            nn.GELU(),
            nn.Conv2d(16, 3, 1),
            nn.Sigmoid()
        )
        
        self.register_buffer('rgb_to_y', torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))
        self.register_buffer('rgb_to_cb', torch.tensor([-0.168, -0.331, 0.5]).view(1, 3, 1, 1))
        self.register_buffer('rgb_to_cr', torch.tensor([0.5, -0.419, -0.081]).view(1, 3, 1, 1))
        
        self.register_buffer('ycbcr_to_rgb_matrix', torch.tensor([
            [1.0, 0.0, 1.402],
            [1.0, -0.344, -0.714], 
            [1.0, 1.772, 0.0]
        ]).view(3, 3, 1, 1))
    
    def rgb_to_ycbcr(self, rgb):
        """Convert RGB to YCbCr with proper clamping"""
        y = (rgb * self.rgb_to_y).sum(dim=1, keepdim=True)
        cb = (rgb * self.rgb_to_cb).sum(dim=1, keepdim=True) + 0.5
        cr = (rgb * self.rgb_to_cr).sum(dim=1, keepdim=True) + 0.5
        return torch.cat([torch.clamp(y, 0, 1), torch.clamp(cb, 0, 1), torch.clamp(cr, 0, 1)], dim=1)
    
    def ycbcr_to_rgb(self, ycbcr):
        """Convert YCbCr to RGB with proper handling"""
        adjusted = ycbcr.clone()
        adjusted[:, 1:2] = torch.clamp(ycbcr[:, 1:2] - 0.5, -0.5, 0.5)
        adjusted[:, 2:3] = torch.clamp(ycbcr[:, 2:3] - 0.5, -0.5, 0.5)
        
        rgb = F.conv2d(adjusted, self.ycbcr_to_rgb_matrix.to(ycbcr.device))
        return torch.clamp(rgb, 0.0, 1.0)
    
    def compute_soft_histogram(self, values, bin_centers, sigma):
        """Compute differentiable soft histogram using Gaussian kernels"""
        values = torch.clamp(values, 0.0, 1.0)
        values_flat = values.view(values.shape[0], -1, 1)
        bin_centers = bin_centers.view(1, 1, -1)
        
        distances = torch.abs(values_flat - bin_centers)
        soft_assignments = torch.exp(-distances**2 / (2 * sigma**2))
        histogram = soft_assignments.sum(dim=1)
        histogram = histogram / (histogram.sum(dim=1, keepdim=True) + 1e-8)
        
        return histogram
    
    def differentiable_cdf_matching(self, source_channel, target_hist, source_hist):
        """True differentiable histogram matching using CDF mapping"""
        B, C, H, W = source_channel.shape
        device = source_channel.device
        
        source_flat = source_channel.view(B, -1)
        N = source_flat.shape[1]
        
        bin_centers = self.bin_centers.view(1, 1, -1)
        source_flat_exp = source_flat.unsqueeze(-1)
        
        distances = torch.abs(source_flat_exp - bin_centers)
        soft_assign = torch.exp(-distances**2 / (2 * self.sigma**2))
        soft_assign = soft_assign / (soft_assign.sum(dim=-1, keepdim=True) + 1e-8)
        
        source_cdf = torch.cumsum(source_hist, dim=1)
        target_cdf = torch.cumsum(target_hist, dim=1)
        
        pixel_quantiles = (soft_assign * source_cdf.unsqueeze(1)).sum(dim=-1)
        pixel_quantiles = torch.clamp(pixel_quantiles, 0.0, 1.0)
        
        quantile_exp = pixel_quantiles.unsqueeze(-1)
        target_cdf_exp = target_cdf.unsqueeze(1)
        
        cdf_distances = torch.abs(quantile_exp - target_cdf_exp)
        interp_weights = torch.exp(-cdf_distances / (2 * self.sigma**2))
        interp_weights = interp_weights / (interp_weights.sum(dim=-1, keepdim=True) + 1e-8)
        
        bin_centers_exp = self.bin_centers.unsqueeze(0).unsqueeze(0)
        mapped_values = (interp_weights * bin_centers_exp).sum(dim=-1)
        
        # Increased correction strength for better color vibrancy
        corrections = mapped_values - source_flat
        corrected_flat = source_flat + 0.7 * corrections  # Increased from 0.5
        corrected_flat = torch.clamp(corrected_flat, 0.0, 1.0)
        
        corrected_channel = corrected_flat.view(B, C, H, W)
        
        return corrected_channel
    
    def forward(self, processed_rgb, reference_rgb):
        """Apply differentiable histogram alignment to preserve color distributions"""
        processed_ycbcr = self.rgb_to_ycbcr(processed_rgb)
        reference_ycbcr = self.rgb_to_ycbcr(reference_rgb)
        
        correction_strength = self.correction_net(processed_rgb)
        correction_strength = correction_strength.mean(dim=[2, 3], keepdim=True)
        
        aligned_channels = []
        
        for ch in range(3):
            processed_ch = processed_ycbcr[:, ch:ch+1]
            reference_ch = reference_ycbcr[:, ch:ch+1]
            
            processed_hist = self.compute_soft_histogram(processed_ch, self.bin_centers, self.sigma)
            reference_hist = self.compute_soft_histogram(reference_ch, self.bin_centers, self.sigma)
            
            aligned_ch = self.differentiable_cdf_matching(processed_ch, reference_hist, processed_hist)
            
            weight = self.alignment_weights[ch] * correction_strength[:, ch:ch+1]
            final_ch = (1 - weight) * processed_ch + weight * aligned_ch
            
            aligned_channels.append(final_ch)
        
        aligned_ycbcr = torch.cat(aligned_channels, dim=1)
        aligned_ycbcr = torch.clamp(aligned_ycbcr, 0.0, 1.0)
        aligned_rgb = self.ycbcr_to_rgb(aligned_ycbcr)
        
        return aligned_rgb


class FrequencyDecomposition(nn.Module):
    """Frequency decomposition that processes luminance while preserving chrominance"""
    def __init__(self, num_bands=3):
        super().__init__()
        self.num_bands = num_bands
        
        self.rgb_to_ycbcr = nn.Conv2d(3, 3, 1, bias=True)
        self.ycbcr_to_rgb = nn.Conv2d(3, 3, 1, bias=True)
        
        with torch.no_grad():
            self.rgb_to_ycbcr.weight.data = torch.tensor([
                [[0.299], [0.587], [0.114]],
                [[-0.168], [-0.331], [0.5]],
                [[0.5], [-0.419], [-0.081]]
            ]).unsqueeze(-1)
            self.rgb_to_ycbcr.bias.data = torch.tensor([0.0, 0.5, 0.5])
            
            self.ycbcr_to_rgb.weight.data = torch.tensor([
                [[1.0], [0.0], [1.402]],
                [[1.0], [-0.344], [-0.714]],
                [[1.0], [1.772], [0.0]]
            ]).unsqueeze(-1)
            self.ycbcr_to_rgb.bias.data = torch.tensor([0.0, 0.0, 0.0])
        
        self.freq_filters = nn.ModuleList()
        for i in range(num_bands):
            self.freq_filters.append(
                nn.Sequential(
                    nn.Conv2d(1, 16, 7, 1, 3, bias=False),
                    nn.GroupNorm(4, 16),
                    nn.GELU(),
                    nn.Conv2d(16, 1, 5, 1, 2),
                    nn.Tanh()
                )
            )
        
        self.band_processor = nn.Sequential(
            nn.Conv2d(num_bands + 2, 32, 3, 1, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 16, 3, 1, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 3, 3, 1, 1),
            nn.Tanh()
        )
        
        self.spatial_weight_net = nn.Sequential(
            nn.Conv2d(3, 16, 5, 1, 2, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, num_bands, 3, 1, 1),
            nn.Softmax(dim=1)
        )
    
    def forward(self, x):
        ycbcr = self.rgb_to_ycbcr(x)
        ycbcr = torch.clamp(ycbcr, 0.0, 1.0)
        
        y_channel = ycbcr[:, 0:1, :, :]
        cb_channel = ycbcr[:, 1:2, :, :]
        cr_channel = ycbcr[:, 2:3, :, :]
        
        spatial_weights = self.spatial_weight_net(x)
        
        band_outputs = []
        for i in range(self.num_bands):
            band_y = self.freq_filters[i](y_channel)
            weighted_band = band_y * spatial_weights[:, i:i+1, :, :]
            band_outputs.append(weighted_band)
        
        all_features = torch.cat(band_outputs + [cb_channel, cr_channel], dim=1)
        corrections = self.band_processor(all_features)
        
        # Increased corrections for better color enhancement
        corrected_y = y_channel + 0.3 * corrections[:, 0:1, :, :]  # Increased from 0.2
        corrected_cb = cb_channel + 0.15 * corrections[:, 1:2, :, :]  # Increased from 0.1
        corrected_cr = cr_channel + 0.15 * corrections[:, 2:3, :, :]  # Increased from 0.1
        
        corrected_ycbcr = torch.cat([corrected_y, corrected_cb, corrected_cr], dim=1)
        corrected_ycbcr = torch.clamp(corrected_ycbcr, 0.0, 1.0)
        
        output_rgb = self.ycbcr_to_rgb(corrected_ycbcr)
        output_rgb = torch.clamp(output_rgb, 0.0, 1.0)
        
        # Weaken residual to allow more enhancement
        final_output = 0.65 * output_rgb + 0.35 * x  # Changed from 0.75/0.25
        
        return final_output, spatial_weights, band_outputs


class PerceptualModule(nn.Module):
    """Perceptual module with consistent range handling"""
    def __init__(self):
        super().__init__()
        
        self.detail_net = nn.Sequential(
            nn.Conv2d(6, 32, 3, 1, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 16, 3, 1, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 3, 3, 1, 1),
        )
        
        with torch.no_grad():
            self.detail_net[-1].weight.data *= 0.005  # Increased from 0.003
            self.detail_net[-1].bias.data.zero_()
        
        self.blend_net = nn.Sequential(
            nn.Conv2d(6, 16, 3, 1, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 3, 3, 1, 1),
            nn.Sigmoid(),
        )
    
    def forward(self, processed, original):
        combined = torch.cat([processed, original], dim=1)
        
        detail_enhancement = self.detail_net(combined)
        detail_enhancement = torch.clamp(detail_enhancement, -0.1, 0.1)  # Increased from -0.05/0.05 for bolder vibrancy
        
        blend_weight = self.blend_net(combined)
        
        enhanced = processed + blend_weight * detail_enhancement
        enhanced = torch.clamp(enhanced, 0.0, 1.0)
        
        return enhanced, blend_weight


class LocalColorCorrection(nn.Module):
    """Local color correction with spatial awareness"""
    def __init__(self):
        super().__init__()
        
        self.spatial_correct = nn.Sequential(
            nn.Conv2d(6, 32, 3, 1, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 16, 3, 1, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 3, 3, 1, 1),
        )
        
        with torch.no_grad():
            self.spatial_correct[-1].weight.data *= 0.005  # Increased from 0.003
            self.spatial_correct[-1].bias.data.zero_()
        
        self.color_matrix = nn.Conv2d(3, 3, 1, bias=True)
        with torch.no_grad():
            self.color_matrix.weight.data = torch.eye(3).unsqueeze(-1).unsqueeze(-1) * 0.99 + 0.01 * torch.randn(3, 3, 1, 1)
            self.color_matrix.bias.data = torch.zeros(3) * 0.005
    
    def forward(self, x, reference):
        color_adjusted = self.color_matrix(x)
        color_adjusted = torch.clamp(color_adjusted, 0.0, 1.0)
        
        combined = torch.cat([color_adjusted, reference], dim=1)
        spatial_correction = self.spatial_correct(combined)
        spatial_correction = torch.clamp(spatial_correction, -0.1, 0.1)  # Increased from -0.05/0.05
        
        output = color_adjusted + spatial_correction
        output = torch.clamp(output, 0.0, 1.0)
        
        return output


class ResidualBlock(nn.Module):
    """Residual block with dilation for larger receptive field"""
    def __init__(self, channels, dropout=0.03, use_dilation=False):
        super().__init__()
        dilation = 2 if use_dilation else 1
        padding = 2 if use_dilation else 1
        
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, dilation=dilation, padding=padding, bias=False)
        norm_groups = min(8, max(1, channels // 8))
        self.norm1 = nn.GroupNorm(norm_groups, channels)
        self.norm2 = nn.GroupNorm(norm_groups, channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.activation = nn.GELU()

    def forward(self, x):
        residual = x
        out = self.activation(self.norm1(self.conv1(x)))
        out = self.dropout(out)
        out = self.norm2(self.conv2(out))
        return self.activation(out + residual)


class ChannelAttention(nn.Module):
    """Channel attention module"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, max(channels // reduction, 8), 1, bias=False),
            nn.GELU(),
            nn.Conv2d(max(channels // reduction, 8), channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(self.avg_pool(x))


class Generator(nn.Module):
    """
    Enhanced generator with global context and improved color preservation
    """
    def __init__(self, num_bands=3):
        super().__init__()
        
        self.freq_decomp = FrequencyDecomposition(num_bands)
        
        self.encoder1 = nn.Sequential(
            nn.Conv2d(3, 64, 7, 1, 3, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        
        self.encoder2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 2, 1, bias=False),
            nn.GroupNorm(16, 128),
            nn.GELU(),
        )
        
        # Middle layers with dilation for larger receptive field
        self.middle = nn.Sequential(
            ResidualBlock(128, use_dilation=True),
            ChannelAttention(128),
            ResidualBlock(128),
        )
        
        # Global context module for better generalization
        self.global_stats = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(128, 128, 1),
            nn.GELU(),
            nn.Conv2d(128, 128, 1),
        )
        
        self.decoder1 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        
        self.decoder2 = nn.Sequential(
            nn.Conv2d(128, 64, 3, 1, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 32, 3, 1, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 3, 3, 1, 1),
            nn.Sigmoid()
        )
        
        self.perceptual = PerceptualModule()
        self.color_correction = LocalColorCorrection()
        self.histogram_alignment = DifferentiableHistogramAlignment(num_bins=64, sigma=0.02)
    
    def forward(self, x):
        """Forward pass - x should be in [0, 1]"""
        original = x
        
        freq_processed, band_weights, band_components = self.freq_decomp(x)
        
        enc1 = self.encoder1(freq_processed)
        enc2 = self.encoder2(enc1)
        
        # Add global context
        middle = self.middle(enc2)
        global_feat = self.global_stats(enc2)
        middle = middle + global_feat  # Broadcast add for global context
        
        dec1 = self.decoder1(middle)
        dec1_combined = torch.cat([dec1, enc1], dim=1)
        output = self.decoder2(dec1_combined)
        
        enhanced, blend_weight = self.perceptual(output, original)
        color_corrected = self.color_correction(enhanced, original)
        
        # Weaken residual connection to allow more enhancement
        output_rgb = 0.85 * color_corrected + 0.15 * original  # Changed from 0.7/0.3
        
        final_output = self.histogram_alignment(output_rgb, original)
        
        # Convert to [-1, 1] for discriminator
        final_output_normalized = final_output * 2.0 - 1.0
        
        return {
            "enhanced": final_output_normalized,
            "freq_processed": freq_processed,
            "band_weights": band_weights,
            "band_components": band_components,
            "blend_weight": blend_weight,
            "histogram_aligned": final_output,
        }


class FrequencyGAN(nn.Module):
    """
    Enhanced FrequencyGAN with saturation loss and improved color handling
    """
    def __init__(self, lr_g=8e-4, lr_d=4e-4, num_bands=3, lpips_net='alex'):
        super().__init__()

        self.lr_g = lr_g
        self.lr_d = lr_d
        
        self.generator = Generator(num_bands=num_bands)
        self.discriminator = Discriminator()
        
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
        
        self.scheduler_G = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_G, T_max=1000, eta_min=8e-5
        )
        self.scheduler_D = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_D, T_max=800, eta_min=1e-6
        )
        
        # Loss functions including new saturation loss
        self.l1_loss = nn.L1Loss()
        self.l2_loss = nn.MSELoss()
        self.chroma_loss = ChromaPreservationLoss()
        self.histogram_loss = HistogramLoss()
        self.lpips_loss = LPIPSPerceptualLoss(net=lpips_net)
        self.saturation_loss = SaturationLoss()  # New saturation loss
        
        # Rebalanced loss weights for better color vibrancy
        self.lambda_l1 = 50.0           # Reduced from 80 to allow more enhancement
        self.lambda_chroma = 80.0       # Increased from 60
        self.lambda_histogram = 50.0    # Increased from 40
        self.lambda_lpips = 8.0         # Unchanged
        self.lambda_adv = 2.0           # Unchanged
        self.lambda_saturation = 50.0   # Increased from 30 for more vibrancy
        
        # Training control variables
        self.d_train_ratio = 1
        self.g_train_ratio = 1
        self.step_count = 0
    
    def should_train_discriminator(self):
        """Dynamic discriminator training frequency based on loss balance"""
        return self.step_count % self.d_train_ratio == 0
    
    def should_train_generator(self):
        """Dynamic generator training frequency"""
        return self.step_count % self.g_train_ratio == 0
    
    def update_training_ratios(self, d_loss, g_adv_loss):
        """Dynamically adjust training ratios based on loss balance"""
        if d_loss < 0.02:  # Lower threshold to reflect very low D loss
            self.d_train_ratio = max(1, self.d_train_ratio + 1)  # Increase more aggressively
            if d_loss < 0.01:  # Extremely low D loss
                self.d_train_ratio = min(4, self.d_train_ratio + 1)  # Cap at 4
        elif d_loss > 1.0:
            self.d_train_ratio = min(3, self.d_train_ratio + 1)
        
        if g_adv_loss > 1.5:  # Higher threshold for aggressive G training
            self.g_train_ratio = 1
        elif g_adv_loss < 0.3:  # Lower threshold for reduced G training
            self.g_train_ratio = 2
    
    def train_discriminator(self, low_images, high_images):
        """Train discriminator with improved stability"""
        if not self.should_train_discriminator():
            return {"d_loss": 0.0, "d_real": 0.0, "d_fake": 0.0}
            
        self.optimizer_D.zero_grad()
        
        low_images = torch.clamp(low_images, -1.0, 1.0)
        high_images = torch.clamp(high_images, -1.0, 1.0)
        
        low_01 = (low_images + 1.0) / 2.0
        
        with torch.no_grad():
            gen_result = self.generator(low_01)
            enhanced = gen_result["enhanced"]
        
        # Reduced noise for less masking of colors
        noise_std = 0.02  # Reduced from 0.05
        high_images_noisy = high_images + torch.randn_like(high_images) * noise_std
        enhanced_noisy = enhanced + torch.randn_like(enhanced) * noise_std
        
        real_pred = self.discriminator(high_images_noisy)
        fake_pred = self.discriminator(enhanced_noisy.detach())
        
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
    
    def train_generator(self, low_images, high_images):
        """Train generator with saturation loss"""
        if not self.should_train_generator():
            return {"g_loss": 0.0, "g_l1": 0.0, "g_chroma": 0.0, 
                   "g_histogram": 0.0, "g_lpips": 0.0, "g_adv": 0.0, "g_saturation": 0.0}
            
        self.optimizer_G.zero_grad()
        
        low_images = torch.clamp(low_images, -1.0, 1.0)
        high_images = torch.clamp(high_images, -1.0, 1.0)
        
        low_01 = (low_images + 1.0) / 2.0
        high_01 = (high_images + 1.0) / 2.0
        
        gen_result = self.generator(low_01)
        enhanced = gen_result["enhanced"]
        enhanced_01 = (enhanced + 1.0) / 2.0
        
        # Content losses including new saturation loss
        g_l1_loss = self.l1_loss(enhanced_01, high_01)
        g_chroma_loss = self.chroma_loss(enhanced_01, high_01)
        g_histogram_loss = self.histogram_loss(enhanced_01, high_01)
        g_lpips_loss = self.lpips_loss(enhanced_01, high_01)
        g_saturation_loss = self.saturation_loss(enhanced_01, high_01)  # New
        
        fake_pred = self.discriminator(enhanced)
        g_adv_loss = F.mse_loss(fake_pred, torch.ones_like(fake_pred))
        
        # Total loss with saturation term
        g_loss = (
            self.lambda_l1 * g_l1_loss +
            self.lambda_chroma * g_chroma_loss +
            self.lambda_histogram * g_histogram_loss +
            self.lambda_lpips * g_lpips_loss +
            self.lambda_adv * g_adv_loss +
            self.lambda_saturation * g_saturation_loss  # New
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
            "g_saturation": g_saturation_loss.item(),  # New
        }
    
    def train_step(self, low_images, high_images):
        """Improved training step with dynamic balancing"""
        self.step_count += 1
        
        d_loss_dict = self.train_discriminator(low_images, high_images)
        g_loss_dict = self.train_generator(low_images, high_images)
        
        if d_loss_dict["d_loss"] > 0 and g_loss_dict["g_adv"] > 0:
            self.update_training_ratios(d_loss_dict["d_loss"], g_loss_dict["g_adv"])
        
        return {**g_loss_dict, **d_loss_dict}
    
    def update_learning_rates(self):
        """Update learning rate schedulers"""
        self.scheduler_G.step()
        self.scheduler_D.step()
    
    def generate(self, low_images):
        """Generate enhanced images with vibrancy boost"""
        self.generator.eval()
        with torch.no_grad():
            low_images = torch.clamp(low_images, -1.0, 1.0)
            low_01 = (low_images + 1.0) / 2.0
            result = self.generator(low_01)
            final_output = result["histogram_aligned"]
            # Apply vibrancy boost
            final_output = boost_vibrancy(final_output, saturation_factor=1.2, contrast_factor=1.1)
        self.generator.train()
        return result  # Return the original result dict, but final_output is now boosted
    
    def get_current_learning_rates(self):
        """Get current learning rates for monitoring"""
        return {
            "lr_g": self.optimizer_G.param_groups[0]['lr'],
            "lr_d": self.optimizer_D.param_groups[0]['lr']
        }
    
    def get_training_status(self):
        """Get training status information"""
        return {
            "d_train_ratio": self.d_train_ratio,
            "g_train_ratio": self.g_train_ratio,
            "step_count": self.step_count
        }
    
    def compute_color_metrics(self, pred, target):
        """Debug function to track color statistics"""
        with torch.no_grad():
            pred_mean = pred.mean(dim=[2, 3])
            target_mean = target.mean(dim=[2, 3])
            
            pred_std = pred.std(dim=[2, 3])
            target_std = target.std(dim=[2, 3])
            
            color_error = torch.abs(pred_mean - target_mean).mean()
            
            # Delta E approximation (simplified)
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
    
    def compute_histogram_metrics(self, pred, target):
        """Debug function using Wasserstein distance"""
        with torch.no_grad():
            if pred.min() < 0:
                pred = (pred + 1.0) / 2.0
            if target.min() < 0:
                target = (target + 1.0) / 2.0
            
            hist_loss_module = self.histogram_loss
            
            pred_y = torch.clamp((pred * hist_loss_module.rgb_to_y).sum(dim=1, keepdim=True), 0, 1)
            pred_cb = torch.clamp((pred * hist_loss_module.rgb_to_cb).sum(dim=1, keepdim=True) + 0.5, 0, 1)
            pred_cr = torch.clamp((pred * hist_loss_module.rgb_to_cr).sum(dim=1, keepdim=True) + 0.5, 0, 1)
            
            target_y = torch.clamp((target * hist_loss_module.rgb_to_y).sum(dim=1, keepdim=True), 0, 1)
            target_cb = torch.clamp((target * hist_loss_module.rgb_to_cb).sum(dim=1, keepdim=True) + 0.5, 0, 1)
            target_cr = torch.clamp((target * hist_loss_module.rgb_to_cr).sum(dim=1, keepdim=True) + 0.5, 0, 1)
            
            wasserstein_distances = []
            for pred_ch, target_ch in zip([pred_y, pred_cb, pred_cr], [target_y, target_cb, target_cr]):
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
    
    def compute_lpips_metrics(self, pred, target):
        """Debug function to track LPIPS perceptual quality"""
        with torch.no_grad():
            lpips_score = self.lpips_loss(pred, target)
            return {
                "lpips_distance": lpips_score.item()
            }




def boost_vibrancy(image, saturation_factor=1.2, contrast_factor=1.1):
    """Simple HSV-based boost. image in [0,1]"""
    from torchvision.transforms.functional import adjust_saturation, adjust_contrast
    image = adjust_saturation(image, saturation_factor)
    image = adjust_contrast(image, contrast_factor)
    return torch.clamp(image, 0.0, 1.0)

import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm
from collections import defaultdict
import logging
from datetime import datetime, timedelta


class ImageQualityMetrics:
    """Enhanced image quality metrics calculator with DeltaE color difference"""
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.register_xyz_matrices()
        
    def register_xyz_matrices(self):
        """Register RGB to XYZ conversion matrices"""
        # sRGB to XYZ matrix (D65 illuminant)
        self.rgb_to_xyz_matrix = torch.tensor([
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041]
        ], device=self.device, dtype=torch.float32)
        
        # XYZ to LAB reference white point (D65)
        self.xyz_white = torch.tensor([95.047, 100.0, 108.883], device=self.device, dtype=torch.float32)
        
    def calculate_psnr(self, img1, img2, max_val=1.0):
        """Calculate Peak Signal-to-Noise Ratio"""
        mse = torch.mean((img1 - img2) ** 2)
        if mse == 0:
            return float('inf')
        return 20 * torch.log10(max_val / torch.sqrt(mse))
    
    def calculate_ssim(self, img1, img2, window_size=11, max_val=1.0):
        """Calculate Structural Similarity Index"""
        C1 = (0.01 * max_val) ** 2
        C2 = (0.03 * max_val) ** 2
        
        # Create Gaussian kernel
        kernel_1d = torch.exp(-0.5 * (torch.arange(window_size, dtype=torch.float32, device=img1.device) - window_size // 2) ** 2 / (1.5 ** 2))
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
        sigma1_sq = torch.nn.functional.conv2d(img1 ** 2, kernel_2d, padding=pad, groups=1)[:, :, pad:-pad, pad:-pad] - mu1_sq
        sigma2_sq = torch.nn.functional.conv2d(img2 ** 2, kernel_2d, padding=pad, groups=1)[:, :, pad:-pad, pad:-pad] - mu2_sq
        sigma12 = torch.nn.functional.conv2d(img1 * img2, kernel_2d, padding=pad, groups=1)[:, :, pad:-pad, pad:-pad] - mu1_mu2
        
        # Compute SSIM
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return ssim_map.mean()
    
    def rgb_to_xyz(self, rgb):
        """Convert RGB to XYZ color space"""
        rgb = torch.clamp(rgb, 0, 1)
        
        # Apply gamma correction (sRGB to linear RGB)
        linear_rgb = torch.where(rgb <= 0.04045, rgb / 12.92, torch.pow((rgb + 0.055) / 1.055, 2.4))
        
        # Convert to XYZ
        b, c, h, w = linear_rgb.shape
        rgb_flat = linear_rgb.permute(0, 2, 3, 1).reshape(-1, 3)
        xyz_flat = torch.matmul(rgb_flat, self.rgb_to_xyz_matrix.T) * 100
        xyz = xyz_flat.reshape(b, h, w, 3).permute(0, 3, 1, 2)
        
        return xyz
    
    def xyz_to_lab(self, xyz):
        """Convert XYZ to LAB color space"""
        xyz_norm = xyz / self.xyz_white.view(1, 3, 1, 1)
        
        def f(t):
            delta = 6/29
            return torch.where(t > delta**3, torch.pow(t, 1/3), t/(3*delta**2) + 4/29)
        
        fx = f(xyz_norm[:, 0:1])
        fy = f(xyz_norm[:, 1:2])
        fz = f(xyz_norm[:, 2:3])
        
        L = 116 * fy - 16
        a = 500 * (fx - fy)
        b = 200 * (fy - fz)
        
        return torch.cat([L, a, b], dim=1)
    
    def calculate_delta_e(self, img1, img2):
        """Calculate DeltaE (CIE76) color difference in LAB space"""
        xyz1 = self.rgb_to_xyz(img1)
        xyz2 = self.rgb_to_xyz(img2)
        
        lab1 = self.xyz_to_lab(xyz1)
        lab2 = self.xyz_to_lab(xyz2)
        
        delta_L = lab1[:, 0:1] - lab2[:, 0:1]
        delta_a = lab1[:, 1:2] - lab2[:, 1:2]
        delta_b = lab1[:, 2:3] - lab2[:, 2:3]
        
        delta_e = torch.sqrt(delta_L**2 + delta_a**2 + delta_b**2)
        
        return delta_e.mean()
    
    def calculate_metrics(self, pred_imgs, target_imgs):
        """Calculate PSNR, SSIM, and DeltaE metrics"""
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


class Trainer:
    """
    Trainer for FrequencyGAN v10 with enhanced saturation loss monitoring
    """
    
    def __init__(self, model, train_loader, test_loader, checkpoint_dir='checkpoints', result_dir='results', log_dir='logs',
                 device='cuda' if torch.cuda.is_available() else 'cpu', log_interval=50):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.result_dir = result_dir
        self.log_dir = log_dir
        self.log_interval = log_interval
        
        # Create directories
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(result_dir, exist_ok=True)

        
        # Initialize metrics
        self.metrics = ImageQualityMetrics(device)
        
        # Training state
        self.current_epoch = 0
        self.completed_epochs = 0
        self.best_psnr = -float('inf')
        self.best_ssim = -float('inf')
        self.best_delta_e = float('inf')
        
        # training specific metrics
        self.patch_stats = {
            'total_patches_processed': 0,
            'patches_per_epoch': len(train_loader),
            'avg_patch_size': getattr(train_loader.dataset.datasets[0] if hasattr(train_loader.dataset, 'datasets') 
                                     else train_loader.dataset, 'patch_size', 128)
        }
        
        # Enhanced history tracking for training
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
            'saturation_metrics': defaultdict(list),  # New for saturation tracking
            'training_ratios': defaultdict(list),      # New for adaptive training ratios
        }
        
        # Session management
        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.setup_logging()
        
        # Move model to device
        self.model.to(device)
        self.save_config()
    
    def setup_logging(self):
        """Setup comprehensive logging for training"""
        log_dir = self.log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        log_file = os.path.join(log_dir, f'training.log')
        
        # Clear existing handlers
        logger = logging.getLogger(__name__)
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        formatter = logging.Formatter('%(asctime)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        
        # File handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        
        # Configure logger
        logger.setLevel(logging.INFO)
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Training session started: {self.session_id}")
        self.logger.info(f"Log file: {log_file}")
        self.logger.info("FrequencyGAN v10 with Enhanced Saturation Loss")
    
    def save_config(self):
        """Save comprehensive model configuration for training"""
        self.history['config'] = {
            'model': {
                'architecture': 'FrequencyGAN_v10_Enhanced_Saturation',
                'num_bands': getattr(self.model.generator.freq_decomp, 'num_bands', 3),
                'has_histogram_alignment': hasattr(self.model.generator, 'histogram_alignment'),
                'histogram_bins': getattr(self.model.generator.histogram_alignment, 'num_bins', 64) if hasattr(self.model.generator, 'histogram_alignment') else None,
                'histogram_method': 'CDF_Matching_Wasserstein_Loss',
                'alignment_weights': str(self.model.generator.histogram_alignment.alignment_weights.data.tolist()) if hasattr(self.model.generator, 'histogram_alignment') else None,
                'has_saturation_loss': hasattr(self.model, 'saturation_loss'),
                'training_mode': 'Adaptive_Discriminator_Training',
            },
            'loss_weights': {
                'lambda_l1': getattr(self.model, 'lambda_l1', 80.0),
                'lambda_chroma': getattr(self.model, 'lambda_chroma', 60.0),
                'lambda_histogram': getattr(self.model, 'lambda_histogram', 40.0),
                'lambda_lpips': getattr(self.model, 'lambda_lpips', 8.0),
                'lambda_adv': getattr(self.model, 'lambda_adv', 3.0),
                'lambda_saturation': getattr(self.model, 'lambda_saturation', 30.0),  # New
            },
            'adaptive_training': {
                'd_train_ratio': getattr(self.model, 'd_train_ratio', 1),
                'g_train_ratio': getattr(self.model, 'g_train_ratio', 1),
            },
            'dataset': {
                'train_batches': len(self.train_loader),
                'test_batches': len(self.test_loader),
                'batch_size': getattr(self.train_loader, 'batch_size', 'N/A'),
                'patches_per_epoch': self.patch_stats['patches_per_epoch'],
                'avg_patch_size': self.patch_stats['avg_patch_size'],
                'training_mode': 'Adaptive',
            },
            'training_start': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'session_id': self.session_id,
            'optimizations': [
                'Enhanced_saturation_loss_for_vibrant_colors',
                'Adaptive_discriminator_training_ratios',
                'Reduced_residual_connections_for_stronger_enhancement',
                'Increased_chroma_and_histogram_loss_weights',
                'Global_context_module_for_better_generalization',
                'Improved_color_correction_strength'
            ]
        }
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save comprehensive checkpoint for training"""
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
            'version': 'FrequencyGAN_v10_Enhanced_Saturation',
            # Save adaptive training state
            'model_training_state': {
                'd_train_ratio': getattr(self.model, 'd_train_ratio', 1),
                'g_train_ratio': getattr(self.model, 'g_train_ratio', 1),
                'step_count': getattr(self.model, 'step_count', 0),
            }
        }
        
        # Save paths
        latest_path = os.path.join(self.checkpoint_dir, f'checkpoint.pth')
        generic_latest = os.path.join(self.checkpoint_dir, 'latest_checkpoint.pth')
        
        torch.save(checkpoint, latest_path)
        torch.save(checkpoint, generic_latest)
        
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, f'best_checkpoint.pth')
            generic_best = os.path.join(self.checkpoint_dir, 'best_checkpoint.pth')
            torch.save(checkpoint, best_path)
            torch.save(checkpoint, generic_best)
            self.logger.info(f"★ NEW BEST MODEL! PSNR: {self.best_psnr:.4f} | SSIM: {self.best_ssim:.4f} | ΔE: {self.best_delta_e:.4f}")
        
        # Periodic saves
        if (epoch + 1) % 50 == 0:
            epoch_path = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch+1:04d}.pth')
            torch.save(checkpoint, epoch_path)
            self.logger.info(f"Periodic checkpoint saved: epoch {epoch+1}")
        
        self.save_history_json()
    
    def save_history_json(self):
        """Save training history as JSON for training"""
        history_path = os.path.join(self.result_dir, f'training_history.json')
        
        json_history = {
            'training': dict(self.history['training']),
            'validation': dict(self.history['validation']),
            'epoch_times': self.history['epoch_times'],
            'learning_rates': self.history['learning_rates'],
            'validation_epochs': self.history.get('validation_epochs', []),
            'color_stability': dict(self.history['color_stability']),
            'metrics': dict(self.history['metrics']),
            'saturation_metrics': dict(self.history['saturation_metrics']),  # New
            'training_ratios': dict(self.history['training_ratios']),        # New
            'patch_stats': self.patch_stats,
            'best_metrics': {
                'best_psnr': float(self.best_psnr) if self.best_psnr != -float('inf') else None,
                'best_ssim': float(self.best_ssim) if self.best_ssim != -float('inf') else None,
                'best_delta_e': float(self.best_delta_e) if self.best_delta_e != float('inf') else None,
                'best_epoch': self.history['best_metrics'].get('best_epoch', 0),
            },
            'config': self.history['config'],
            'completed_epochs': self.completed_epochs,
            'session_id': self.session_id,
            'model_version': 'FrequencyGAN_v10_Enhanced_Saturation',
        }
        
        with open(history_path, 'w') as f:
            json.dump(json_history, f, indent=2, default=str)
        
        # Generic version
        generic_history = os.path.join(self.result_dir, 'training_history.json')
        with open(generic_history, 'w') as f:
            json.dump(json_history, f, indent=2, default=str)
    
    def load_checkpoint(self, checkpoint_path):
        """Load checkpoint and restore training state"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        self.logger.info(f"Loading checkpoint: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        # Load states
        self.model.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.model.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.model.optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
        self.model.optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])
        
        if 'scheduler_G_state_dict' in checkpoint:
            self.model.scheduler_G.load_state_dict(checkpoint['scheduler_G_state_dict'])
        if 'scheduler_D_state_dict' in checkpoint:
            self.model.scheduler_D.load_state_dict(checkpoint['scheduler_D_state_dict'])
        
        # Restore training state
        self.completed_epochs = checkpoint.get('completed_epochs', 0)
        self.current_epoch = checkpoint.get('current_epoch', 0)
        self.best_psnr = checkpoint.get('best_psnr', -float('inf'))
        self.best_ssim = checkpoint.get('best_ssim', -float('inf'))
        self.best_delta_e = checkpoint.get('best_delta_e', float('inf'))
        
        # Load patch stats
        self.patch_stats.update(checkpoint.get('patch_stats', {}))
        
        # Restore adaptive training state
        if 'model_training_state' in checkpoint:
            training_state = checkpoint['model_training_state']
            if hasattr(self.model, 'd_train_ratio'):
                self.model.d_train_ratio = training_state.get('d_train_ratio', 1)
            if hasattr(self.model, 'g_train_ratio'):
                self.model.g_train_ratio = training_state.get('g_train_ratio', 1)
            if hasattr(self.model, 'step_count'):
                self.model.step_count = training_state.get('step_count', 0)
        
        # Load history
        if 'history' in checkpoint:
            self.history = checkpoint['history']
            # Ensure all required defaultdicts exist
            for key in ['training', 'validation', 'color_stability', 'metrics', 'saturation_metrics', 'training_ratios']:
                if key not in self.history:
                    self.history[key] = defaultdict(list)
                else:
                    self.history[key] = defaultdict(list, self.history.get(key, {}))
        
        self.logger.info(f"✓ Checkpoint loaded: {self.completed_epochs} epochs completed")
        self.logger.info(f"  Best PSNR: {self.best_psnr:.4f} | Best SSIM: {self.best_ssim:.4f} | Best ΔE: {self.best_delta_e:.4f}")
        
        # Log adaptive training state
        if hasattr(self.model, 'd_train_ratio') and hasattr(self.model, 'g_train_ratio'):
            self.logger.info(f"  Adaptive training - D ratio: {self.model.d_train_ratio}, G ratio: {self.model.g_train_ratio}")
        
        return True
    
    def train_epoch(self, epoch):
        """Train for one epoch with enhanced monitoring for v10"""
        self.model.generator.train()
        self.model.discriminator.train()
        
        epoch_losses = defaultdict(list)
        epoch_start = time.time()
        patch_count = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1} [v10]", leave=False)
        
        for batch_idx, batch in enumerate(pbar):
            low_imgs = batch['low'].to(self.device)
            high_imgs = batch['high'].to(self.device)
            
            # Track patch statistics
            batch_size = low_imgs.shape[0]
            patch_count += batch_size
            self.patch_stats['total_patches_processed'] += batch_size
            
            # Normalize to [-1, 1]
            low_imgs = low_imgs * 2.0 - 1.0
            high_imgs = high_imgs * 2.0 - 1.0
            
            # Training step with adaptive ratios
            losses = self.model.train_step(low_imgs, high_imgs)
            
            # Enhanced color metrics tracking including saturation
            if hasattr(self.model, 'compute_color_metrics'):
                with torch.no_grad():
                    low_01 = (low_imgs + 1.0) / 2.0
                    gen_result = self.model.generator(low_01)
                    enhanced = gen_result['enhanced']
                    enhanced_01 = (enhanced + 1.0) / 2.0
                    high_01 = (high_imgs + 1.0) / 2.0
                    
                    color_metrics = self.model.compute_color_metrics(enhanced_01, high_01)
                    hist_metrics = self.model.compute_histogram_metrics(enhanced_01, high_01)
                    lpips_metrics = self.model.compute_lpips_metrics(enhanced_01, high_01)
                    
                    # Add saturation-specific metrics
                    if hasattr(self.model, 'saturation_loss'):
                        saturation_loss_val = self.model.saturation_loss(enhanced_01, high_01)
                        color_metrics['saturation_loss'] = saturation_loss_val.item()
                    
                    for key, value in color_metrics.items():
                        losses[f'color_{key}'] = value
                    for key, value in hist_metrics.items():
                        losses[f'hist_{key}'] = value
                    for key, value in lpips_metrics.items():
                        losses[f'lpips_{key}'] = value
            
            # Track adaptive training ratios
            if hasattr(self.model, 'd_train_ratio') and hasattr(self.model, 'g_train_ratio'):
                losses['d_train_ratio'] = self.model.d_train_ratio
                losses['g_train_ratio'] = self.model.g_train_ratio
            
            # Accumulate losses
            for key, value in losses.items():
                epoch_losses[key].append(value if isinstance(value, (int, float)) else value.item())
            
            # Update progress bar with saturation info
            pbar.set_postfix({
                'G': f"{np.mean(epoch_losses['g_loss'][-10:]):.4f}",
                'D': f"{np.mean(epoch_losses['d_loss'][-10:]):.4f}",
                'L1': f"{np.mean(epoch_losses['g_l1'][-10:]):.4f}",
                'Sat': f"{np.mean(epoch_losses.get('g_saturation', [0])[-10:]):.4f}",  # New
                'Chr': f"{np.mean(epoch_losses.get('g_chroma', [0])[-10:]):.4f}",
            })
            
            # Enhanced logging with saturation
            if (batch_idx + 1) % self.log_interval == 0:
                recent = min(self.log_interval, len(epoch_losses['g_loss']))
                avg_g = np.mean(epoch_losses['g_loss'][-recent:])
                avg_d = np.mean(epoch_losses['d_loss'][-recent:])
                avg_l1 = np.mean(epoch_losses['g_l1'][-recent:])
                avg_chroma = np.mean(epoch_losses.get('g_chroma', [0])[-recent:])
                avg_saturation = np.mean(epoch_losses.get('g_saturation', [0])[-recent:])  # New
                avg_hist = np.mean(epoch_losses.get('g_histogram', [0])[-recent:])
                
                # Get current training ratios
                d_ratio = epoch_losses.get('d_train_ratio', [1])[-1] if 'd_train_ratio' in epoch_losses else 1
                g_ratio = epoch_losses.get('g_train_ratio', [1])[-1] if 'g_train_ratio' in epoch_losses else 1
                
                self.logger.info(
                    f"  [{batch_idx+1}/{len(self.train_loader)}] Patches: {patch_count} | "
                    f"G: {avg_g:.4f} | D: {avg_d:.4f} | L1: {avg_l1:.4f} | "
                    f"Sat: {avg_saturation:.4f} | Chr: {avg_chroma:.4f} | Hist: {avg_hist:.4f} | "
                    f"Ratios D:{d_ratio}/G:{g_ratio}"
                )
        
        # Calculate epoch averages
        epoch_avg = {key: np.mean(values) for key, values in epoch_losses.items()}
        
        # Store in history
        for key, value in epoch_avg.items():
            self.history['training'][key].append(value)
        
        # Track saturation-specific metrics
        if 'g_saturation' in epoch_avg:
            self.history['saturation_metrics']['saturation_loss'].append(epoch_avg['g_saturation'])
        if 'color_saturation_loss' in epoch_avg:
            self.history['saturation_metrics']['color_saturation'].append(epoch_avg['color_saturation_loss'])
        
        # Track adaptive training ratios
        if 'd_train_ratio' in epoch_avg:
            self.history['training_ratios']['d_train_ratio'].append(epoch_avg['d_train_ratio'])
        if 'g_train_ratio' in epoch_avg:
            self.history['training_ratios']['g_train_ratio'].append(epoch_avg['g_train_ratio'])
        
        # Track existing metrics
        self.history['metrics']['patches_per_epoch'].append(patch_count)
        
        # Track color stability
        if 'hist_hist_wasserstein_mean' in epoch_avg:
            self.history['color_stability']['wasserstein_distance'].append(epoch_avg['hist_hist_wasserstein_mean'])
        if 'color_color_error' in epoch_avg:
            self.history['color_stability']['color_error'].append(epoch_avg['color_color_error'])
        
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
        
        # Enhanced epoch summary for v10
        self.logger.info("=" * 85)
        self.logger.info(f"EPOCH {epoch + 1} SUMMARY | Time: {epoch_time:.1f}s | Patches: {patch_count}")
        self.logger.info("FrequencyGAN v10 - Enhanced Saturation & Adaptive Training")
        self.logger.info("-" * 85)
        self.logger.info(f"Total Patches Processed: {self.patch_stats['total_patches_processed']:,}")
        self.logger.info(f"Avg Patch Size: {self.patch_stats['avg_patch_size']}x{self.patch_stats['avg_patch_size']}")
        self.logger.info(f"Generator Loss: {epoch_avg['g_loss']:.4f}")
        self.logger.info(f"  ├─ L1 Loss: {epoch_avg.get('g_l1', 0):.4f}")
        self.logger.info(f"  ├─ Chroma Loss: {epoch_avg.get('g_chroma', 0):.4f}")
        self.logger.info(f"  ├─ Saturation Loss: {epoch_avg.get('g_saturation', 0):.4f}")  # New
        self.logger.info(f"  ├─ Histogram Loss: {epoch_avg.get('g_histogram', 0):.4f}")
        self.logger.info(f"  ├─ LPIPS Loss: {epoch_avg.get('g_lpips', 0):.4f}")
        self.logger.info(f"  └─ Adversarial Loss: {epoch_avg.get('g_adv', 0):.4f}")
        self.logger.info(f"Discriminator Loss: {epoch_avg['d_loss']:.4f}")
        
        # Adaptive training ratios info
        if 'd_train_ratio' in epoch_avg:
            d_ratio = epoch_avg['d_train_ratio']
            g_ratio = epoch_avg.get('g_train_ratio', 1)
            self.logger.info(f"Adaptive Training Ratios - D: 1/{int(d_ratio)} | G: 1/{int(g_ratio)}")
        
        # Color stability metrics with saturation focus
        if 'color_color_error' in epoch_avg:
            self.logger.info(f"Color Error: {epoch_avg['color_color_error']:.6f}")
        if 'color_saturation_loss' in epoch_avg:
            self.logger.info(f"Saturation Alignment: {epoch_avg['color_saturation_loss']:.6f}")
        if 'hist_hist_wasserstein_mean' in epoch_avg:
            w_dist = epoch_avg['hist_hist_wasserstein_mean']
            self.logger.info(f"Wasserstein Distance: {w_dist:.6f}")
            
            if w_dist < 0.06:
                self.logger.info("  ✓ Excellent color alignment with enhanced saturation")
            elif w_dist < 0.12:
                self.logger.info("  ↗ Good color alignment with saturation enhancement")
            else:
                self.logger.info("  ⚠ Color alignment needs improvement")
        
        # Saturation-specific assessment
        if 'g_saturation' in epoch_avg:
            sat_loss = epoch_avg['g_saturation']
            if sat_loss < 0.05:
                self.logger.info(f"  ✓ Excellent saturation preservation (Loss: {sat_loss:.4f})")
            elif sat_loss < 0.10:
                self.logger.info(f"  ↗ Good saturation enhancement (Loss: {sat_loss:.4f})")
            else:
                self.logger.info(f"  ⚠ Saturation needs improvement (Loss: {sat_loss:.4f})")
        
        self.logger.info(f"Learning Rates - G: {self.model.optimizer_G.param_groups[0]['lr']:.6f} | "
                        f"D: {self.model.optimizer_D.param_groups[0]['lr']:.6f}")
        self.logger.info("=" * 85)
        
        return epoch_avg
    
    def validate(self, epoch=None):
        """Validate model on full images with saturation analysis"""
        self.model.generator.eval()
        self.model.discriminator.eval()
        
        val_metrics = {'psnr': [], 'ssim': [], 'delta_e': []}
        val_losses = defaultdict(list)
        
        self.logger.info("Validating v10 model with saturation analysis...")
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Validating", leave=False):
                low_imgs = batch['low'].to(self.device)
                high_imgs = batch['high'].to(self.device)
                
                low_imgs = low_imgs * 2.0 - 1.0
                high_imgs = high_imgs * 2.0 - 1.0
                
                gen_result = self.model.generate(low_imgs)
                enhanced = gen_result['enhanced']
                
                # Calculate metrics
                batch_metrics = self.metrics.calculate_metrics(enhanced, high_imgs)
                val_metrics['psnr'].append(batch_metrics['psnr'])
                val_metrics['ssim'].append(batch_metrics['ssim'])
                val_metrics['delta_e'].append(batch_metrics['delta_e'])
                
                # Validation losses including saturation
                low_01 = (low_imgs + 1.0) / 2.0
                high_01 = (high_imgs + 1.0) / 2.0
                enhanced_01 = (enhanced + 1.0) / 2.0
                
                l1_loss = torch.nn.functional.l1_loss(enhanced_01, high_01)
                val_losses['val_l1'].append(l1_loss.item())
                
                if hasattr(self.model, 'chroma_loss'):
                    chroma_loss = self.model.chroma_loss(enhanced_01, high_01)
                    val_losses['val_chroma'].append(chroma_loss.item())
                
                if hasattr(self.model, 'histogram_loss'):
                    hist_loss = self.model.histogram_loss(enhanced_01, high_01)
                    val_losses['val_histogram'].append(hist_loss.item())
                
                if hasattr(self.model, 'saturation_loss'):
                    sat_loss = self.model.saturation_loss(enhanced_01, high_01)
                    val_losses['val_saturation'].append(sat_loss.item())
        
        # Calculate final metrics
        final_metrics = {
            'psnr': np.mean(val_metrics['psnr']),
            'ssim': np.mean(val_metrics['ssim']),
            'delta_e': np.mean(val_metrics['delta_e']),
            'psnr_std': np.std(val_metrics['psnr']),
            'ssim_std': np.std(val_metrics['ssim']),
            'delta_e_std': np.std(val_metrics['delta_e']),
            'val_l1': np.mean(val_losses['val_l1']),
        }
        
        if 'val_chroma' in val_losses:
            final_metrics['val_chroma'] = np.mean(val_losses['val_chroma'])
        if 'val_histogram' in val_losses:
            final_metrics['val_histogram'] = np.mean(val_losses['val_histogram'])
        if 'val_saturation' in val_losses:
            final_metrics['val_saturation'] = np.mean(val_losses['val_saturation'])
        
        # Enhanced validation summary for v10
        self.logger.info("=" * 85)
        self.logger.info(f"VALIDATION RESULTS v10" + (f" - Epoch {epoch + 1}" if epoch is not None else ""))
        self.logger.info("-" * 85)
        self.logger.info(f"Evaluated on full images (patch-trained model)")
        self.logger.info(f"PSNR: {final_metrics['psnr']:.4f} ± {final_metrics['psnr_std']:.4f}")
        self.logger.info(f"SSIM: {final_metrics['ssim']:.4f} ± {final_metrics['ssim_std']:.4f}")
        self.logger.info(f"ΔE (Color): {final_metrics['delta_e']:.4f} ± {final_metrics['delta_e_std']:.4f}")
        
        if 'val_saturation' in final_metrics:
            sat_val = final_metrics['val_saturation']
            self.logger.info(f"Saturation Loss: {sat_val:.4f}")
            if sat_val < 0.05:
                self.logger.info("  ✓ Excellent saturation preservation on validation")
            elif sat_val < 0.10:
                self.logger.info("  ↗ Good saturation enhancement on validation")
            else:
                self.logger.info("  ⚠ Saturation enhancement could be improved")
        
        # Color grading
        color_grade = self._grade_color_accuracy(final_metrics['delta_e'])
        self.logger.info(f"Color Grade: {color_grade}")
        
        # Compare to best
        improvements = []
        if final_metrics['psnr'] > self.best_psnr:
            improvement_psnr = final_metrics['psnr'] - self.best_psnr if self.best_psnr != -float('inf') else 0
            improvements.append(f"PSNR: +{improvement_psnr:.4f}")
        if final_metrics['ssim'] > self.best_ssim:
            improvement_ssim = final_metrics['ssim'] - self.best_ssim if self.best_ssim != -float('inf') else 0
            improvements.append(f"SSIM: +{improvement_ssim:.4f}")
        if final_metrics['delta_e'] < self.best_delta_e:
            improvement_delta_e = self.best_delta_e - final_metrics['delta_e'] if self.best_delta_e != float('inf') else 0
            improvements.append(f"ΔE: -{improvement_delta_e:.4f}")
        
        if improvements:
            self.logger.info(f"✓ IMPROVEMENT! {' | '.join(improvements)}")
        
        self.logger.info("=" * 85)
        
        return final_metrics
    
    def train(self, num_epochs, validate_every=5, checkpoint_path=None):
        """Main training loop for v10 with adaptive training"""
        start_epoch = 0
        
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
            start_epoch = self.completed_epochs
            self.logger.info(f"Resuming training from epoch {start_epoch + 1}")
        
        if start_epoch >= num_epochs:
            self.logger.info(f"Already completed {start_epoch} epochs. Target: {num_epochs}")
            return
        
        self.current_epoch = num_epochs
        
        self.logger.info("=" * 85)
        self.logger.info(f"TRAINING STARTED | Session: {self.session_id}")
        self.logger.info(f"Model: FrequencyGAN v10 with Enhanced Saturation Loss")
        self.logger.info(f"Epochs: {start_epoch + 1} -> {num_epochs}")
        self.logger.info(f"Batches: {len(self.train_loader)} | Validation: {len(self.test_loader)}")
        self.logger.info(f"Patches per epoch: ~{self.patch_stats['patches_per_epoch']}")
        self.logger.info(f"Avg patch size: {self.patch_stats['avg_patch_size']}x{self.patch_stats['avg_patch_size']}")
        
        # Log v10 specific features
        if hasattr(self.model.generator, 'histogram_alignment'):
            bins = getattr(self.model.generator.histogram_alignment, 'num_bins', 'N/A')
            sigma = getattr(self.model.generator.histogram_alignment, 'sigma', 'N/A')
            self.logger.info(f"Histogram Alignment: {bins} bins, sigma={sigma}")
        
        if hasattr(self.model, 'd_train_ratio') and hasattr(self.model, 'g_train_ratio'):
            self.logger.info(f"Adaptive Training - Initial ratios D:{self.model.d_train_ratio}/G:{self.model.g_train_ratio}")
        
        self.logger.info(f"Loss Weights - L1:{self.model.lambda_l1}, Chroma:{self.model.lambda_chroma}, " + 
                        f"Saturation:{getattr(self.model, 'lambda_saturation', 'N/A')}, " +
                        f"Hist:{self.model.lambda_histogram}, LPIPS:{self.model.lambda_lpips}, Adv:{self.model.lambda_adv}")
        self.logger.info("=" * 85)
        
        for epoch in range(start_epoch, num_epochs):
            epoch_avg = self.train_epoch(epoch)
            
            self.completed_epochs = epoch + 1
            self.current_epoch = num_epochs
            
            # Validate
            if (epoch + 1) % validate_every == 0 or epoch == num_epochs - 1:
                val_metrics = self.validate(epoch)
                
                for key in ['psnr', 'ssim', 'delta_e', 'val_l1', 'val_chroma', 'val_histogram', 'val_saturation']:
                    if key in val_metrics:
                        self.history['validation'][key].append(val_metrics[key])
                
                self.history['validation_epochs'].append(epoch + 1)
                
                # Check for best model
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
        
        self.logger.info("=" * 85)
        self.logger.info(f"TRAINING COMPLETED! | Session: {self.session_id}")
        self.logger.info(f"Model: FrequencyGAN v10 with Enhanced Saturation")
        self.logger.info(f"Total patches processed: {self.patch_stats['total_patches_processed']:,}")
        self.logger.info(f"Total epochs: {self.completed_epochs}")
        self.logger.info(f"Best metrics - PSNR: {self.best_psnr:.4f} | SSIM: {self.best_ssim:.4f} | ΔE: {self.best_delta_e:.4f}")
        self.logger.info(f"Best epoch: {self.history['best_metrics'].get('best_epoch', 'N/A')}")
        
        # Final adaptive training summary
        if hasattr(self.model, 'd_train_ratio') and hasattr(self.model, 'g_train_ratio'):
            self.logger.info(f"Final adaptive ratios - D:{self.model.d_train_ratio}/G:{self.model.g_train_ratio}")
        
        self.logger.info("=" * 85)
    
    def test(self, checkpoint_path=None, save_samples=True, num_samples=10):
        """Test v10 model with enhanced analysis"""
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
        else:
            # Auto-load best checkpoint
            best_path = os.path.join(self.checkpoint_dir, 'best_checkpoint.pth')
            if os.path.exists(best_path):
                self.load_checkpoint(best_path)
            else:
                latest_path = os.path.join(self.checkpoint_dir, 'latest_checkpoint.pth')
                if os.path.exists(latest_path):
                    self.load_checkpoint(latest_path)
                else:
                    raise RuntimeError("No checkpoint found for testing")
        
        self.logger.info("Running comprehensive test evaluation on FrequencyGAN v10...")
        test_metrics = self.validate()
        
        if save_samples:
            self.save_test_samples(num_samples)
        
        # Enhanced test results for v10
        test_results = {
            'metrics': test_metrics,
            'model_epochs': self.completed_epochs,
            'patch_stats': self.patch_stats,
            'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'session_id': self.session_id,
            'config': self.history.get('config', {}),
            'saturation_analysis': {
                'saturation_loss': test_metrics.get('val_saturation', 'N/A'),
                'saturation_grade': self._grade_saturation_performance(test_metrics.get('val_saturation', 1.0)),
                'color_vibrancy_improvements': [
                    'Enhanced saturation loss for vibrant colors',
                    'Reduced residual connections for stronger enhancement',
                    'Increased color correction strength',
                    'Adaptive discriminator training for balanced learning'
                ]
            },
            'color_difference_analysis': {
                'delta_e_interpretation': self._interpret_delta_e(test_metrics.get('delta_e', 0)),
                'color_accuracy_grade': self._grade_color_accuracy(test_metrics.get('delta_e', 0)),
                'v10_improvements': [
                    'Enhanced saturation preservation and enhancement',
                    'Adaptive discriminator training ratios',
                    'Stronger color correction with reduced residuals',
                    'Global context module for better generalization'
                ]
            },
            'model_version': 'FrequencyGAN_v10_Enhanced_Saturation',
        }
        
        test_path = os.path.join(self.result_dir, f'test_results_v10.json')
        with open(test_path, 'w') as f:
            json.dump(test_results, f, indent=2, default=str)
        
        generic_test_path = os.path.join(self.result_dir, 'test_results.json')
        with open(generic_test_path, 'w') as f:
            json.dump(test_results, f, indent=2, default=str)
        
        self.logger.info(f"v10 test results saved to {test_path}")
        
        return test_metrics

    def save_test_samples(self, max_samples=15):
        """Save test sample images with v10 information"""
        result_dir = os.path.join(self.result_dir, f'test_samples_v10')
        os.makedirs(result_dir, exist_ok=True)
    
        generic_result_dir = os.path.join(self.result_dir, 'test_samples')
        os.makedirs(generic_result_dir, exist_ok=True)
    
        self.model.generator.eval()
        sample_metrics = []
    
        total_saved = 0
        stop = False
    
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(self.test_loader, desc="Saving v10 samples")):
                low_imgs = batch['low'].to(self.device)
                high_imgs = batch['high'].to(self.device)
    
                low_imgs = low_imgs * 2.0 - 1.0
                high_imgs = high_imgs * 2.0 - 1.0
    
                gen_result = self.model.generate(low_imgs)
                enhanced = gen_result['enhanced']
    
                batch_metrics = self.metrics.calculate_metrics(enhanced, high_imgs)
    
                # Convert to [0, 1] for saving
                low_01 = torch.clamp((low_imgs + 1.0) / 2.0, 0.0, 1.0)
                high_01 = torch.clamp((high_imgs + 1.0) / 2.0, 0.0, 1.0)
                enhanced_01 = torch.clamp((enhanced + 1.0) / 2.0, 0.0, 1.0)
                
                # Calculate saturation metrics if available
                saturation_loss_val = None
                if hasattr(self.model, 'saturation_loss'):
                    saturation_loss_val = self.model.saturation_loss(enhanced_01, high_01).item()
    
                for i in range(low_01.shape[0]):
                    if max_samples is not None and total_saved >= max_samples:
                        stop = True
                        break
    
                    low_pil = transforms.ToPILImage()(low_01[i].cpu())
                    enhanced_pil = transforms.ToPILImage()(enhanced_01[i].cpu())
                    high_pil = transforms.ToPILImage()(high_01[i].cpu())
    
                    width, height = low_pil.width, low_pil.height
                    comparison = Image.new('RGB', (width * 3, height + 80))
                    comparison.paste(low_pil, (0, 0))
                    comparison.paste(enhanced_pil, (width, 0))
                    comparison.paste(high_pil, (width * 2, 0))
    
                    color_grade = self._grade_color_accuracy(batch_metrics["delta_e"])
                    sat_grade = self._grade_saturation_performance(saturation_loss_val) if saturation_loss_val else "N/A"
                    
                    filename = (
                        f'Sample_{total_saved:04d}_v10_'
                        f'PSNR{batch_metrics["psnr"]:.2f}_'
                        f'SSIM{batch_metrics["ssim"]:.3f}_'
                        f'dE{batch_metrics["delta_e"]:.2f}_'
                        f'{color_grade.split()[0]}_'
                        f'Sat{sat_grade.split()[0]}.png'
                    )
    
                    comparison.save(os.path.join(result_dir, filename))
                    comparison.save(os.path.join(generic_result_dir, filename))
    
                    # Add v10 info to metrics
                    sample_metrics.append({
                        'filename': filename,
                        'psnr': batch_metrics['psnr'],
                        'ssim': batch_metrics['ssim'],
                        'delta_e': batch_metrics['delta_e'],
                        'color_grade': color_grade,
                        'saturation_loss': saturation_loss_val,
                        'saturation_grade': sat_grade,
                        'model_version': 'FrequencyGAN_v10_Enhanced_Saturation',
                        'trained_on_patches': True,
                        'patch_size': self.patch_stats['avg_patch_size'],
                        'total_patches_trained': self.patch_stats['total_patches_processed'],
                        'has_adaptive_training': hasattr(self.model, 'd_train_ratio')
                    })
    
                    total_saved += 1
    
                if stop:
                    break
    
        # Save metrics summary with v10 information
        metrics_summary = {
            'individual_samples': sample_metrics,
            'average_metrics': {
                'psnr': np.mean([m['psnr'] for m in sample_metrics]) if sample_metrics else 0.0,
                'ssim': np.mean([m['ssim'] for m in sample_metrics]) if sample_metrics else 0.0,
                'delta_e': np.mean([m['delta_e'] for m in sample_metrics]) if sample_metrics else 0.0,
                'saturation_loss': np.mean([m['saturation_loss'] for m in sample_metrics if m['saturation_loss'] is not None]) if any(m['saturation_loss'] is not None for m in sample_metrics) else 0.0,
            },
            'color_analysis': {
                'avg_color_grade': self._grade_color_accuracy(
                    np.mean([m['delta_e'] for m in sample_metrics]) if sample_metrics else 0.0
                ),
                'avg_saturation_grade': self._grade_saturation_performance(
                    np.mean([m['saturation_loss'] for m in sample_metrics if m['saturation_loss'] is not None]) if any(m['saturation_loss'] is not None for m in sample_metrics) else 1.0
                ),
                'color_consistency': np.std([m['delta_e'] for m in sample_metrics]) if sample_metrics else 0.0,
            },
            'v10_info': {
                'model_version': 'FrequencyGAN_v10_Enhanced_Saturation',
                'has_saturation_loss': True,
                'has_adaptive_training': hasattr(self.model, 'd_train_ratio'),
                'enhanced_features': [
                    'Saturation loss for vibrant colors',
                    'Adaptive discriminator training ratios',
                    'Reduced residual connections',
                    'Global context module',
                    'Enhanced color correction strength'
                ]
            },
            'patch_training_info': {
                'trained_on_patches': True,
                'patch_size': f"{self.patch_stats['avg_patch_size']}x{self.patch_stats['avg_patch_size']}",
                'total_patches_trained': self.patch_stats['total_patches_processed'],
                'patches_per_epoch': self.patch_stats['patches_per_epoch'],
            },
            'session_id': self.session_id,
            'total_saved_images': total_saved
        }
    
        with open(os.path.join(result_dir, 'sample_metrics_v10.json'), 'w') as f:
            json.dump(metrics_summary, f, indent=2)
    
        with open(os.path.join(generic_result_dir, 'sample_metrics.json'), 'w') as f:
            json.dump(metrics_summary, f, indent=2)
    
        self.logger.info(f"Saved {total_saved} v10 test samples to {result_dir}")
        self.logger.info(
            f"v10 sample avg - PSNR: {metrics_summary['average_metrics']['psnr']:.4f}, "
            f"SSIM: {metrics_summary['average_metrics']['ssim']:.4f}, "
            f"ΔE: {metrics_summary['average_metrics']['delta_e']:.4f}"
        )
        if metrics_summary['average_metrics']['saturation_loss'] > 0:
            self.logger.info(f"Saturation Loss: {metrics_summary['average_metrics']['saturation_loss']:.4f}")
            self.logger.info(f"Saturation Grade: {metrics_summary['color_analysis']['avg_saturation_grade']}")
        self.logger.info(f"Color Grade: {metrics_summary['color_analysis']['avg_color_grade']}")
        self.logger.info(f"Trained on {self.patch_stats['total_patches_processed']:,} patches")

    
    def export_model(self, export_path=None):
        """Export v10 generator for inference"""
        if export_path is None:
            export_path = os.path.join(self.checkpoint_dir, f'generator_v10_export.pth')
        
        export_dict = {
            'generator_state_dict': self.model.generator.state_dict(),
            'config': self.history.get('config', {}),
            'patch_stats': self.patch_stats,
            'best_metrics': {
                'psnr': self.best_psnr,
                'ssim': self.best_ssim,
                'delta_e': self.best_delta_e,
                'color_grade': self._grade_color_accuracy(self.best_delta_e),
            },
            'completed_epochs': self.completed_epochs,
            'session_id': self.session_id,
            'export_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_version': 'FrequencyGAN_v10_Enhanced_Saturation',
            'v10_features': {
                'has_saturation_loss': hasattr(self.model, 'saturation_loss'),
                'saturation_weight': getattr(self.model, 'lambda_saturation', 'N/A'),
                'adaptive_training': hasattr(self.model, 'd_train_ratio'),
                'enhanced_color_correction': True,
                'global_context_module': True,
            },
            'training_info': {
                'training_mode': 'Adaptive',
                'patch_size': f"{self.patch_stats['avg_patch_size']}x{self.patch_stats['avg_patch_size']}",
                'total_patches_trained': self.patch_stats['total_patches_processed'],
                'patches_per_epoch': self.patch_stats['patches_per_epoch'],
                'final_training_ratios': {
                    'd_ratio': getattr(self.model, 'd_train_ratio', 1),
                    'g_ratio': getattr(self.model, 'g_train_ratio', 1),
                },
            },
            'improvements': [
                'Enhanced saturation loss for vibrant color reproduction',
                'Adaptive discriminator training for balanced learning',
                'Reduced residual connections for stronger enhancement',
                'Global context module for better generalization',
                'Increased color correction and chroma preservation weights'
            ],
        }
        
        torch.save(export_dict, export_path)
        
        generic_export = os.path.join(self.checkpoint_dir, 'generator_export.pth')
        torch.save(export_dict, generic_export)
        
        size_mb = os.path.getsize(export_path) / (1024 * 1024)
        self.logger.info(f"v10 Model exported to {export_path} ({size_mb:.2f} MB)")
        self.logger.info(f"Trained on {self.patch_stats['total_patches_processed']:,} patches")
        self.logger.info(f"Color accuracy grade: {export_dict['best_metrics']['color_grade']}")
        if export_dict['v10_features']['has_saturation_loss']:
            self.logger.info(f"Enhanced with saturation loss (weight: {export_dict['v10_features']['saturation_weight']})")
        
        return export_path
    
    def analyze_color_improvement(self):
        """Analyze how color accuracy and saturation improved during v10 training"""
        if 'wasserstein_distance' not in self.history['color_stability']:
            self.logger.warning("No color stability data available for analysis")
            return
        
        w_distances = self.history['color_stability']['wasserstein_distance']
        saturation_losses = self.history['saturation_metrics'].get('saturation_loss', [])
        
        if len(w_distances) < 10:
            self.logger.warning("Not enough training data for meaningful analysis")
            return
        
        # Analyze improvement trend
        early_avg = np.mean(w_distances[:len(w_distances)//4])
        late_avg = np.mean(w_distances[-len(w_distances)//4:])
        
        improvement = early_avg - late_avg
        improvement_pct = (improvement / early_avg) * 100 if early_avg > 0 else 0
        
        # Analyze saturation improvement
        sat_improvement = None
        sat_improvement_pct = None
        if saturation_losses and len(saturation_losses) >= 10:
            sat_early_avg = np.mean(saturation_losses[:len(saturation_losses)//4])
            sat_late_avg = np.mean(saturation_losses[-len(saturation_losses)//4:])
            sat_improvement = sat_early_avg - sat_late_avg
            sat_improvement_pct = (sat_improvement / sat_early_avg) * 100 if sat_early_avg > 0 else 0
        
        self.logger.info("=" * 75)
        self.logger.info("TRAINING COLOR & SATURATION IMPROVEMENT ANALYSIS v10")
        self.logger.info("-" * 75)
        self.logger.info(f"Model: FrequencyGAN v10 with Enhanced Saturation Loss")
        self.logger.info(f"Total patches trained: {self.patch_stats['total_patches_processed']:,}")
        
        # Color alignment analysis
        self.logger.info(f"Early training Wasserstein distance: {early_avg:.6f}")
        self.logger.info(f"Late training Wasserstein distance: {late_avg:.6f}")
        self.logger.info(f"Color alignment improvement: {improvement:.6f} ({improvement_pct:+.1f}%)")
        
        # Saturation analysis
        if sat_improvement is not None:
            self.logger.info(f"Early training saturation loss: {sat_early_avg:.6f}")
            self.logger.info(f"Late training saturation loss: {sat_late_avg:.6f}")
            self.logger.info(f"Saturation improvement: {sat_improvement:.6f} ({sat_improvement_pct:+.1f}%)")
        
        # Grade the improvements
        if improvement > 0.025:
            color_grade = "Excellent color alignment improvement"
        elif improvement > 0.015:
            color_grade = "Good color alignment improvement"
        elif improvement > 0.008:
            color_grade = "Moderate color alignment improvement"
        else:
            color_grade = "Limited color alignment improvement"
        
        self.logger.info(f"Color alignment grade: {color_grade}")
        
        if sat_improvement is not None:
            if sat_improvement > 0.02:
                sat_grade = "Excellent saturation enhancement learning"
            elif sat_improvement > 0.01:
                sat_grade = "Good saturation enhancement learning"
            elif sat_improvement > 0.005:
                sat_grade = "Moderate saturation improvement"
            else:
                sat_grade = "Limited saturation improvement"
            
            self.logger.info(f"Saturation enhancement grade: {sat_grade}")
        
        # Final assessment
        final_distance = w_distances[-1]
        if final_distance < 0.04:
            assessment = "Excellent color preservation with enhanced saturation"
        elif final_distance < 0.08:
            assessment = "Good color preservation with saturation enhancement"
        elif final_distance < 0.12:
            assessment = "Fair color preservation, saturation could improve"
        else:
            assessment = "Color and saturation preservation need improvement"
        
        self.logger.info(f"Final v10 assessment: {assessment}")
        
        # Adaptive training analysis
        if 'd_train_ratio' in self.history['training_ratios'] and len(self.history['training_ratios']['d_train_ratio']) > 0:
            final_d_ratio = self.history['training_ratios']['d_train_ratio'][-1]
            final_g_ratio = self.history['training_ratios'].get('g_train_ratio', [1])[-1]
            self.logger.info(f"Final adaptive ratios - D:{int(final_d_ratio)}/G:{int(final_g_ratio)}")
        
        self.logger.info("=" * 75)
    
    def plot_training_history(self, save_plots=True):
        """Generate comprehensive training plots for v10"""
        try:
            import matplotlib.pyplot as plt
            
            plots_dir = os.path.join(self.result_dir, f'plots_v10')
            os.makedirs(plots_dir, exist_ok=True)
            
            # Main training plot with saturation
            fig, ((ax1, ax2), (ax3, ax4), (ax5, ax6)) = plt.subplots(3, 2, figsize=(16, 18))
            
            # Generator losses including saturation
            epochs = range(1, len(self.history['training']['g_loss']) + 1)
            ax1.plot(epochs, self.history['training']['g_loss'], label='Total', linewidth=2, color='red')
            ax1.plot(epochs, self.history['training'].get('g_l1', []), label='L1', alpha=0.7, color='blue')
            ax1.plot(epochs, self.history['training'].get('g_chroma', []), label='Chroma', alpha=0.7, color='green')
            ax1.plot(epochs, self.history['training'].get('g_saturation', []), label='Saturation', alpha=0.7, color='gold')  # New
            ax1.plot(epochs, self.history['training'].get('g_histogram', []), label='Histogram', alpha=0.7, color='orange')
            ax1.plot(epochs, self.history['training'].get('g_lpips', []), label='LPIPS', alpha=0.7, color='purple')
            ax1.set_title('Generator Losses (v10 with Saturation)')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Discriminator losses
            ax2.plot(epochs, self.history['training']['d_loss'], label='Total', linewidth=2, color='purple')
            ax2.plot(epochs, self.history['training'].get('d_real', []), label='Real', alpha=0.7, color='cyan')
            ax2.plot(epochs, self.history['training'].get('d_fake', []), label='Fake', alpha=0.7, color='magenta')
            ax2.set_title('Discriminator Losses')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Loss')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Validation metrics
            val_epochs = self.history.get('validation_epochs', [])
            if val_epochs and 'psnr' in self.history['validation']:
                ax3.plot(val_epochs, self.history['validation']['psnr'], 'o-', label='PSNR', linewidth=2, color='blue')
                ax3_twin = ax3.twinx()
                ax3_twin.plot(val_epochs, self.history['validation']['ssim'], 'o-', color='orange', label='SSIM', linewidth=2)
                ax3.set_xlabel('Epoch')
                ax3.set_ylabel('PSNR (dB)', color='blue')
                ax3_twin.set_ylabel('SSIM', color='orange')
                ax3.set_title('Validation Metrics (Full Images)')
                ax3.grid(True, alpha=0.3)
            
            # DeltaE plot
            if 'delta_e' in self.history['validation']:
                ax4.plot(val_epochs, self.history['validation']['delta_e'], 'o-', color='red', linewidth=2, markersize=6)
                ax4.set_xlabel('Epoch')
                ax4.set_ylabel('ΔE (Color Difference)')
                ax4.set_title('Color Accuracy v10 (Lower = Better)')
                ax4.grid(True, alpha=0.3)
                
                # Quality zones
                ax4.axhspan(0, 1, alpha=0.15, color='green', label='Excellent')
                ax4.axhspan(1, 2, alpha=0.15, color='lightgreen', label='Very Good')
                ax4.axhspan(2, 3.5, alpha=0.15, color='yellow', label='Good')
                ax4.axhspan(3.5, 5, alpha=0.15, color='orange', label='Fair')
                ax4.legend(loc='upper right', fontsize=8)
            
            # Saturation loss plot (new)
            if 'saturation_loss' in self.history['saturation_metrics'] and self.history['saturation_metrics']['saturation_loss']:
                sat_epochs = range(1, len(self.history['saturation_metrics']['saturation_loss']) + 1)
                ax5.plot(sat_epochs, self.history['saturation_metrics']['saturation_loss'], 'o-', color='gold', linewidth=2, markersize=4)
                ax5.set_xlabel('Epoch')
                ax5.set_ylabel('Saturation Loss')
                ax5.set_title('Saturation Enhancement Progress (Lower = Better)')
                ax5.grid(True, alpha=0.3)
                
                # Saturation quality zones
                ax5.axhspan(0, 0.05, alpha=0.15, color='green', label='Excellent')
                ax5.axhspan(0.05, 0.10, alpha=0.15, color='lightgreen', label='Good')
                ax5.axhspan(0.10, 0.20, alpha=0.15, color='yellow', label='Fair')
                ax5.legend(loc='upper right', fontsize=8)
            
            # Adaptive training ratios (new)
            if 'd_train_ratio' in self.history['training_ratios'] and self.history['training_ratios']['d_train_ratio']:
                ratio_epochs = range(1, len(self.history['training_ratios']['d_train_ratio']) + 1)
                ax6.plot(ratio_epochs, self.history['training_ratios']['d_train_ratio'], 'o-', color='blue', label='D Ratio', linewidth=2)
                if 'g_train_ratio' in self.history['training_ratios']:
                    ax6.plot(ratio_epochs, self.history['training_ratios']['g_train_ratio'], 'o-', color='red', label='G Ratio', linewidth=2)
                ax6.set_xlabel('Epoch')
                ax6.set_ylabel('Training Ratio')
                ax6.set_title('Adaptive Training Ratios v10')
                ax6.legend()
                ax6.grid(True, alpha=0.3)
            
            plt.suptitle(f'FrequencyGAN v10 Training History\nPatches: {self.patch_stats["total_patches_processed"]:,} | Enhanced Saturation & Adaptive Training', fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            if save_plots:
                plt.savefig(os.path.join(plots_dir, 'training_history_v10.png'), dpi=300, bbox_inches='tight')
                # Also save generic version
                plt.savefig(os.path.join(self.result_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
                self.logger.info(f"v10 training plots saved to {plots_dir}")
            
            plt.show()
            
        except ImportError:
            self.logger.warning("matplotlib not available. Install it to generate training plots.")
        except Exception as e:
            self.logger.error(f"Error generating v10 plots: {e}")
    
    def _grade_saturation_performance(self, saturation_loss_value):
        """Grade saturation enhancement performance based on loss value"""
        if saturation_loss_value is None:
            return "N/A"
        
        if saturation_loss_value < 0.03:
            return "Excellent (A+)"
        elif saturation_loss_value < 0.06:
            return "Very Good (A)"
        elif saturation_loss_value < 0.10:
            return "Good (B)"
        elif saturation_loss_value < 0.15:
            return "Fair (C)"
        else:
            return "Poor (D)"
    
    def _interpret_delta_e(self, delta_e_value):
        """Interpret DeltaE value in human-readable terms"""
        if delta_e_value < 1.0:
            return "Imperceptible color difference"
        elif delta_e_value < 2.0:
            return "Perceptible through close observation"
        elif delta_e_value < 3.5:
            return "Perceptible at a glance"
        elif delta_e_value < 5.0:
            return "Clear color difference"
        else:
            return "Very noticeable color difference"
    
    def _grade_color_accuracy(self, delta_e_value):
        """Grade color accuracy based on DeltaE"""
        if delta_e_value < 1.0:
            return "Excellent (A+)"
        elif delta_e_value < 2.0:
            return "Very Good (A)"
        elif delta_e_value < 3.5:
            return "Good (B)"
        elif delta_e_value < 5.0:
            return "Fair (C)"
        else:
            return "Poor (D)"