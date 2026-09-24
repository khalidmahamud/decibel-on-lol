"""Loss functions for FreqGAN training."""

from .saturation_loss import SaturationLoss
from .chroma_preservation_loss import ChromaPreservationLoss
from .histogram_loss import HistogramLoss
from .lpips_perceptual_loss import LPIPSPerceptualLoss

__all__ = [
    "SaturationLoss",
    "ChromaPreservationLoss",
    "HistogramLoss",
    "LPIPSPerceptualLoss",
]
