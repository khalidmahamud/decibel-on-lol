"""
FreqGAN: Frequency-Aware Generative Adversarial Network for Low-Light Image Enhancement

A PyTorch implementation of frequency-domain GAN for enhancing low-light images.
"""

from .models import FrequencyGAN, Generator, Discriminator
from .engine import Trainer

__version__ = "1.0.0"
__author__ = "FreqGAN Authors"

__all__ = [
    "FrequencyGAN",
    "Generator",
    "Discriminator",
    "Trainer",
]
