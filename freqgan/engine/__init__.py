"""Training and evaluation engine."""

from .trainer import Trainer
from .validator import validate_model, setup_logging

__all__ = [
    "Trainer",
    "validate_model",
    "setup_logging",
]
