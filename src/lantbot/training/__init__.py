"""
Training module for fine-tuning models with Tinker.

Provides functionality for:
- Training models on prepared data
- Creating samplers from checkpoints
"""

from lantbot.training.trainer import train, main as train_main
from lantbot.training.sampler import create_sampler, main as sampler_main

__all__ = [
    "train",
    "train_main",
    "create_sampler",
    "sampler_main",
]
