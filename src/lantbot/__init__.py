"""
LantBot - A chatbot replicating Lant Pritchett's speaking style and viewpoints.

This package provides tools for:
- Downloading and transcribing YouTube videos
- Preparing training data from transcripts
- Fine-tuning language models using Tinker
- Running inference/chat with the fine-tuned model
"""

__version__ = "0.1.0"

from lantbot.config import (
    SYSTEM_PROMPT,
    DATA_CONFIG,
    TRAINING_CONFIG,
    SAMPLING_CONFIG,
)

__all__ = [
    "__version__",
    "SYSTEM_PROMPT",
    "DATA_CONFIG",
    "TRAINING_CONFIG",
    "SAMPLING_CONFIG",
]
