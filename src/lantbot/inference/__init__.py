"""
Inference module for chat with fine-tuned models.

Provides functionality for:
- Interactive chat sessions
- Single query responses
- Model registry and loading
"""

from lantbot.inference.chat import chat, single_query, main as chat_main
from lantbot.inference.model_loader import (
    load_model,
    list_models,
    register_model,
    get_model_info,
    set_default_model,
)

__all__ = [
    "chat",
    "single_query",
    "chat_main",
    "load_model",
    "list_models",
    "register_model",
    "get_model_info",
    "set_default_model",
]
