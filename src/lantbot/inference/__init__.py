"""
Inference module for chat with fine-tuned models.

Provides functionality for:
- Interactive chat sessions
- Single query responses
"""

from lantbot.inference.chat import chat, single_query, main as chat_main

__all__ = [
    "chat",
    "single_query",
    "chat_main",
]
