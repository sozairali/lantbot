"""
Shared YouTube utilities for LantBot.

Provides common functionality for working with YouTube URLs and video IDs.
"""

import re
from pathlib import Path
from typing import Optional


def extract_video_id(url: str) -> Optional[str]:
    """
    Extract video ID from YouTube URL.

    Supports various YouTube URL formats:
    - https://www.youtube.com/watch?v=VIDEO_ID
    - https://youtu.be/VIDEO_ID
    - https://www.youtube.com/embed/VIDEO_ID

    Args:
        url: YouTube URL string

    Returns:
        Video ID string or None if extraction fails
    """
    patterns = [
        r"(?:youtube\.com\/watch\?v=)([\w-]+)",
        r"(?:youtu\.be\/)([\w-]+)",
        r"(?:youtube\.com\/embed\/)([\w-]+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def get_project_root() -> Path:
    """
    Get the project root directory.

    This function returns the root directory of the lantbot project,
    which is useful for locating data files and configuration.

    Returns:
        Path to the project root directory
    """
    # When installed as a package, we need to find the project root
    # by looking for characteristic files/directories
    current = Path(__file__).resolve()

    # Walk up the directory tree looking for project root indicators
    for parent in [current] + list(current.parents):
        # Check for pyproject.toml or config.yaml as root indicators
        if (parent / "pyproject.toml").exists() or (parent / "config.yaml").exists():
            return parent

        # Check for src directory structure
        if (parent / "src" / "lantbot").exists():
            return parent

    # Fallback: assume we're in src/lantbot/utils/youtube.py
    # so root is 4 levels up
    return Path(__file__).resolve().parent.parent.parent.parent
