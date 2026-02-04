"""
Data collection and preparation module.

Provides functionality for:
- Downloading audio from YouTube
- Transcribing with WhisperX and speaker diarization
- Extracting transcripts via YouTube API
- Preparing training data
"""

from lantbot.data.download import download_audio, main as download_main
from lantbot.data.transcribe import transcribe_and_diarize, main as transcribe_main
from lantbot.data.extract import extract_transcript, main as extract_main
from lantbot.data.prepare import process_transcript, main as prepare_main

__all__ = [
    "download_audio",
    "download_main",
    "transcribe_and_diarize",
    "transcribe_main",
    "extract_transcript",
    "extract_main",
    "process_transcript",
    "prepare_main",
]
