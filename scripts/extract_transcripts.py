"""
Extract transcripts from YouTube videos listed in config.yaml

This script:
1. Reads YouTube URLs from config.yaml
2. Extracts transcripts using youtube-transcript-api
3. Attempts to preserve speaker information if available
4. Saves transcripts to data/raw/ with video metadata
5. Logs processing results
"""

import os
import sys
import json
import re
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

import yaml
from youtube_transcript_api import YouTubeTranscriptApi
from pytube import YouTube

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Directories
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SOURCES_FILE = PROJECT_ROOT / "data" / "sources.txt"


def extract_video_id(url: str) -> Optional[str]:
    """Extract video ID from YouTube URL"""
    patterns = [
        r'(?:youtube\.com\/watch\?v=)([\w-]+)',
        r'(?:youtu\.be\/)([\w-]+)',
        r'(?:youtube\.com\/embed\/)([\w-]+)'
    ]

    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def get_video_metadata(url: str) -> Dict:
    """Get video metadata using pytube"""
    try:
        yt = YouTube(url)
        return {
            "title": yt.title,
            "author": yt.author,
            "length": yt.length,
            "publish_date": str(yt.publish_date) if yt.publish_date else None,
            "views": yt.views,
            "description": yt.description[:500] if yt.description else None  # First 500 chars
        }
    except Exception as e:
        print(f"  Warning: Could not fetch metadata: {e}")
        return {}


def detect_speaker_format(transcript_entries: List[Dict]) -> str:
    """
    Detect if transcript has speaker labels and what format they use
    Returns: 'none', 'prefix' (e.g., "John: text"), or 'brackets' (e.g., "[John] text")
    """
    sample_size = min(10, len(transcript_entries))
    prefix_count = 0
    bracket_count = 0

    for entry in transcript_entries[:sample_size]:
        text = entry['text'].strip()

        # Check for "Speaker: " prefix
        if re.match(r'^[A-Z][a-zA-Z\s]+:\s+', text):
            prefix_count += 1

        # Check for "[Speaker]" brackets
        if re.match(r'^\[[A-Z][a-zA-Z\s]+\]\s+', text):
            bracket_count += 1

    if prefix_count >= sample_size * 0.3:  # At least 30% have prefix format
        return 'prefix'
    elif bracket_count >= sample_size * 0.3:
        return 'brackets'
    else:
        return 'none'


def parse_speaker_text(text: str, speaker_format: str) -> tuple[Optional[str], str]:
    """
    Parse speaker name and text based on detected format
    Returns: (speaker_name, clean_text)
    """
    if speaker_format == 'prefix':
        match = re.match(r'^([A-Z][a-zA-Z\s]+):\s+(.+)', text, re.DOTALL)
        if match:
            return match.group(1).strip(), match.group(2).strip()

    elif speaker_format == 'brackets':
        match = re.match(r'^\[([A-Z][a-zA-Z\s]+)\]\s+(.+)', text, re.DOTALL)
        if match:
            return match.group(1).strip(), match.group(2).strip()

    return None, text


def extract_transcript(video_id: str, url: str) -> Optional[Dict]:
    """
    Extract transcript for a YouTube video
    Returns: dict with transcript data and metadata, or None if failed
    """
    print(f"\nProcessing video: {video_id}")

    try:
        # Get transcript using new API
        print(f"  Fetching transcript...")
        ytt_api = YouTubeTranscriptApi()
        fetched_transcript = ytt_api.fetch(video_id)

        # Convert to raw data (list of dicts)
        transcript_list = fetched_transcript.to_raw_data()

        if not transcript_list:
            print(f"  No transcript found")
            return None

        print(f"  Found transcript with {len(transcript_list)} segments")

        # Get video metadata
        print(f"  Fetching metadata...")
        metadata = get_video_metadata(url)

        # Detect speaker format
        speaker_format = detect_speaker_format(transcript_list)
        print(f"  Speaker format detected: {speaker_format}")

        # Process transcript entries
        processed_entries = []
        current_speaker = None

        for entry in transcript_list:
            speaker, text = parse_speaker_text(entry['text'], speaker_format)

            # Update current speaker if detected
            if speaker:
                current_speaker = speaker

            processed_entries.append({
                "start": entry['start'],
                "duration": entry.get('duration', 0),
                "text": text,
                "speaker": current_speaker if speaker_format != 'none' else None
            })

        print(f"  [OK] Extracted {len(processed_entries)} transcript segments")

        return {
            "video_id": video_id,
            "url": url,
            "metadata": metadata,
            "speaker_format": speaker_format,
            "has_speakers": speaker_format != 'none',
            "transcript": processed_entries,
            "extracted_at": datetime.now().isoformat()
        }

    except Exception as e:
        print(f"  [FAIL] Error: {e}")
        return None


def save_transcript(data: Dict, output_dir: Path):
    """Save transcript data to JSON file"""
    video_id = data['video_id']
    output_file = output_dir / f"{video_id}.json"

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"  Saved to: {output_file.name}")


def save_readable_transcript(data: Dict, output_dir: Path):
    """Save a human-readable version of the transcript"""
    video_id = data['video_id']
    output_file = output_dir / f"{video_id}.txt"

    with open(output_file, 'w', encoding='utf-8') as f:
        # Write header
        f.write("=" * 80 + "\n")
        f.write(f"VIDEO: {data['metadata'].get('title', 'Unknown')}\n")
        f.write(f"AUTHOR: {data['metadata'].get('author', 'Unknown')}\n")
        f.write(f"URL: {data['url']}\n")
        f.write(f"HAS SPEAKERS: {data['has_speakers']}\n")
        f.write("=" * 80 + "\n\n")

        # Write transcript
        current_speaker = None
        for entry in data['transcript']:
            speaker = entry.get('speaker')
            text = entry['text']

            # Add speaker label if it changes
            if speaker and speaker != current_speaker:
                f.write(f"\n{speaker}:\n")
                current_speaker = speaker

            # Add timestamp and text
            timestamp = f"[{entry['start']:.1f}s]"
            f.write(f"{timestamp} {text}\n")

    print(f"  Saved readable version to: {output_file.name}")


def update_sources_file(processed_urls: List[str]):
    """Update sources.txt with processed URLs"""
    with open(SOURCES_FILE, 'w', encoding='utf-8') as f:
        f.write("# YouTube sources processed\n")
        f.write(f"# Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        for url in processed_urls:
            f.write(f"{url}\n")


def main():
    """Main extraction pipeline"""
    print("=" * 80)
    print("LantBot Transcript Extractor")
    print("=" * 80)

    # Load config
    print("\nLoading configuration...")
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    youtube_urls = config.get('youtube_sources', [])
    # Filter out empty strings and comments
    youtube_urls = [url for url in youtube_urls if url and isinstance(url, str) and url.startswith('http')]

    print(f"Found {len(youtube_urls)} YouTube URLs in config")

    # Ensure output directory exists
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Process each video
    results = {
        'success': [],
        'failed': [],
        'skipped': []
    }

    for i, url in enumerate(youtube_urls, 1):
        print(f"\n[{i}/{len(youtube_urls)}] Processing: {url}")

        video_id = extract_video_id(url)
        if not video_id:
            print(f"  [FAIL] Could not extract video ID from URL")
            results['failed'].append(url)
            continue

        # Check if already processed
        output_file = RAW_DATA_DIR / f"{video_id}.json"
        if output_file.exists():
            print(f"  [SKIP] Already processed (found {output_file.name})")
            results['skipped'].append(url)
            continue

        # Extract transcript
        transcript_data = extract_transcript(video_id, url)

        if transcript_data:
            save_transcript(transcript_data, RAW_DATA_DIR)
            save_readable_transcript(transcript_data, RAW_DATA_DIR)
            results['success'].append(url)
        else:
            results['failed'].append(url)

    # Update sources file
    print("\nUpdating sources.txt...")
    all_processed = results['success'] + results['skipped']
    update_sources_file(all_processed)

    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Successfully extracted: {len(results['success'])}")
    print(f"Already processed: {len(results['skipped'])}")
    print(f"Failed: {len(results['failed'])}")

    if results['failed']:
        print("\nFailed URLs:")
        for url in results['failed']:
            print(f"  - {url}")

    print(f"\nTranscripts saved to: {RAW_DATA_DIR}")
    print("\nNext steps:")
    print("  1. Review extracted transcripts in data/raw/")
    print("  2. Run prepare_data.py to format for fine-tuning")


if __name__ == "__main__":
    main()
