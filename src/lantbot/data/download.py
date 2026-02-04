"""
Download audio from YouTube videos.

This module:
1. Reads YouTube URLs from config.yaml
2. Downloads audio-only files using yt-dlp
3. Saves them to data/audio/ directory
4. Logs which videos were processed
"""

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from lantbot.utils.youtube import extract_video_id, get_project_root


def get_paths():
    """Get project paths for data download."""
    project_root = get_project_root()
    return {
        "config": project_root / "config.yaml",
        "audio_dir": project_root / "data" / "audio",
        "sources_file": project_root / "data" / "sources.txt",
    }


def download_audio(video_id: str, url: str, audio_dir: Path) -> Optional[Dict]:
    """
    Download audio from YouTube video using yt-dlp.

    Args:
        video_id: YouTube video ID
        url: Full YouTube URL
        audio_dir: Directory to save audio files

    Returns:
        Dict with download info, or None if failed
    """
    print(f"\nProcessing video: {video_id}")

    try:
        output_path = audio_dir / f"{video_id}.%(ext)s"

        print(f"  Downloading audio...")

        # yt-dlp command to download best audio (m4a format, no conversion needed)
        cmd = [
            "yt-dlp",
            "-f",
            "bestaudio[ext=m4a]",
            "--output",
            str(output_path),
            "--no-playlist",
            "--quiet",
            "--no-warnings",
            url,
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")

        if result.returncode != 0:
            print(f"  [FAIL] Download failed: {result.stderr}")
            return None

        # Get video metadata
        print(f"  Fetching metadata...")
        metadata_cmd = [
            "yt-dlp",
            "--dump-json",
            "--no-download",
            "--skip-download",
            url,
        ]

        metadata_result = subprocess.run(
            metadata_cmd, capture_output=True, text=True, encoding="utf-8"
        )

        metadata = {}
        if metadata_result.returncode == 0:
            try:
                info = json.loads(metadata_result.stdout)
                metadata = {
                    "title": info.get("title", "Unknown"),
                    "channel": info.get("channel", "Unknown"),
                    "uploader": info.get("uploader", "Unknown"),
                    "duration": info.get("duration", 0),
                    "upload_date": info.get("upload_date", None),
                    "description": (
                        info.get("description", "")[:500]
                        if info.get("description")
                        else None
                    ),
                }
            except Exception:
                pass

        # Check if file exists
        audio_file = audio_dir / f"{video_id}.m4a"
        if audio_file.exists():
            file_size_mb = audio_file.stat().st_size / (1024 * 1024)
            print(f"  [OK] Downloaded: {audio_file.name} ({file_size_mb:.1f} MB)")

            return {
                "video_id": video_id,
                "url": url,
                "audio_file": str(audio_file),
                "file_size_mb": file_size_mb,
                "metadata": metadata,
                "downloaded_at": datetime.now().isoformat(),
            }
        else:
            print(f"  [FAIL] Audio file not found after download")
            return None

    except Exception as e:
        print(f"  [FAIL] Error: {e}")
        return None


def save_download_log(downloads: List[Dict], audio_dir: Path):
    """Save log of downloaded audio files."""
    log_file = audio_dir / "download_log.json"

    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(downloads, f, indent=2, ensure_ascii=False)

    print(f"\nDownload log saved to: {log_file.name}")


def update_sources_file(processed_urls: List[str], sources_file: Path):
    """Update sources.txt with processed URLs."""
    with open(sources_file, "w", encoding="utf-8") as f:
        f.write("# YouTube sources processed\n")
        f.write(f"# Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        for url in processed_urls:
            f.write(f"{url}\n")


def main():
    """Main download pipeline."""
    print("=" * 80)
    print("LantBot Audio Downloader")
    print("=" * 80)

    # Check if yt-dlp is installed
    try:
        subprocess.run(["yt-dlp", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("\nERROR: yt-dlp is not installed or not in PATH")
        print("Install with: pip install yt-dlp")
        return

    paths = get_paths()

    # Load config
    print("\nLoading configuration...")
    with open(paths["config"], "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    youtube_urls = config.get("youtube_sources", [])
    # Filter out empty strings and comments
    youtube_urls = [
        url
        for url in youtube_urls
        if url and isinstance(url, str) and url.startswith("http")
    ]

    print(f"Found {len(youtube_urls)} YouTube URLs in config")

    # Ensure output directory exists
    paths["audio_dir"].mkdir(parents=True, exist_ok=True)

    # Process each video
    results = {"success": [], "failed": [], "skipped": []}

    downloads = []

    for i, url in enumerate(youtube_urls, 1):
        print(f"\n[{i}/{len(youtube_urls)}] Processing: {url}")

        video_id = extract_video_id(url)
        if not video_id:
            print(f"  [FAIL] Could not extract video ID from URL")
            results["failed"].append(url)
            continue

        # Check if already downloaded
        audio_file = paths["audio_dir"] / f"{video_id}.m4a"
        if audio_file.exists():
            file_size_mb = audio_file.stat().st_size / (1024 * 1024)
            print(f"  [SKIP] Already downloaded ({file_size_mb:.1f} MB)")
            results["skipped"].append(url)
            continue

        # Download audio
        download_info = download_audio(video_id, url, paths["audio_dir"])

        if download_info:
            downloads.append(download_info)
            results["success"].append(url)
        else:
            results["failed"].append(url)

    # Save download log
    if downloads:
        save_download_log(downloads, paths["audio_dir"])

    # Update sources file
    print("\nUpdating sources.txt...")
    all_processed = results["success"] + results["skipped"]
    update_sources_file(all_processed, paths["sources_file"])

    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Successfully downloaded: {len(results['success'])}")
    print(f"Already downloaded: {len(results['skipped'])}")
    print(f"Failed: {len(results['failed'])}")

    if results["failed"]:
        print("\nFailed URLs:")
        for url in results["failed"]:
            print(f"  - {url}")

    print(f"\nAudio files saved to: {paths['audio_dir']}")
    print("\nNext steps:")
    print("  1. Review downloaded audio in data/audio/")
    print("  2. Run lantbot-transcribe to transcribe with speaker labels")


if __name__ == "__main__":
    main()
