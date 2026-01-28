"""
Transcribe audio files with speaker diarization using WhisperX

This script:
1. Loads audio files from data/audio/
2. Transcribes using WhisperX (Whisper + alignment)
3. Performs speaker diarization to identify different speakers
4. Saves transcripts with speaker labels to data/raw/

Prerequisites:
- PyTorch installed (see requirements.txt)
- whisperx installed: pip install whisperx
- Hugging Face token for pyannote models (for diarization)
  Get token at: https://huggingface.co/settings/tokens
  Accept terms at: https://huggingface.co/pyannote/speaker-diarization-3.1
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
import warnings

warnings.filterwarnings('ignore')

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load environment variables from .env file if it exists
try:
    from dotenv import load_dotenv
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file)
except ImportError:
    pass  # python-dotenv not installed, will use system env vars

# Directories
AUDIO_DIR = PROJECT_ROOT / "data" / "audio"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DOWNLOAD_LOG = AUDIO_DIR / "download_log.json"

# Check if whisperx is available
try:
    import torch

    # Fix for PyTorch 2.6+ weights_only security change
    # Monkey-patch lightning_fabric to use weights_only=False for trusted model files
    # This is necessary because pyannote models contain omegaconf objects
    try:
        import lightning_fabric.utilities.cloud_io as cloud_io
        _original_load = cloud_io._load

        def _patched_load(path_or_url, map_location=None, weights_only=None):
            """Patched version that uses weights_only=False for model loading"""
            # Always use weights_only=False for pyannote models (trusted source)
            return torch.load(path_or_url, map_location=map_location, weights_only=False)

        cloud_io._load = _patched_load
    except Exception as e:
        print(f"Warning: Could not patch lightning_fabric: {e}")

    import whisperx
    WHISPERX_AVAILABLE = True

except ImportError:
    WHISPERX_AVAILABLE = False
    print("WARNING: whisperx not installed. Please install PyTorch and whisperx first.")
    print("See requirements.txt for installation instructions.")


def load_download_log() -> List[Dict]:
    """Load the download log to get metadata about audio files"""
    if not DOWNLOAD_LOG.exists():
        return []

    with open(DOWNLOAD_LOG, 'r', encoding='utf-8') as f:
        return json.load(f)


def transcribe_and_diarize(
    audio_file: Path,
    model_name: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
    hf_token: Optional[str] = None
) -> Optional[Dict]:
    """
    Transcribe audio file with speaker diarization

    Args:
        audio_file: Path to audio file
        model_name: Whisper model size (tiny, base, small, medium, large-v2, large-v3)
        device: "cpu" or "cuda"
        compute_type: "int8" (cpu) or "float16" (cuda)
        hf_token: Hugging Face token for pyannote diarization

    Returns:
        Dict with transcription and diarization results
    """
    if not WHISPERX_AVAILABLE:
        print("  [FAIL] WhisperX not available")
        return None

    print(f"\nProcessing: {audio_file.name}")
    print(f"  Device: {device}")
    print(f"  Model: {model_name}")

    try:
        # Load audio
        print(f"  Loading audio...")
        audio = whisperx.load_audio(str(audio_file))

        # 1. Transcribe with Whisper
        print(f"  Transcribing with Whisper...")
        model = whisperx.load_model(
            model_name,
            device=device,
            compute_type=compute_type
        )

        result = model.transcribe(audio, batch_size=16)
        print(f"  Initial transcription complete: {len(result['segments'])} segments")

        # 2. Align whisper output
        print(f"  Aligning transcription...")
        model_a, metadata = whisperx.load_align_model(
            language_code=result["language"],
            device=device
        )
        result = whisperx.align(
            result["segments"],
            model_a,
            metadata,
            audio,
            device,
            return_char_alignments=False
        )
        print(f"  Alignment complete")

        # 3. Assign speaker labels (diarization)
        if hf_token:
            print(f"  Performing speaker diarization...")
            # Import DiarizationPipeline from whisperx.diarize module
            from whisperx.diarize import DiarizationPipeline

            diarize_model = DiarizationPipeline(
                use_auth_token=hf_token,
                device=device
            )

            diarize_segments = diarize_model(audio)
            result = whisperx.assign_word_speakers(diarize_segments, result)
            print(f"  Diarization complete")
        else:
            print(f"  [WARNING] No HF token provided - skipping speaker diarization")
            print(f"  Transcripts will not have speaker labels")

        # Count speakers
        speakers = set()
        for segment in result["segments"]:
            if "speaker" in segment:
                speakers.add(segment["speaker"])

        num_speakers = len(speakers)
        if num_speakers > 0:
            print(f"  Detected {num_speakers} speaker(s): {', '.join(sorted(speakers))}")

        # Clean up models to free memory
        del model
        if hf_token:
            del diarize_model
        if device == "cuda":
            torch.cuda.empty_cache()

        return result

    except Exception as e:
        print(f"  [FAIL] Error during transcription: {e}")
        import traceback
        traceback.print_exc()
        return None


def save_transcript(
    video_id: str,
    result: Dict,
    metadata: Dict,
    output_dir: Path
):
    """Save transcription results to JSON and readable text formats"""

    # Save JSON format
    json_file = output_dir / f"{video_id}_transcript.json"

    output_data = {
        "video_id": video_id,
        "metadata": metadata,
        "language": result.get("language", "unknown"),
        "segments": result["segments"],
        "transcribed_at": datetime.now().isoformat()
    }

    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"  Saved JSON: {json_file.name}")

    # Save readable text format
    txt_file = output_dir / f"{video_id}_transcript.txt"

    with open(txt_file, 'w', encoding='utf-8') as f:
        # Header
        f.write("=" * 80 + "\n")
        f.write(f"VIDEO: {metadata.get('title', 'Unknown')}\n")
        f.write(f"CHANNEL: {metadata.get('channel', 'Unknown')}\n")
        f.write(f"DURATION: {metadata.get('duration', 0)} seconds\n")
        f.write(f"LANGUAGE: {result.get('language', 'unknown')}\n")

        # Count speakers
        speakers = set()
        for segment in result["segments"]:
            if "speaker" in segment:
                speakers.add(segment["speaker"])

        if speakers:
            f.write(f"SPEAKERS: {', '.join(sorted(speakers))}\n")

        f.write("=" * 80 + "\n\n")

        # Transcript with speakers
        current_speaker = None

        for segment in result["segments"]:
            speaker = segment.get("speaker", None)
            text = segment["text"].strip()
            start = segment["start"]
            end = segment["end"]

            # Add speaker header if speaker changes
            if speaker and speaker != current_speaker:
                f.write(f"\n[{speaker}]\n")
                current_speaker = speaker

            # Write timestamped text
            f.write(f"[{start:.1f}s - {end:.1f}s] {text}\n")

    print(f"  Saved TXT: {txt_file.name}")


def main():
    """Main transcription pipeline"""
    print("=" * 80)
    print("LantBot Transcription & Diarization (WhisperX)")
    print("=" * 80)

    if not WHISPERX_AVAILABLE:
        print("\nERROR: WhisperX is not installed.")
        print("\nTo install:")
        print("  1. Install PyTorch (with CUDA for GPU): https://pytorch.org/get-started/locally/")
        print("  2. Install WhisperX: pip install whisperx")
        print("\nFor speaker diarization, you also need a Hugging Face token:")
        print("  1. Get token at: https://huggingface.co/settings/tokens")
        print("  2. Accept terms at: https://huggingface.co/pyannote/speaker-diarization-3.1")
        print("  3. Set HF_TOKEN environment variable or pass via --hf-token")
        return

    # Check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    print(f"\nDevice: {device}")
    if device == "cpu":
        print("  Note: Running on CPU. This will be slower. Consider using GPU for faster processing.")

    # Get HF token from environment
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        print("\n[WARNING] No HF_TOKEN found in environment variables")
        print("Speaker diarization will be skipped. Transcripts will not have speaker labels.")
        print("To enable diarization, set HF_TOKEN environment variable.")
        response = input("\nContinue without speaker diarization? (y/n): ")
        if response.lower() != 'y':
            print("Exiting. Set HF_TOKEN and try again.")
            return
    else:
        print("HF token found - speaker diarization enabled")

    # Load download log
    print("\nLoading download log...")
    download_log = load_download_log()

    if not download_log:
        print("No audio files found in download log")
        print(f"Expected log at: {DOWNLOAD_LOG}")
        return

    print(f"Found {len(download_log)} audio file(s)")

    # Ensure output directory exists
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Process each audio file
    results = {
        'success': [],
        'failed': [],
        'skipped': []
    }

    # Model configuration
    model_name = "base"  # Options: tiny, base, small, medium, large-v2, large-v3
    print(f"\nUsing Whisper model: {model_name}")
    print("(You can change this in the script if needed)\n")

    for i, entry in enumerate(download_log, 1):
        video_id = entry['video_id']
        audio_file = Path(entry['audio_file'])
        metadata = entry['metadata']

        print(f"\n[{i}/{len(download_log)}] {metadata.get('title', 'Unknown')}")

        if not audio_file.exists():
            print(f"  [FAIL] Audio file not found: {audio_file}")
            results['failed'].append(video_id)
            continue

        # Check if already processed
        json_output = RAW_DATA_DIR / f"{video_id}_transcript.json"
        if json_output.exists():
            print(f"  [SKIP] Already transcribed")
            results['skipped'].append(video_id)
            continue

        # Transcribe and diarize
        result = transcribe_and_diarize(
            audio_file,
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            hf_token=hf_token
        )

        if result:
            save_transcript(video_id, result, metadata, RAW_DATA_DIR)
            results['success'].append(video_id)
            print(f"  [OK] Transcription complete")
        else:
            results['failed'].append(video_id)

    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Successfully transcribed: {len(results['success'])}")
    print(f"Already processed: {len(results['skipped'])}")
    print(f"Failed: {len(results['failed'])}")

    if results['failed']:
        print("\nFailed videos:")
        for vid_id in results['failed']:
            print(f"  - {vid_id}")

    print(f"\nTranscripts saved to: {RAW_DATA_DIR}")
    print("\nNext steps:")
    print("  1. Review transcripts in data/raw/ (use .txt files to identify speakers)")
    print("  2. Update data/speaker_mapping.json with lant_speaker_id for each video")
    print("  3. Run prepare_data.py to format for fine-tuning")


if __name__ == "__main__":
    main()
