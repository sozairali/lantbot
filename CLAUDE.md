# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Environment

**IMPORTANT: This is a Windows machine.** Use Windows-appropriate commands:
- Use backslashes `\` for paths (or forward slashes in Git Bash)
- Activate venv with: `venv\Scripts\activate` (Command Prompt) or `source venv/Scripts/activate` (Git Bash)
- Use Windows path format: `C:\Users\...`

## Project Overview

LantBot is an experimental chatbot designed to replicate the speaking style and viewpoints of economist Lant Pritchett (https://en.wikipedia.org/wiki/Lant_Pritchett). The project involves:

1. Extracting transcripts from Lant Pritchett's YouTube lectures and other sources
2. Fine-tuning Llama 3.1-8B-Instruct using Tinker (https://thinkingmachines.ai/tinker/)
3. Building a simple web demo to evaluate how well the model captures his unique voice and perspectives

This is a demo/evaluation project, not intended for production use.

## Package Structure

The project is organized as an installable Python package:

```
lantbot/
├── src/
│   └── lantbot/                    # Installable package
│       ├── __init__.py             # Package version, exports
│       ├── config.py               # SINGLE source of truth for all config
│       ├── data/
│       │   ├── __init__.py
│       │   ├── download.py         # YouTube audio download
│       │   ├── transcribe.py       # WhisperX/diarization
│       │   ├── extract.py          # YouTube transcript API
│       │   ├── prepare.py          # Training data preparation
│       │   ├── publications.py     # Google Scholar scraping
│       │   ├── qa_generator.py     # Generate Q&A from abstracts (parallel)
│       │   └── qa_formatter.py     # Format Q&A to JSONL
│       ├── training/
│       │   ├── __init__.py
│       │   ├── trainer.py          # Tinker fine-tuning
│       │   └── sampler.py          # Sampler creation + auto-registration
│       ├── inference/
│       │   ├── __init__.py
│       │   ├── chat.py             # Chat/inference logic
│       │   └── model_loader.py     # Model registry + load_model()
│       └── utils/
│           ├── __init__.py
│           ├── youtube.py          # Shared: extract_video_id(), get_project_root()
│           └── parallel_llm.py     # Parallel LLM calls with rate limiting
├── scripts/                        # Thin CLI entry points
│   ├── download.py                 # → lantbot.data.download
│   ├── transcribe.py               # → lantbot.data.transcribe
│   ├── extract.py                  # → lantbot.data.extract
│   ├── prepare.py                  # → lantbot.data.prepare
│   ├── train.py                    # → lantbot.training.trainer
│   ├── sampler.py                  # → lantbot.training.sampler
│   ├── chat.py                     # → lantbot.inference.chat
│   ├── fetch_papers.py             # → lantbot.data.publications
│   ├── generate_qa.py              # → lantbot.data.qa_generator
│   ├── format_qa.py                # → lantbot.data.qa_formatter
│   └── train_stage2.py             # → lantbot.training.trainer
├── research/                       # Multi-LoRA composition research (separate from web)
│   ├── README.md                   # Research plan: persona suppression analysis
│   ├── requirements.txt            # Research-only deps (peft, torch, etc.)
│   ├── notebooks/                  # Jupyter notebooks for exploration
│   ├── scripts/                    # Research scripts (use load_model())
│   ├── results/                    # Experiment outputs (gitignored)
│   └── configs/                    # Experiment YAML configs
├── web/                            # Flask web demo (standalone, no lantbot import)
│   ├── app.py                      # Flask app (reads MODEL_PATH from env)
│   ├── templates/index.html
│   ├── static/
│   ├── Dockerfile
│   ├── fly.toml
│   └── requirements.txt
├── tests/
│   ├── test_utils.py               # YouTube utilities, config
│   ├── test_publications.py        # Publications pipeline
│   ├── test_publications_integration.py
│   ├── test_parallel_llm.py        # Parallel LLM utility
│   └── test_model_loader.py        # Model registry and loader
├── data/
│   ├── audio/                      # Downloaded audio files
│   ├── raw/                        # Raw transcripts with speaker diarization
│   ├── processed/                  # Formatted training data
│   ├── publications/               # Paper metadata + generated Q&A
│   ├── sources.txt                 # List of YouTube URLs processed
│   └── speaker_mapping.json        # Maps speaker IDs to "lant" per video
├── docs/
├── outputs/
│   ├── models.json                 # Model registry (tracked in git)
│   └── tinker_training/            # Training logs and metrics
├── pyproject.toml                  # Modern Python packaging
├── requirements.txt                # Dev dependencies
└── CLAUDE.md                       # This file
```

## Setup

### Install as Editable Package

```bash
# Create and activate virtual environment
python -m venv venv
source venv/Scripts/activate  # Git Bash
# or: venv\Scripts\activate   # Command Prompt

# Install the package in editable mode
pip install -e .

# Install with optional dependencies
pip install -e ".[all]"       # Everything
pip install -e ".[data]"      # Just data collection tools
pip install -e ".[training]"  # Just training tools
pip install -e ".[web]"       # Just web demo dependencies
```

### Environment Variables

Create a `.env` file in the project root:

```
HF_TOKEN=your_huggingface_token           # For pyannote speaker diarization
TINKER_API_KEY=your_tinker_api_key        # For fine-tuning and inference
OPENAI_API_KEY=your_openai_key            # Optional, for question generation
FLASK_SECRET_KEY=random_secret_key        # For web app sessions
MODEL_PATH=tinker://path/to/your/sampler  # For inference (or use model registry)
```

**Note:** `MODEL_PATH` can be replaced by the model registry. After running
`lantbot-sampler`, models are auto-registered in `outputs/models.json` and
`load_model()` resolves them by alias.

## Running the Pipeline

After installing the package, you can run scripts directly:

```bash
# Using thin CLI wrappers
python scripts/download.py
python scripts/transcribe.py
python scripts/prepare.py
python scripts/train.py
python scripts/sampler.py         # Auto-registers model in outputs/models.json
python scripts/chat.py

# Or using entry points (after pip install)
lantbot-download
lantbot-transcribe
lantbot-prepare
lantbot-train
lantbot-sampler
lantbot-chat

# Model management
lantbot-models list               # List registered models
lantbot-models info <alias>       # Show model details
lantbot-models set-default <alias>  # Change default model
lantbot-models register <alias> <tinker://path>  # Manual registration
```

### Pipeline Steps

1. **Download audio** - Downloads YouTube audio to `data/audio/`
2. **Transcribe** - Transcribes with speaker diarization to `data/raw/`
3. **Prepare** - Creates training data in `data/processed/`
4. **Train** - Fine-tunes model using Tinker
5. **Create sampler** - Converts training checkpoint for inference
6. **Chat** - Interactive chat or single query

### Web Demo

```bash
cd web
python app.py
# Visit http://localhost:5000
```

## What Has Been Accomplished

### Phase 1: Data Collection (Complete)
- Downloaded audio from 30+ YouTube videos featuring Lant Pritchett
- Videos include interviews, podcast appearances, lectures, and panel discussions
- Sources tracked in `data/sources.txt` and `config.yaml`

### Phase 2: Transcription & Diarization (Complete)
- Used **WhisperX** for speech-to-text with word-level alignment
- Used **pyannote** (via Hugging Face) for speaker diarization
- Raw transcripts stored in `data/raw/` as JSON with speaker labels
- Created `data/speaker_mapping.json` to identify which speaker is Lant in each video

### Phase 3: Data Preparation (Complete)
- Implemented intelligent text chunking (150-250 words per response)
- Splits at natural discourse boundaries (topic shifts, completion markers)
- Generated follow-up questions using GPT-4o-mini for natural conversation flow
- Multi-turn conversations (2-3 turns per training example)
- Output: `data/processed/training_data.jsonl` (~2MB)

### Phase 4: Model Fine-tuning (Complete)
- Base model: `meta-llama/Llama-3.1-8B-Instruct`
- LoRA rank: 4 (conservative to prevent overfitting)
- Learning rate: 1e-6 (very conservative)
- Epochs: 3 with 80/20 train/val split
- Uses best validation loss checkpoint

### Phase 5: Inference Setup (Complete)
- Sampler creation from training checkpoint
- CLI chat interface for testing
- Tinker's OpenAI-compatible API for inference

### Phase 6: Web Application (Complete)
- Flask web app with clean chat interface
- Rate limiting (30 requests/minute)
- Deployment ready with Dockerfile and fly.toml

## Coding Principles

**MODULES SHOULD BE SHORT AND PRIORITIZE EXISTING UTILS. BEFORE WRITING NEW CODE, CHECK `src/lantbot/utils/` AND `src/lantbot/config.py` FOR EXISTING FUNCTIONALITY.**

**Package-Based Architecture**
- All logic lives in `src/lantbot/` as proper Python modules
- Scripts in `scripts/` are thin wrappers that import from the package
- Single source of truth: `src/lantbot/config.py` for all configuration
- Shared utilities: `src/lantbot/utils/` for common functions

**Idempotency**
- Scripts should be safe to run multiple times without side effects
- Check if output already exists before processing (skip already-processed files)
- Use atomic operations where possible (write to temp file, then rename)
- Delete/overwrite cleanly rather than appending or duplicating

**Separation of Concerns**
- Each module has ONE clear responsibility
- `data/` handles data collection and preparation
- `training/` handles model fine-tuning
- `inference/` handles chat and querying
- `utils/` contains shared helpers used across modules
- Don't mix concerns: a data module shouldn't contain inference logic

**Reproducibility**
- Use fixed random seeds (e.g., `RANDOM_SEED = 42` in trainer.py)
- Log all parameters and configuration used
- Save outputs with timestamps or version identifiers
- Track data sources in `data/sources.txt`

**Fail Fast and Explicitly**
- Validate inputs at the start of functions
- Raise clear exceptions with actionable error messages
- Check for required environment variables early (not when first used)
- Don't silently continue with missing or invalid data
- Example: `if not api_key: raise ValueError("TINKER_API_KEY not found in environment")`

**Import Pattern**
```python
# In src/lantbot/data/download.py
from lantbot.config import SYSTEM_PROMPT
from lantbot.utils.youtube import extract_video_id, get_project_root

# In scripts/download.py (thin wrapper)
from lantbot.data.download import main

if __name__ == "__main__":
    main()
```

**Simplicity & Iteration**
- Keep scripts simple and linear
- Separate scripts for each stage
- Prioritize code that's easy to modify and experiment with

## Configuration

All configuration lives in `src/lantbot/config.py`:

- `SYSTEM_PROMPT` - The persona prompt for Lant Pritchett
- `DATA_CONFIG` - Chunk sizes, turn limits, etc.
- `TRAINING_CONFIG` - Model, LoRA rank, learning rate, epochs
- `SAMPLING_CONFIG` - Temperature, top_p, max_tokens
- `TOPIC_SHIFT_MARKERS`, `COMPLETION_MARKERS`, `CONTINUATION_MARKERS` - Discourse markers
- `LLAMA3_TOKENS` - Special token IDs
- `EOT_WEIGHT` - Weight for end-of-turn token during training
- `TINKER_API_BASE` - Tinker OpenAI-compatible API URL
- `MODEL_REGISTRY_FILENAME` - Path to model registry JSON

## Model Registry

Models are tracked in `outputs/models.json`. Each entry stores:
- `path` - tinker:// sampler URI
- `adapters` - ordered list of LoRA adapters (name, rank, checkpoint, metrics)
- `composition` - how adapters are combined: `null`, `"sequential"`, `"parallel"`, `"merged"`

**Loading models:**
```python
from lantbot.inference.model_loader import load_model

# By alias (from registry)
client, path = load_model("style-v1", backend="openai")

# By raw path
client, path = load_model("tinker://...", backend="openai")

# For research (native SDK, raw logits)
sampling_client, tokenizer = load_model("style-v1", backend="tinker")

# Default model (MODEL_PATH env var → registry default)
client, path = load_model()
```

**Resolution order:** alias lookup → raw path passthrough → `MODEL_PATH` env var → registry default.

## Key Technical Decisions

1. **Llama 3.1-8B-Instruct** - Chosen for good instruction-following and reasonable size
2. **LoRA rank 4** - Very conservative to prevent overfitting on small dataset
3. **Multi-turn training** - Preserves conversational context and flow
4. **Discourse-aware splitting** - Uses linguistic markers to find natural break points
5. **Validation-based selection** - Uses best val loss checkpoint, not final epoch
6. **Tinker OpenAI-compatible API** - Simplifies inference integration
7. **Package structure** - Proper Python packaging with `pyproject.toml`

## Testing

```bash
# Run tests
pytest tests/ -v

# Or run specific test file
python -m pytest tests/test_utils.py -v
```

## Research

The `research/` folder contains multi-LoRA composition research (see `research/README.md`).
It is completely separate from the web app. Research scripts use `load_model(alias, backend="tinker")`
to access models by registry alias. Research dependencies are NOT part of the `lantbot` package —
install them separately with `pip install -r research/requirements.txt`.

## Next Steps: Publications Pipeline

The next phase will supplement the training data with content from Lant Pritchett's ~280 academic publications. See `docs/PUBLICATIONS_PIPELINE_PLAN.md` for the complete technical specification.
