# LantBot

An experimental chatbot that replicates the speaking style and viewpoints of economist [Lant Pritchett](https://en.wikipedia.org/wiki/Lant_Pritchett). Built by fine-tuning Llama 3.1-8B-Instruct on transcripts from Lant's lectures, interviews, and podcast appearances.

## About Lant Pritchett

Lant Pritchett is a development economist at Oxford's Blavatnik School of Government, formerly at the World Bank and Harvard Kennedy School. He's known for:

- **"Schooling Ain't Learning"** - His critique that enrollment without learning is meaningless
- **PDIA** - Problem-Driven Iterative Adaptation over imported "best practices"
- **State Capability** - Arguing that state capability, not policy knowledge, is often the binding constraint
- **RCT Skepticism** - Questioning whether randomized controlled trials are the gold standard their advocates claim
- A distinctive, contrarian style with memorable analogies and thinking-out-loud explanations

## Project Overview

This project:
1. Extracts transcripts from 30+ YouTube videos featuring Lant Pritchett
2. Uses WhisperX for transcription and pyannote for speaker diarization
3. Prepares conversational training data capturing Lant's responses in context
4. Fine-tunes Llama 3.1-8B-Instruct using [Tinker](https://thinkingmachines.ai/tinker/)
5. Deploys a simple web chat interface

**Note:** This is a demo/evaluation project for exploring how well fine-tuning can capture someone's distinctive voice and ideas.

## Project Structure

```
lantbot/
├── src/
│   └── lantbot/                    # Installable Python package
│       ├── __init__.py             # Package version and exports
│       ├── config.py               # Central configuration (single source of truth)
│       ├── data/                   # Data collection and preparation
│       │   ├── download.py         # Download audio from YouTube
│       │   ├── transcribe.py       # Transcribe with WhisperX + diarization
│       │   ├── extract.py          # Extract transcripts via YouTube API
│       │   └── prepare.py          # Format data for fine-tuning
│       ├── training/               # Model training
│       │   ├── trainer.py          # Fine-tune with Tinker API
│       │   └── sampler.py          # Create inference sampler
│       ├── inference/              # Chat/inference
│       │   └── chat.py             # CLI chat interface
│       └── utils/                  # Shared utilities
│           └── youtube.py          # YouTube URL parsing, project paths
├── scripts/                        # Thin CLI entry points
│   ├── download.py                 # → lantbot.data.download
│   ├── transcribe.py               # → lantbot.data.transcribe
│   ├── extract.py                  # → lantbot.data.extract
│   ├── prepare.py                  # → lantbot.data.prepare
│   ├── train.py                    # → lantbot.training.trainer
│   ├── sampler.py                  # → lantbot.training.sampler
│   └── chat.py                     # → lantbot.inference.chat
├── web/
│   ├── app.py                      # Flask web application
│   ├── templates/                  # HTML templates
│   ├── static/                     # CSS and JavaScript
│   ├── Dockerfile                  # Container for deployment
│   └── fly.toml                    # Fly.io configuration
├── tests/                          # Unit tests
│   └── test_utils.py
├── data/
│   ├── audio/                      # Downloaded audio files
│   ├── raw/                        # Transcripts with speaker diarization
│   ├── processed/                  # Formatted training data (JSONL)
│   ├── sources.txt                 # List of YouTube URLs processed
│   └── speaker_mapping.json        # Maps speakers to "lant" in each video
├── docs/
│   ├── WEBAPP_DEPLOYMENT_PLAN.md
│   └── PUBLICATIONS_PIPELINE_PLAN.md
├── outputs/                        # Training logs and model outputs
├── pyproject.toml                  # Python package configuration
├── config.yaml                     # YouTube sources configuration
└── requirements.txt                # Development dependencies
```

## Setup

### Prerequisites

- Python 3.10+
- PyTorch (with CUDA for GPU acceleration)
- API keys/tokens for:
  - [Tinker](https://thinkingmachines.ai/tinker/) - for fine-tuning and inference
  - [Hugging Face](https://huggingface.co/settings/tokens) - for pyannote speaker diarization (accept terms at [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1))
  - [OpenAI](https://openai.com/) - for generating follow-up questions (optional)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/lantbot.git
cd lantbot

# Create virtual environment (Windows)
python -m venv venv
venv\Scripts\activate

# Or on Unix/Mac
python -m venv venv
source venv/bin/activate

# Install the package in editable mode
pip install -e .

# Or with all optional dependencies
pip install -e ".[all]"

# Set up environment variables
copy .env.example .env   # Windows
cp .env.example .env     # Unix/Mac
# Edit .env with your API keys
```

### Optional Dependencies

Install only what you need:

```bash
pip install -e ".[data]"      # Data collection tools (yt-dlp, whisperx, etc.)
pip install -e ".[training]"  # Training tools (tinker, openai)
pip install -e ".[web]"       # Web demo (flask, gunicorn)
pip install -e ".[dev]"       # Development (pytest)
pip install -e ".[all]"       # Everything
```

## Pipeline

### 1. Download Audio

```bash
python scripts/download.py
# Or after pip install: lantbot-download
```

Downloads audio from YouTube videos listed in `config.yaml`.

### 2. Transcribe with Speaker Diarization

```bash
python scripts/transcribe.py
# Or: lantbot-transcribe
```

Uses WhisperX for transcription with word-level alignment and pyannote for speaker diarization.

### 3. Identify Speakers

After transcription, manually update `data/speaker_mapping.json` to identify which speaker ID corresponds to Lant Pritchett in each video.

### 4. Prepare Training Data

```bash
python scripts/prepare.py
# Or: lantbot-prepare
```

Converts transcripts into multi-turn conversations:
- Splits long responses at natural discourse boundaries
- Generates follow-up questions using GPT-4o-mini
- Creates training examples with 2-3 turns each
- Outputs to `data/processed/training_data.jsonl`

### 5. Fine-tune with Tinker

```bash
python scripts/train.py
# Or: lantbot-train
```

Fine-tunes Llama 3.1-8B-Instruct with LoRA:
- Uses 80/20 train/validation split
- Trains for 3 epochs with cosine learning rate schedule
- Saves checkpoints and tracks metrics
- Uses the best validation loss checkpoint

### 6. Create Inference Sampler

```bash
python scripts/sampler.py
# Or: lantbot-sampler
```

Creates a named sampler from the best checkpoint for use in the web app.

### 7. Chat with LantBot

```bash
# Interactive mode
python scripts/chat.py
# Or: lantbot-chat

# Single question
python scripts/chat.py "What is PDIA?"
# Or: lantbot-chat "What is PDIA?"
```

### 8. Run Web App

```bash
cd web
python app.py
```

Starts the Flask web server at `http://localhost:5000`.

## Training Configuration

Key settings in `src/lantbot/config.py`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| Model | Llama-3.1-8B-Instruct | Base model for fine-tuning |
| LoRA Rank | 4 | Conservative rank to prevent overfitting |
| Learning Rate | 1e-6 | Very conservative for small dataset |
| Epochs | 3 | Train multiple epochs, use best validation |
| Batch Size | 4 | Smaller batches for better generalization |
| Validation Split | 20% | For model selection |

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
python -m pytest tests/test_utils.py -v
```

## Deployment

The web app can be deployed to Fly.io:

```bash
cd web
fly launch
fly deploy
```

See `docs/WEBAPP_DEPLOYMENT_PLAN.md` for detailed deployment instructions.

## Current Status

- 30+ YouTube videos processed, transcribed, and prepared as training data
- **style-v1**: LoRA fine-tuned on YouTube transcripts — captures Lant's tone and speaking style
- **knowledge-v1**: LoRA fine-tuned on publications Q&A — captures Lant's academic ideas
- Both LoRAs trained independently from base Llama 3.1-8B-Instruct
- Web interface operational

## Next Steps: LoRA Composition

The two adapters are trained separately and will be merged locally using linear interpolation with Frobenius norm scaling. The goal is to find the ratio that best balances speaking style and academic substance:

```
style:knowledge ratios to test: 100/0, 90/10, 80/20, 70/30, 60/40, 50/50, ...
```

See `research/README.md` for the full evaluation methodology.

## Disclaimer

This is an AI simulation for educational and research purposes. It does not represent the actual views of Lant Pritchett and should not be taken as such. The model may generate inaccurate, incomplete, or fabricated information.

## License

MIT License - see LICENSE file for details.
