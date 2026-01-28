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
2. Fine-tuning an open-source language model using Tinker (https://thinkingmachines.ai/tinker/)
3. Building a simple web demo to evaluate how well the model captures his unique voice and perspectives

This is a demo/evaluation project, not intended for production use.

## Project Structure

The project follows a multi-stage pipeline:

### 1. Audio Collection & Transcription
- Download audio from YouTube videos featuring Lant Pritchett (mostly conversations/interviews)
- Use speech-to-text with speaker diarization to identify different speakers
- Identify which speaker is Lant Pritchett in each video
- Keep full conversations with speaker labels (not just Lant's dialogue)

### 2. Data Preparation
- Clean and format full transcripts with speaker labels
- Create conversational training data capturing:
  - Questions/comments directed at Lant
  - Lant's responses
  - Full conversational context
- Format for Tinker fine-tuning (possibly as conversation pairs or full dialogue)
- Preserve the flow: what people ask → how Lant responds

### 3. Model Fine-tuning
- Use Tinker platform (https://thinkingmachines.ai/tinker/) for fine-tuning
- Fine-tune on Lant's dialogue from conversations
- Evaluate model outputs for style and viewpoint accuracy

### 4. Web Demo
- Simple web interface to interact with the fine-tuned model
- Allows testing different prompts and evaluating responses
- Compare fine-tuned model outputs against baseline

## Directory Structure

```
lantbot/
├── data/
│   ├── audio/            # Downloaded audio files from YouTube
│   ├── raw/              # Raw transcripts with speaker diarization (full conversations)
│   ├── processed/        # Formatted training data (conversation pairs/full dialogues)
│   └── sources.txt       # List of YouTube URLs and other sources used
├── scripts/
│   ├── download_audio.py         # Download audio from YouTube
│   ├── transcribe_diarize.py     # Transcribe with speaker diarization
│   ├── identify_speakers.py      # Identify which speaker is Lant
│   ├── prepare_data.py           # Format data for Tinker fine-tuning
│   └── evaluate.py               # Evaluate model outputs
├── web/
│   ├── app.py            # Web demo application
│   └── templates/        # HTML templates for web interface
├── experiments/
│   └── notes.md          # Track experiments, parameters, and results
├── outputs/              # Model responses and evaluation results
├── .env                  # Environment variables (not committed)
├── .env.example          # Template for environment variables
├── config.yaml           # Project configuration
├── requirements.txt      # Python dependencies
└── CLAUDE.md            # This file
```

## Coding Principles

**Simplicity & Iteration**
- Keep scripts simple and linear - don't over-architect for a demo
- It's fine to have separate scripts for each stage (extract → prepare → evaluate)
- Prioritize code that's easy to modify and experiment with

**Environment & Dependencies**
- Use a virtual environment and track dependencies in requirements.txt
- Keep API keys and credentials in environment variables or .env files (never commit them)

**Data Organization**
- Separate raw data (transcripts) from processed data (training format) from outputs (model responses)
- Keep a record of which YouTube videos/sources you used in data/sources.txt

**Experiment Tracking**
- Document what you tried in experiments/notes.md (which models, hyperparameters, prompt formats)
- Keep examples of good/bad outputs to evaluate progress

**Configuration Over Code**
- Store things like video URLs, model parameters, and prompts in config.yaml rather than hardcoding

## Setup Commands

**Initial setup (Windows):**
```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Then edit .env with your API keys
```

**Or with Git Bash:**
```bash
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env
```

**Running scripts:**
```cmd
python scripts\extract_transcripts.py
python scripts\prepare_data.py
python scripts\evaluate.py
```

**Running web demo:**
```cmd
python web\app.py
```

## Key Considerations

**Data Quality**: Since Lant Pritchett has a distinctive voice and perspective on development economics, the quality and quantity of transcripts directly impacts how well the model can replicate his style.

**Fine-tuning Approach**: The Tinker platform handles the technical aspects of fine-tuning. Focus on data preparation and prompt engineering to get the best results.

**Evaluation**: The goal is to assess whether fine-tuning can capture:
- His speaking style and tone
- His specific viewpoints on development, education, and economics
- His use of examples and argumentation patterns
