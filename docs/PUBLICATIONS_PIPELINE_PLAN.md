# LantBot Publications Pipeline Plan

## Overview

Extend LantBot's knowledge by generating podcast-style training data from Lant Pritchett's ~280 academic publications.

**Source:** https://scholar.google.com/citations?user=2nVAnkoxS0gC&hl=en

## Goals

1. **Capture substantive ideas** from Lant's academic work
2. **Generate conversational training data** that complements existing lecture transcripts
3. **Automate the pipeline** to process all 280+ publications

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Publications Pipeline                         │
└─────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────┐    ┌───────────────────┐    ┌──────────────┐
│  1. Scrape/Fetch  │ → │  2. Extract Text  │ → │  3. Generate │
│  Google Scholar   │    │  from PDFs        │    │  Dialogues   │
└───────────────────┘    └───────────────────┘    └──────────────┘
        │                        │                       │
        ▼                        ▼                       ▼
   Paper metadata          Clean text              Podcast-style
   + PDF links             from papers             conversations
                                                         │
                                                         ▼
                                               ┌──────────────────┐
                                               │ 4. Format as     │
                                               │ Training Data    │
                                               └──────────────────┘
                                                         │
                                                         ▼
                                               ┌──────────────────┐
                                               │ 5. Combine with  │
                                               │ Existing Data    │
                                               └──────────────────┘
```

## Pipeline Stages

### Stage 1: Fetch Publications from Google Scholar

**Approach:** Use `scholarly` Python library to scrape publication metadata.

**Data to collect per publication:**
- Title
- Authors
- Year
- Citation count
- Abstract (if available)
- PDF link (if available)

**Challenges:**
- Google Scholar rate limiting (need delays between requests)
- Not all papers have freely available PDFs
- Some papers may be behind paywalls

**Alternative sources for PDFs:**
- Author's personal website
- ResearchGate
- SSRN
- NBER working papers
- World Bank Open Knowledge Repository

**Output:** `data/publications/metadata.json`
```json
[
  {
    "title": "Schooling Ain't Learning...",
    "authors": ["Lant Pritchett", "..."],
    "year": 2013,
    "citations": 1500,
    "abstract": "...",
    "pdf_url": "https://...",
    "source": "google_scholar"
  }
]
```

### Stage 2: Download and Extract Text from PDFs

**Tools:**
- `requests` for downloading PDFs
- `PyMuPDF` (fitz) or `pdfplumber` for text extraction

**Processing steps:**
1. Download PDF to `data/publications/pdfs/`
2. Extract text, preserving structure where possible
3. Clean text (remove headers/footers, fix encoding)
4. Save to `data/publications/text/`

**Handling challenges:**
- Scanned PDFs: Skip or use OCR (pytesseract)
- Multi-column layouts: pdfplumber handles better
- Tables/figures: Extract captions, skip data tables
- Very long papers: Chunk into sections

**Output:** `data/publications/text/{paper_id}.txt`

### Stage 3: Generate Podcast-Style Dialogues

**Approach:** Use an LLM (GPT-4 or Claude) to generate two-person discussions.

**Prompt structure:**
```
You are creating a podcast episode where two hosts discuss an academic paper.

PAPER CONTENT:
{extracted_text}

Generate a natural, engaging conversation between two podcast hosts
discussing this paper. The conversation should:
1. Explain the main thesis in accessible language
2. Discuss key arguments and evidence
3. Explore implications and controversies
4. Be approximately 2000-3000 words
5. Feel like a real podcast discussion

Format as:
Host A: [dialogue]
Host B: [dialogue]
...
```

**Configuration options:**
- Dialogue length (words)
- Number of exchanges
- Tone (academic vs casual)
- Focus areas (methodology, implications, etc.)

**Output:** `data/publications/dialogues/{paper_id}_dialogue.json`
```json
{
  "paper_id": "pritchett_2013_schooling",
  "paper_title": "Schooling Ain't Learning",
  "dialogue": [
    {"speaker": "Host A", "text": "..."},
    {"speaker": "Host B", "text": "..."}
  ],
  "word_count": 2500,
  "generated_at": "2024-01-28T..."
}
```

### Stage 4: Convert to Training Data Format

**Transform dialogues to match existing training format:**
```json
{
  "messages": [
    {"role": "system", "content": "You are a podcast host discussing development economics..."},
    {"role": "user", "content": "[Host A's question/comment]"},
    {"role": "assistant", "content": "[Host B's response]"}
  ],
  "source": {"type": "publication_dialogue", "paper_id": "..."}
}
```

**Considerations:**
- Which speaker becomes "assistant"? (Alternate, or pick the one explaining more)
- How to handle multi-turn exchanges
- Whether to include paper metadata in system prompt

**Output:** `data/publications/training_data.jsonl`

### Stage 5: Combine with Existing Training Data

**Strategy:**
```
Final Training Data = Real Transcripts + Publication Dialogues
```

**Ratio considerations:**
| Ratio (Real:Synthetic) | Effect |
|------------------------|--------|
| 90:10 | Minimal substantive boost, preserves voice |
| 70:30 | Balanced - adds ideas while keeping style |
| 50:50 | Maximum substantive boost, may dilute voice |

**Recommendation:** Start with 80:20 (real:synthetic), evaluate, adjust.

**Output:** `data/processed/training_data_combined.jsonl`

## Project Structure

```
scripts/
├── fetch_publications.py      # Stage 1: Scrape Google Scholar
├── download_pdfs.py           # Stage 2a: Download PDFs
├── extract_text.py            # Stage 2b: Extract text from PDFs
├── generate_dialogues.py      # Stage 3: LLM dialogue generation
├── format_dialogues.py        # Stage 4: Convert to training format
└── combine_training_data.py   # Stage 5: Merge datasets

data/
└── publications/
    ├── metadata.json          # Publication list
    ├── pdfs/                  # Downloaded PDFs
    ├── text/                  # Extracted text
    ├── dialogues/             # Generated conversations
    └── training_data.jsonl    # Formatted for training
```

## Implementation Details

### fetch_publications.py

```python
# Key dependencies
from scholarly import scholarly
import json
import time

# Rate limiting: 10-15 second delays between requests
# Save progress incrementally (Scholar may block)
# Filter: prioritize high-citation papers first
```

### generate_dialogues.py

```python
# Key decisions:
# - Use GPT-4 for quality (or Claude)
# - Chunk long papers (>8000 tokens)
# - Generate multiple dialogues per paper for long ones
# - Include paper abstract in prompt for context
# - Cost estimate: ~$0.10-0.30 per paper with GPT-4
```

## Cost Estimates

| Stage | Cost |
|-------|------|
| Google Scholar scraping | Free (but rate limited) |
| PDF downloads | Free |
| Text extraction | Free |
| Dialogue generation (280 papers) | ~$30-80 with GPT-4 |
| **Total** | **~$30-80** |

## Timeline

| Stage | Duration | Notes |
|-------|----------|-------|
| Stage 1: Fetch metadata | 2-4 hours | Rate limiting delays |
| Stage 2: Download + Extract | 4-8 hours | Depends on PDF availability |
| Stage 3: Generate dialogues | 8-12 hours | API rate limits, can parallelize |
| Stage 4-5: Format + Combine | 1-2 hours | Mostly automated |
| **Total** | **2-3 days** | Can run unattended |

## Quality Control

### Filtering papers:
- Prioritize by citation count (focus on impactful work)
- Skip very short papers (<5 pages)
- Skip papers where Lant is not primary author (optional)
- Skip non-English papers

### Validating dialogues:
- Check minimum length
- Verify both speakers have substantial content
- Spot-check sample for quality
- Flag papers that need manual review

## Risks and Mitigations

| Risk | Mitigation |
|------|------------|
| Google Scholar blocks scraping | Use delays, proxy rotation, or manual export |
| PDFs behind paywalls | Use open access sources, skip unavailable |
| Poor quality text extraction | Manual cleanup for key papers |
| LLM generates inaccurate content | Include paper quotes in prompt, spot-check |
| Dialogue style doesn't match | Post-process or regenerate problem cases |

## Alternative Approaches

### If scraping fails:
1. **Manual export**: Download Google Scholar citations as BibTeX
2. **Author website**: Lant may have papers listed on his faculty page
3. **NBER/World Bank**: Search their repositories directly

### If PDF extraction is poor:
1. **Use abstracts only**: Generate dialogues from abstracts
2. **Focus on key papers**: Manually process top 50 papers
3. **Use existing summaries**: Find book reviews, policy briefs

## Success Metrics

1. **Coverage**: % of 280 papers successfully processed
2. **Quality**: Manual review of 10% sample dialogues
3. **Training impact**: Compare model outputs before/after adding data
4. **Idea coverage**: Does model now explain concepts from papers?

## Next Steps

1. [ ] Run `fetch_publications.py` to get paper list
2. [ ] Prioritize papers by citation count
3. [ ] Test PDF extraction on 5 sample papers
4. [ ] Test dialogue generation on 3 papers
5. [ ] Review quality, adjust prompts
6. [ ] Run full pipeline
7. [ ] Combine with existing data
8. [ ] Retrain model
9. [ ] Evaluate improvement

## Commands to Run Pipeline

```bash
# Stage 1: Fetch publications
python scripts/fetch_publications.py

# Stage 2: Download and extract
python scripts/download_pdfs.py
python scripts/extract_text.py

# Stage 3: Generate dialogues (will take hours)
python scripts/generate_dialogues.py --model gpt-4 --max-papers 280

# Stage 4-5: Format and combine
python scripts/format_dialogues.py
python scripts/combine_training_data.py --ratio 0.8

# Retrain
python scripts/train_tinker.py
```
