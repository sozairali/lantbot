"""
Generate Q&A pairs from paper abstracts using GPT-5 mini.

This module takes paper metadata with abstracts and generates
factual Q&A pairs for fine-tuning. Uses parallel processing
with rate limiting for efficient batch generation.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

from lantbot.config import QA_CONFIG, QA_PROMPT_TEMPLATE, QA_RATE_LIMITS
from lantbot.data.publications import get_paths
from lantbot.utils.parallel_llm import (
    BatchResult,
    LLMResult,
    RateLimitConfig,
    TokenUsage,
    run_parallel_sync,
)

# Check if openai is available
OPENAI_AVAILABLE = False
openai = None

try:
    import openai as _openai

    openai = _openai
    OPENAI_AVAILABLE = True
except ImportError:
    pass


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_qa_for_paper(paper: Dict, client) -> Optional[List[Dict]]:
    """
    Generate Q&A pairs for a single paper (synchronous, standalone use).

    Args:
        paper: Paper metadata dict with abstract
        client: OpenAI client instance

    Returns:
        List of Q&A pair dicts or None if generation fails
    """
    if not paper.get("abstract"):
        logger.warning(f"No abstract for {paper['paper_id']}, skipping")
        return None

    prompt = QA_PROMPT_TEMPLATE.format(
        title=paper["title"],
        year=paper.get("year", "Unknown"),
        authors=", ".join(paper.get("authors", [])),
        abstract=paper["abstract"],
    )

    try:
        response = client.chat.completions.create(
            model=QA_CONFIG["model"],
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=QA_CONFIG["max_tokens"],
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        if not content:
            logger.warning(f"Empty response for {paper['paper_id']}")
            return None
        result = json.loads(content)
        return result.get("qa_pairs", [])

    except Exception as e:
        logger.error(f"Failed to generate Q&A for {paper['paper_id']}: {e}")
        return None


def generate_all_qa(limit: Optional[int] = None) -> int:
    """
    Generate Q&A for all papers in metadata.json using parallel processing.

    Args:
        limit: Optional limit on number of papers to process

    Returns:
        Number of papers successfully processed
    """
    # Fail fast: validate API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable required")

    if not OPENAI_AVAILABLE:
        raise ImportError("openai not installed. Install with: pip install openai")

    paths = get_paths()

    # Fail fast: check metadata exists
    if not paths["metadata_file"].exists():
        raise FileNotFoundError(
            f"Metadata not found: {paths['metadata_file']}\n"
            "Run fetch_papers.py first."
        )

    paths["qa_dir"].mkdir(parents=True, exist_ok=True)

    with open(paths["metadata_file"], "r", encoding="utf-8") as f:
        papers = json.load(f)

    if limit:
        papers = papers[:limit]

    # Filter out already-processed papers (idempotency)
    to_process = []
    skipped = 0
    for paper in papers:
        qa_file = paths["qa_dir"] / f"{paper['paper_id']}.json"
        if qa_file.exists():
            skipped += 1
            continue
        if not paper.get("abstract"):
            logger.warning(f"No abstract for {paper['paper_id']}, skipping")
            continue
        to_process.append(paper)

    if skipped:
        logger.info(f"Skipped {skipped} already-processed papers")

    if not to_process:
        logger.info("No new papers to process")
        return skipped

    logger.info(f"Processing {len(to_process)} papers in parallel")

    # Create async OpenAI client
    async_client = openai.AsyncOpenAI(api_key=api_key)

    async def process_paper(paper: Dict) -> tuple:
        """Async wrapper for a single paper API call."""
        prompt = QA_PROMPT_TEMPLATE.format(
            title=paper["title"],
            year=paper.get("year", "Unknown"),
            authors=", ".join(paper.get("authors", [])),
            abstract=paper["abstract"],
        )

        response = await async_client.chat.completions.create(
            model=QA_CONFIG["model"],
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=QA_CONFIG["max_tokens"],
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        if not content:
            raise ValueError(f"Empty response for {paper['paper_id']}")

        qa_pairs = json.loads(content).get("qa_pairs", [])

        usage = TokenUsage(
            prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
            completion_tokens=response.usage.completion_tokens if response.usage else 0,
        )

        return qa_pairs, usage

    # Incremental save callback
    total = len(to_process)
    completed_count = [0]  # mutable counter for closure

    def on_result(result: LLMResult) -> None:
        paper = to_process[result.index]
        paper_id = paper["paper_id"]
        completed_count[0] += 1

        if result.succeeded and result.value:
            qa_file = paths["qa_dir"] / f"{paper_id}.json"
            output = {
                "paper_id": paper_id,
                "title": paper["title"],
                "year": paper.get("year"),
                "citations": paper.get("citations", 0),
                "qa_pairs": result.value,
            }
            with open(qa_file, "w", encoding="utf-8") as f:
                json.dump(output, f, indent=2, ensure_ascii=False)

            logger.info(
                f"[{completed_count[0]}/{total}] {paper['title'][:50]}... "
                f"({len(result.value)} pairs, {result.usage.total_tokens} tokens)"
            )
        else:
            logger.error(
                f"[{completed_count[0]}/{total}] Failed: {paper_id} - {result.error}"
            )

    # Run parallel batch
    config = RateLimitConfig(
        rpm=QA_RATE_LIMITS["rpm"],
        tpm=QA_RATE_LIMITS["tpm"],
        max_concurrency=QA_RATE_LIMITS["max_concurrency"],
    )

    batch: BatchResult = run_parallel_sync(
        items=to_process,
        async_fn=process_paper,
        config=config,
        on_result=on_result,
    )

    logger.info(
        f"Complete: {batch.succeeded} succeeded, {batch.failed} failed, "
        f"{batch.total_tokens} total tokens, {batch.elapsed_seconds}s"
    )

    return skipped + batch.succeeded


def main():
    """CLI entry point for Q&A generation."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate Q&A from paper abstracts")
    parser.add_argument("--limit", type=int, help="Limit number of papers")
    args = parser.parse_args()

    print("=" * 60)
    print("LantBot Q&A Generator (Parallel)")
    print("=" * 60)

    processed = generate_all_qa(limit=args.limit)
    print(f"\nProcessed {processed} papers")


if __name__ == "__main__":
    main()
