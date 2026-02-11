"""
Format Q&A pairs into JSONL training data for Tinker.

This module converts generated Q&A JSON files into the JSONL format
expected by the Tinker fine-tuning pipeline.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List

from lantbot.config import SYSTEM_PROMPT
from lantbot.data.publications import get_paths

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_qa_files(qa_dir: Path) -> List[Dict]:
    """Load all Q&A JSON files from directory."""
    qa_files = list(qa_dir.glob("*.json"))
    logger.info(f"Found {len(qa_files)} Q&A files")

    all_qa = []
    for qa_file in qa_files:
        with open(qa_file, "r", encoding="utf-8") as f:
            all_qa.append(json.load(f))

    return all_qa


def format_to_training_example(paper: Dict, qa_pair: Dict) -> Dict:
    """
    Convert a single Q&A pair to training format.

    Args:
        paper: Paper metadata dict
        qa_pair: Dict with 'question' and 'answer' keys

    Returns:
        Training example dict with messages array
    """
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": qa_pair["question"]},
            {"role": "assistant", "content": qa_pair["answer"]},
        ],
        "source": {
            "type": "publication_qa",
            "paper_id": paper["paper_id"],
            "paper_title": paper["title"],
            "year": paper.get("year"),
            "citations": paper.get("citations", 0),
        },
    }


def format_to_jsonl() -> int:
    """
    Convert all Q&A files to JSONL training data.

    Returns:
        Number of training examples created
    """
    paths = get_paths()

    # Fail fast: check Q&A directory exists
    if not paths["qa_dir"].exists():
        raise FileNotFoundError(
            f"Q&A directory not found: {paths['qa_dir']}\n" "Run generate_qa.py first."
        )

    output_file = paths["publications_dir"] / "training_data.jsonl"

    # Load all Q&A files
    all_qa = load_qa_files(paths["qa_dir"])

    if not all_qa:
        raise ValueError("No Q&A files found")

    # Convert to training examples
    examples = []
    for paper in all_qa:
        for qa_pair in paper.get("qa_pairs", []):
            example = format_to_training_example(paper, qa_pair)
            examples.append(example)

    # Write JSONL
    with open(output_file, "w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")

    logger.info(f"Created {len(examples)} training examples")
    logger.info(f"Output: {output_file}")

    return len(examples)


def main():
    """CLI entry point for formatting Q&A to JSONL."""
    print("=" * 60)
    print("LantBot Q&A Formatter")
    print("=" * 60)

    count = format_to_jsonl()
    print(f"\nCreated {count} training examples")


if __name__ == "__main__":
    main()
