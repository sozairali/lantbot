"""
Scrape Google Scholar for Lant Pritchett's publications.

This module fetches metadata and abstracts for the top N papers by citation count.
Uses the `scholarly` library for Google Scholar access.
"""

import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

from lantbot.utils.youtube import get_project_root

# Check if scholarly is available
SCHOLARLY_AVAILABLE = False
scholarly = None

try:
    from scholarly import scholarly as _scholarly

    scholarly = _scholarly
    SCHOLARLY_AVAILABLE = True
except ImportError:
    pass


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Lant Pritchett's Google Scholar ID
SCHOLAR_ID = "2nVAnkoxS0gC"

# Rate limiting - Scholar blocks aggressive scraping
REQUEST_DELAY_SECONDS = 30


def get_paths() -> Dict[str, Path]:
    """Get project paths for publications pipeline."""
    project_root = get_project_root()
    pub_dir = project_root / "data" / "publications"
    return {
        "publications_dir": pub_dir,
        "metadata_file": pub_dir / "metadata.json",
        "qa_dir": pub_dir / "qa",
    }


def generate_paper_id(title: str, year: Optional[int]) -> str:
    """Generate a unique paper ID from title and year."""
    slug = re.sub(r"[^\w\s-]", "", title.lower())
    slug = re.sub(r"[\s-]+", "_", slug)
    slug = slug[:50]
    if year:
        return f"{slug}_{year}"
    return slug


def load_existing_metadata(metadata_file: Path) -> Dict[str, Dict]:
    """Load existing metadata, keyed by paper_id for fast lookup."""
    if not metadata_file.exists():
        return {}
    with open(metadata_file, "r", encoding="utf-8") as f:
        papers = json.load(f)
    return {p["paper_id"]: p for p in papers}


def save_metadata(papers: List[Dict], metadata_file: Path) -> None:
    """Save metadata to JSON file."""
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(papers, f, indent=2, ensure_ascii=False)


def fetch_publications(limit: int = 200) -> List[Dict]:
    """
    Fetch top publications from Google Scholar by citation count.

    Args:
        limit: Maximum number of papers to fetch (default 200)

    Returns:
        List of paper metadata dictionaries
    """
    if not SCHOLARLY_AVAILABLE:
        raise ImportError(
            "scholarly not installed. Install with: pip install scholarly"
        )

    paths = get_paths()

    # Fail fast: ensure data directory exists
    if not paths["publications_dir"].parent.exists():
        raise FileNotFoundError(
            f"Data directory not found: {paths['publications_dir'].parent}"
        )

    # Load existing metadata for idempotency
    existing = load_existing_metadata(paths["metadata_file"])
    logger.info(f"Found {len(existing)} existing papers in metadata")

    # Fetch author profile
    logger.info(f"Fetching author profile for Scholar ID: {SCHOLAR_ID}")
    author = scholarly.search_author_id(SCHOLAR_ID)
    author = scholarly.fill(author, sections=["publications"])

    # Sort by citations, take top N
    publications = author.get("publications", [])
    publications = sorted(
        publications, key=lambda x: x.get("num_citations", 0), reverse=True
    )[:limit]

    logger.info(f"Found {len(publications)} publications, processing top {limit}")

    papers = []
    new_count = 0

    for i, pub in enumerate(publications):
        title = pub.get("bib", {}).get("title", "Unknown")
        year = pub.get("bib", {}).get("pub_year")
        paper_id = generate_paper_id(title, year)

        # Idempotency: skip if already fetched
        if paper_id in existing:
            papers.append(existing[paper_id])
            logger.info(f"[{i+1}/{limit}] Skipping (exists): {title[:50]}...")
            continue

        # Fetch full publication details (includes abstract)
        logger.info(f"[{i+1}/{limit}] Fetching: {title[:50]}...")

        try:
            pub_filled = scholarly.fill(pub)
            time.sleep(REQUEST_DELAY_SECONDS)
        except Exception as e:
            logger.warning(f"Failed to fetch details for {title}: {e}")
            continue

        bib = pub_filled.get("bib", {})
        paper = {
            "paper_id": paper_id,
            "title": bib.get("title", title),
            "authors": bib.get("author", "").split(" and "),
            "year": int(year) if year else None,
            "citations": pub_filled.get("num_citations", 0),
            "abstract": bib.get("abstract", ""),
            "pub_url": pub_filled.get("pub_url", ""),
            "source": "google_scholar",
        }

        papers.append(paper)
        new_count += 1

        # Save incrementally (in case of interruption)
        if new_count % 10 == 0:
            save_metadata(papers, paths["metadata_file"])
            logger.info(f"Saved checkpoint: {len(papers)} papers")

    # Final save
    save_metadata(papers, paths["metadata_file"])
    logger.info(f"Complete: {len(papers)} papers ({new_count} new)")

    return papers


def main():
    """CLI entry point for fetching publications."""
    import argparse

    parser = argparse.ArgumentParser(description="Fetch Lant Pritchett's publications")
    parser.add_argument(
        "--limit", type=int, default=200, help="Number of papers to fetch"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("LantBot Publications Fetcher")
    print("=" * 60)

    papers = fetch_publications(limit=args.limit)

    with_abstract = sum(1 for p in papers if p.get("abstract"))
    print(f"\nFetched {len(papers)} papers")
    print(f"  With abstracts: {with_abstract}")
    print(f"  Without abstracts: {len(papers) - with_abstract}")


if __name__ == "__main__":
    main()
