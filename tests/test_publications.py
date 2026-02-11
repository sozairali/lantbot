"""Unit tests for publications pipeline."""

import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from lantbot.data.publications import generate_paper_id, load_existing_metadata
from lantbot.data.qa_formatter import format_to_training_example


class TestGeneratePaperId:
    """Tests for paper ID generation."""

    def test_basic_title(self):
        """Test basic title slug generation."""
        paper_id = generate_paper_id("Divergence, Big Time", 1997)
        assert paper_id == "divergence_big_time_1997"

    def test_title_without_year(self):
        """Test title slug without year."""
        paper_id = generate_paper_id("Some Paper Title", None)
        assert paper_id == "some_paper_title"

    def test_special_characters_removed(self):
        """Test that special characters are removed."""
        paper_id = generate_paper_id("What's the Problem?", 2020)
        assert "?" not in paper_id
        assert "'" not in paper_id

    def test_long_title_truncated(self):
        """Test that long titles are truncated."""
        long_title = "A" * 100
        paper_id = generate_paper_id(long_title, 2020)
        # Should be truncated to 50 chars + _2020
        assert len(paper_id) <= 55


class TestLoadExistingMetadata:
    """Tests for loading existing metadata."""

    def test_nonexistent_file_returns_empty(self, tmp_path):
        """Test that nonexistent file returns empty dict."""
        result = load_existing_metadata(tmp_path / "nonexistent.json")
        assert result == {}

    def test_loads_and_indexes_by_paper_id(self, tmp_path):
        """Test that metadata is indexed by paper_id."""
        metadata = [
            {"paper_id": "paper1", "title": "Paper 1"},
            {"paper_id": "paper2", "title": "Paper 2"},
        ]
        metadata_file = tmp_path / "metadata.json"
        metadata_file.write_text(json.dumps(metadata))

        result = load_existing_metadata(metadata_file)

        assert "paper1" in result
        assert "paper2" in result
        assert result["paper1"]["title"] == "Paper 1"


class TestFormatToTrainingExample:
    """Tests for formatting Q&A to training examples."""

    def test_creates_valid_structure(self):
        """Test that output has required structure."""
        paper = {
            "paper_id": "test_paper_2020",
            "title": "Test Paper",
            "year": 2020,
            "citations": 100,
        }
        qa_pair = {
            "question": "What is the main argument?",
            "answer": "The main argument is...",
        }

        result = format_to_training_example(paper, qa_pair)

        assert "messages" in result
        assert "source" in result
        assert len(result["messages"]) == 3
        assert result["messages"][0]["role"] == "system"
        assert result["messages"][1]["role"] == "user"
        assert result["messages"][2]["role"] == "assistant"

    def test_includes_paper_metadata_in_source(self):
        """Test that source includes paper metadata."""
        paper = {
            "paper_id": "test_paper_2020",
            "title": "Test Paper",
            "year": 2020,
            "citations": 100,
        }
        qa_pair = {"question": "Q?", "answer": "A."}

        result = format_to_training_example(paper, qa_pair)

        assert result["source"]["paper_id"] == "test_paper_2020"
        assert result["source"]["paper_title"] == "Test Paper"
        assert result["source"]["year"] == 2020
        assert result["source"]["citations"] == 100


class TestQAGeneratorConfig:
    """Tests for Q&A generator configuration."""

    def test_config_imported_from_config(self):
        """Test that QA config is properly imported."""
        from lantbot.config import QA_CONFIG, QA_PROMPT_TEMPLATE

        assert "model" in QA_CONFIG
        assert "temperature" in QA_CONFIG
        assert QA_CONFIG["model"] == "gpt-5-mini"
        assert "{title}" in QA_PROMPT_TEMPLATE
        assert "{abstract}" in QA_PROMPT_TEMPLATE


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
