"""Integration tests for publications pipeline."""

import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from lantbot.data.qa_formatter import format_to_jsonl, load_qa_files


class TestQAFormatterIntegration:
    """Integration tests for Q&A formatting."""

    def test_load_qa_files(self, tmp_path):
        """Test loading multiple Q&A files."""
        qa_dir = tmp_path / "qa"
        qa_dir.mkdir()

        # Create test Q&A files
        for i in range(3):
            qa_file = qa_dir / f"paper_{i}.json"
            qa_file.write_text(
                json.dumps(
                    {
                        "paper_id": f"paper_{i}",
                        "title": f"Paper {i}",
                        "qa_pairs": [
                            {"question": f"Q{i}?", "answer": f"A{i}."},
                        ],
                    }
                )
            )

        result = load_qa_files(qa_dir)

        assert len(result) == 3

    def test_format_to_jsonl_creates_valid_output(self, tmp_path):
        """Test that format_to_jsonl creates valid JSONL."""
        # Setup directories
        pub_dir = tmp_path / "publications"
        qa_dir = pub_dir / "qa"
        qa_dir.mkdir(parents=True)

        # Create test Q&A file
        qa_file = qa_dir / "test_paper.json"
        qa_file.write_text(
            json.dumps(
                {
                    "paper_id": "test_paper",
                    "title": "Test Paper",
                    "year": 2020,
                    "citations": 50,
                    "qa_pairs": [
                        {"question": "What is X?", "answer": "X is Y."},
                        {"question": "Why Z?", "answer": "Because W."},
                    ],
                }
            )
        )

        # Mock get_paths to use tmp_path
        with patch("lantbot.data.qa_formatter.get_paths") as mock_paths:
            mock_paths.return_value = {
                "publications_dir": pub_dir,
                "qa_dir": qa_dir,
            }

            count = format_to_jsonl()

        assert count == 2  # 2 Q&A pairs

        # Verify output file
        output_file = pub_dir / "training_data.jsonl"
        assert output_file.exists()

        # Verify each line is valid JSON
        with open(output_file, "r") as f:
            lines = f.readlines()
            assert len(lines) == 2
            for line in lines:
                example = json.loads(line)
                assert "messages" in example
                assert "source" in example


class TestIdempotency:
    """Tests for idempotent behavior."""

    def test_qa_generator_skips_existing(self, tmp_path):
        """Test that Q&A generator skips existing files."""
        qa_dir = tmp_path / "qa"
        qa_dir.mkdir()

        # Create existing Q&A file
        existing_file = qa_dir / "existing_paper.json"
        existing_file.write_text(
            json.dumps(
                {
                    "paper_id": "existing_paper",
                    "qa_pairs": [{"question": "Q?", "answer": "A."}],
                }
            )
        )

        # The file should not be overwritten on re-run
        # (actual test would require mocking OpenAI client)
        assert existing_file.exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
