"""Tests for shared utilities."""

import pytest
from pathlib import Path

from lantbot.utils.youtube import extract_video_id, get_project_root


class TestExtractVideoId:
    """Tests for extract_video_id function."""

    def test_standard_url(self):
        """Test standard youtube.com/watch URL."""
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_short_url(self):
        """Test youtu.be short URL."""
        url = "https://youtu.be/dQw4w9WgXcQ"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_embed_url(self):
        """Test youtube.com/embed URL."""
        url = "https://www.youtube.com/embed/dQw4w9WgXcQ"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_url_with_params(self):
        """Test URL with additional parameters."""
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=120"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_invalid_url(self):
        """Test invalid URL returns None."""
        url = "https://example.com/not-youtube"
        assert extract_video_id(url) is None

    def test_empty_string(self):
        """Test empty string returns None."""
        assert extract_video_id("") is None

    def test_video_id_with_dash(self):
        """Test video ID containing dashes."""
        url = "https://www.youtube.com/watch?v=abc-123_XYZ"
        assert extract_video_id(url) == "abc-123_XYZ"


class TestGetProjectRoot:
    """Tests for get_project_root function."""

    def test_returns_path(self):
        """Test that function returns a Path object."""
        root = get_project_root()
        assert isinstance(root, Path)

    def test_root_contains_expected_files(self):
        """Test that project root contains expected files/directories."""
        root = get_project_root()
        # Should contain either pyproject.toml or config.yaml
        has_pyproject = (root / "pyproject.toml").exists()
        has_config = (root / "config.yaml").exists()
        has_src = (root / "src" / "lantbot").exists()
        assert has_pyproject or has_config or has_src


class TestConfig:
    """Tests for config module."""

    def test_system_prompt_exists(self):
        """Test that SYSTEM_PROMPT is defined."""
        from lantbot.config import SYSTEM_PROMPT

        assert SYSTEM_PROMPT is not None
        assert len(SYSTEM_PROMPT) > 0

    def test_data_config_has_expected_keys(self):
        """Test that DATA_CONFIG has expected keys."""
        from lantbot.config import DATA_CONFIG

        expected_keys = ["target_words", "min_words", "max_words", "turns_per_example"]
        for key in expected_keys:
            assert key in DATA_CONFIG

    def test_training_config_has_expected_keys(self):
        """Test that TRAINING_CONFIG has expected keys."""
        from lantbot.config import TRAINING_CONFIG

        expected_keys = ["model_name", "lora_rank", "batch_size", "learning_rate"]
        for key in expected_keys:
            assert key in TRAINING_CONFIG

    def test_sampling_config_has_expected_keys(self):
        """Test that SAMPLING_CONFIG has expected keys."""
        from lantbot.config import SAMPLING_CONFIG

        expected_keys = ["max_tokens", "temperature", "top_p"]
        for key in expected_keys:
            assert key in SAMPLING_CONFIG


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
