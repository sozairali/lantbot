"""Tests for the model registry and loader utility."""

import json
from unittest.mock import patch

import pytest

from lantbot.inference.model_loader import (
    _load_registry,
    _resolve_path,
    _save_registry,
    get_model_info,
    list_models,
    load_model,
    register_model,
    set_default_model,
)


# =============================================================================
# Registry I/O tests
# =============================================================================


class TestRegistryIO:
    def test_empty_registry_when_no_file(self, tmp_path):
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", tmp_path / "nope.json"
        ):
            reg = _load_registry()
            assert reg == {"models": {}, "default": None}

    def test_save_and_load_roundtrip(self, tmp_path):
        registry_path = tmp_path / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            data = {"models": {"a": {"path": "tinker://a"}}, "default": "a"}
            _save_registry(data)
            loaded = _load_registry()
            assert loaded == data

    def test_save_creates_parent_directories(self, tmp_path):
        registry_path = tmp_path / "nested" / "dir" / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            _save_registry({"models": {}, "default": None})
            assert registry_path.exists()


# =============================================================================
# register_model tests
# =============================================================================


class TestRegisterModel:
    def test_register_creates_file(self, tmp_path):
        registry_path = tmp_path / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            entry = register_model(
                alias="style-v1",
                path="tinker://test-path",
                base_model="meta-llama/Llama-3.1-8B-Instruct",
            )
            assert entry["alias"] == "style-v1"
            assert entry["path"] == "tinker://test-path"
            assert registry_path.exists()

    def test_first_model_becomes_default(self, tmp_path):
        registry_path = tmp_path / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            register_model(alias="first", path="tinker://first")
            data = json.loads(registry_path.read_text())
            assert data["default"] == "first"

    def test_set_default_flag(self, tmp_path):
        registry_path = tmp_path / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            register_model(alias="a", path="tinker://a")
            register_model(alias="b", path="tinker://b", set_default=True)
            data = json.loads(registry_path.read_text())
            assert data["default"] == "b"

    def test_register_with_adapters(self, tmp_path):
        registry_path = tmp_path / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            adapters = [
                {"name": "style", "rank": 4, "checkpoint": "tinker://ckpt1"},
            ]
            entry = register_model(
                alias="style-v1",
                path="tinker://sampler",
                adapters=adapters,
            )
            assert len(entry["adapters"]) == 1
            assert entry["adapters"][0]["rank"] == 4

    def test_register_composed_model(self, tmp_path):
        registry_path = tmp_path / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            adapters = [
                {"name": "style", "rank": 4},
                {"name": "substance", "rank": 32},
            ]
            entry = register_model(
                alias="composed-v1",
                path="tinker://composed",
                adapters=adapters,
                composition="sequential",
            )
            assert len(entry["adapters"]) == 2
            assert entry["composition"] == "sequential"

    def test_invalid_composition_raises(self, tmp_path):
        registry_path = tmp_path / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            with pytest.raises(ValueError, match="Invalid composition"):
                register_model(
                    alias="bad",
                    path="tinker://bad",
                    composition="stacked",
                )

    def test_overwrite_existing_alias(self, tmp_path):
        registry_path = tmp_path / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            register_model(alias="v1", path="tinker://old")
            register_model(alias="v1", path="tinker://new")
            data = json.loads(registry_path.read_text())
            assert data["models"]["v1"]["path"] == "tinker://new"

    def test_registered_at_populated(self, tmp_path):
        registry_path = tmp_path / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            entry = register_model(alias="v1", path="tinker://v1")
            assert "registered_at" in entry
            assert entry["registered_at"] is not None


# =============================================================================
# list_models tests
# =============================================================================


class TestListModels:
    def test_empty_registry(self, tmp_path):
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", tmp_path / "m.json"
        ):
            assert list_models() == []

    def test_marks_default(self, tmp_path):
        registry_path = tmp_path / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            register_model(alias="a", path="tinker://a")
            register_model(alias="b", path="tinker://b")
            models = list_models()
            defaults = [m for m in models if m["is_default"]]
            assert len(defaults) == 1
            assert defaults[0]["alias"] == "a"  # First registered becomes default


# =============================================================================
# get_model_info tests
# =============================================================================


class TestGetModelInfo:
    def test_returns_none_for_missing(self, tmp_path):
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", tmp_path / "m.json"
        ):
            assert get_model_info("nonexistent") is None

    def test_returns_entry(self, tmp_path):
        registry_path = tmp_path / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            register_model(alias="v1", path="tinker://v1", notes="test model")
            info = get_model_info("v1")
            assert info is not None
            assert info["notes"] == "test model"


# =============================================================================
# set_default_model tests
# =============================================================================


class TestSetDefaultModel:
    def test_set_default(self, tmp_path):
        registry_path = tmp_path / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            register_model(alias="a", path="tinker://a")
            register_model(alias="b", path="tinker://b")
            set_default_model("b")
            data = json.loads(registry_path.read_text())
            assert data["default"] == "b"

    def test_raises_for_unknown_alias(self, tmp_path):
        registry_path = tmp_path / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            register_model(alias="a", path="tinker://a")
            with pytest.raises(ValueError, match="not found in registry"):
                set_default_model("nonexistent")


# =============================================================================
# _resolve_path tests
# =============================================================================


class TestResolvePath:
    def test_resolves_registry_alias(self, tmp_path):
        registry_path = tmp_path / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            register_model(alias="style-v1", path="tinker://style-path")
            path = _resolve_path("style-v1")
            assert path == "tinker://style-path"

    def test_raw_tinker_path_passes_through(self, tmp_path):
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", tmp_path / "m.json"
        ):
            path = _resolve_path("tinker://direct-path")
            assert path == "tinker://direct-path"

    def test_unknown_alias_raises(self, tmp_path):
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", tmp_path / "m.json"
        ):
            with pytest.raises(ValueError, match="not found in registry"):
                _resolve_path("unknown-model")

    def test_falls_back_to_env_var(self, tmp_path):
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", tmp_path / "m.json"
        ):
            with patch.dict("os.environ", {"MODEL_PATH": "tinker://env-path"}):
                path = _resolve_path(None)
                assert path == "tinker://env-path"

    def test_falls_back_to_registry_default(self, tmp_path):
        registry_path = tmp_path / "models.json"
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", registry_path
        ):
            register_model(alias="default-model", path="tinker://default")
            with patch.dict("os.environ", {}, clear=True):
                # Remove MODEL_PATH if present
                import os

                os.environ.pop("MODEL_PATH", None)
                path = _resolve_path(None)
                assert path == "tinker://default"

    def test_raises_when_nothing_resolves(self, tmp_path):
        with patch(
            "lantbot.inference.model_loader.REGISTRY_PATH", tmp_path / "m.json"
        ):
            with patch.dict("os.environ", {}, clear=True):
                import os

                os.environ.pop("MODEL_PATH", None)
                with pytest.raises(ValueError, match="Could not resolve"):
                    _resolve_path(None)


# =============================================================================
# load_model tests
# =============================================================================


class TestLoadModel:
    def test_invalid_backend_raises(self):
        with pytest.raises(ValueError, match="Invalid backend"):
            load_model("anything", backend="invalid")
