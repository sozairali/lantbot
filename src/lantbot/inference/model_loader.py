"""
Model registry and loading utility.

Provides a unified interface for loading Tinker models by alias or raw path,
with support for both OpenAI-compatible and Tinker native backends.

Registry lives at outputs/models.json and tracks adapter composition metadata.
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from lantbot.config import MODEL_REGISTRY_FILENAME, TINKER_API_BASE
from lantbot.utils.youtube import get_project_root

logger = logging.getLogger(__name__)

# Registry file location
REGISTRY_PATH = get_project_root() / MODEL_REGISTRY_FILENAME


# =============================================================================
# Registry I/O
# =============================================================================


def _load_registry() -> Dict:
    """Load registry from disk. Returns empty registry if file is missing."""
    if not REGISTRY_PATH.exists():
        return {"models": {}, "default": None}
    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_registry(registry: Dict) -> None:
    """Save registry to disk. Creates parent directories if needed."""
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)


# =============================================================================
# Path resolution
# =============================================================================


def _resolve_path(name_or_path: Optional[str] = None) -> str:
    """
    Resolve a model alias or raw path to a tinker:// URI.

    Resolution order:
    1. If name_or_path is a known alias in the registry, return its path
    2. If name_or_path looks like a raw path (contains "tinker://"), use directly
    3. If name_or_path is None, try MODEL_PATH env var
    4. If still None, try the registry's "default" alias
    5. If all fail, raise ValueError

    Args:
        name_or_path: Registry alias or raw tinker:// URI. None to use fallbacks.

    Returns:
        A tinker:// URI string.

    Raises:
        ValueError: If no model can be resolved.
    """
    registry = _load_registry()

    # 1. Known alias?
    if name_or_path and name_or_path in registry["models"]:
        return registry["models"][name_or_path]["path"]

    # 2. Raw tinker:// URI?
    if name_or_path and "tinker://" in name_or_path:
        return name_or_path

    # If name_or_path was provided but didn't match, that's an error
    if name_or_path:
        available = list(registry["models"].keys())
        raise ValueError(
            f"Model '{name_or_path}' not found in registry and is not a tinker:// URI.\n"
            f"Available models: {available}"
        )

    # 3. MODEL_PATH env var?
    env_path = os.getenv("MODEL_PATH")
    if env_path:
        return env_path

    # 4. Registry default?
    default_alias = registry.get("default")
    if default_alias and default_alias in registry["models"]:
        return registry["models"][default_alias]["path"]

    # 5. Nothing resolved
    raise ValueError(
        "Could not resolve a model path. Options:\n"
        "  1. Pass a model alias or tinker:// URI to load_model()\n"
        "  2. Set MODEL_PATH environment variable\n"
        "  3. Register a model with register_model() and set it as default\n"
        "  4. Run lantbot-sampler to create and auto-register a model"
    )


# =============================================================================
# Backend loaders
# =============================================================================


def _load_openai(model_path: str) -> tuple:
    """Return (OpenAI client, model_path) for the Tinker OAI-compatible API."""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package required. Install with: pip install openai")

    api_key = os.getenv("TINKER_API_KEY")
    if not api_key:
        raise ValueError("TINKER_API_KEY environment variable must be set.")

    client = OpenAI(base_url=TINKER_API_BASE, api_key=api_key)
    return client, model_path


def _load_tinker(model_path: str) -> tuple:
    """Return (sampling_client, tokenizer) using Tinker native SDK."""
    try:
        import tinker
    except ImportError:
        raise ImportError(
            "tinker package required. Install with: pip install tinker"
        )

    api_key = os.getenv("TINKER_API_KEY")
    if not api_key:
        raise ValueError("TINKER_API_KEY environment variable must be set.")

    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(model_path=model_path)
    tokenizer = sampling_client.get_tokenizer()
    return sampling_client, tokenizer


# =============================================================================
# Public API
# =============================================================================


def load_model(
    name_or_path: Optional[str] = None,
    backend: str = "openai",
) -> Any:
    """
    Load a model by alias or raw path.

    Args:
        name_or_path: Registry alias (e.g., "style-v1") or raw tinker:// URI.
            If None, falls back to MODEL_PATH env var, then registry default.
        backend: "openai" returns (OpenAI client, model_path_str).
                 "tinker" returns (sampling_client, tokenizer) for
                 native SDK access (raw logits, activations).

    Returns:
        backend="openai": (client, model_path)
        backend="tinker": (sampling_client, tokenizer)

    Raises:
        ValueError: If model cannot be resolved or backend is invalid.
        ImportError: If required dependencies are not installed.
    """
    if backend not in ("openai", "tinker"):
        raise ValueError(
            f"Invalid backend '{backend}'. Must be 'openai' or 'tinker'."
        )

    model_path = _resolve_path(name_or_path)
    logger.info(f"Loading model: {model_path} (backend={backend})")

    if backend == "openai":
        return _load_openai(model_path)
    else:
        return _load_tinker(model_path)


def register_model(
    alias: str,
    path: str,
    base_model: Optional[str] = None,
    adapters: Optional[List[Dict]] = None,
    composition: Optional[str] = None,
    notes: Optional[str] = None,
    set_default: bool = False,
) -> Dict:
    """
    Register a model in the registry. Idempotent: overwrites if alias exists.

    Args:
        alias: Short name for the model (e.g., "style-v1").
        path: tinker:// URI for the sampler checkpoint.
        base_model: Base model name (e.g., "meta-llama/Llama-3.1-8B-Instruct").
        adapters: Ordered list of adapter dicts. Each may contain:
            name, rank, training_data, checkpoint, best_epoch, best_val_loss.
        composition: How adapters are combined: None (single), "sequential",
            "parallel", or "merged".
        notes: Human-readable notes about this model.
        set_default: If True, also set this as the default model.

    Returns:
        The registered model entry dict.
    """
    if composition is not None and composition not in (
        "sequential",
        "parallel",
        "merged",
    ):
        raise ValueError(
            f"Invalid composition '{composition}'. "
            "Must be None, 'sequential', 'parallel', or 'merged'."
        )

    registry = _load_registry()

    entry = {
        "path": path,
        "alias": alias,
        "base_model": base_model,
        "adapters": adapters or [],
        "composition": composition,
        "registered_at": datetime.now().isoformat(timespec="seconds"),
        "notes": notes,
    }

    registry["models"][alias] = entry

    if set_default or registry["default"] is None:
        registry["default"] = alias

    _save_registry(registry)
    logger.info(f"Registered model '{alias}' -> {path}")
    return entry


def list_models() -> List[Dict]:
    """
    List all registered models.

    Returns:
        List of model entry dicts, each with an added 'is_default' flag.
    """
    registry = _load_registry()
    default_alias = registry.get("default")
    models = []
    for alias, entry in registry["models"].items():
        models.append({**entry, "is_default": alias == default_alias})
    return models


def get_model_info(name: str) -> Optional[Dict]:
    """
    Get metadata for a registered model by alias.

    Returns:
        Model entry dict, or None if not found.
    """
    registry = _load_registry()
    return registry["models"].get(name)


def set_default_model(alias: str) -> None:
    """
    Set the default model alias.

    Raises:
        ValueError: If alias is not in the registry.
    """
    registry = _load_registry()
    if alias not in registry["models"]:
        available = list(registry["models"].keys())
        raise ValueError(
            f"Model '{alias}' not found in registry. Available: {available}"
        )
    registry["default"] = alias
    _save_registry(registry)
    logger.info(f"Default model set to '{alias}'")


# =============================================================================
# CLI
# =============================================================================


def cli_main():
    """CLI entry point for model management."""
    import argparse

    parser = argparse.ArgumentParser(description="Manage LantBot model registry")
    subparsers = parser.add_subparsers(dest="command")

    # list
    subparsers.add_parser("list", help="List all registered models")

    # info
    info_parser = subparsers.add_parser("info", help="Show model details")
    info_parser.add_argument("name", help="Model alias")

    # set-default
    default_parser = subparsers.add_parser(
        "set-default", help="Set default model"
    )
    default_parser.add_argument("name", help="Model alias")

    # register
    reg_parser = subparsers.add_parser("register", help="Register a model")
    reg_parser.add_argument("alias", help="Short name for the model")
    reg_parser.add_argument("path", help="Tinker sampler path (tinker://...)")
    reg_parser.add_argument("--base-model", help="Base model name")
    reg_parser.add_argument("--notes", help="Notes about this model")
    reg_parser.add_argument(
        "--set-default", action="store_true", help="Set as default"
    )

    args = parser.parse_args()

    if args.command == "list":
        models = list_models()
        if not models:
            print("No models registered. Use 'lantbot-models register' to add one.")
            return
        print(f"{'Alias':<20} {'Adapters':<12} {'Composition':<14} {'Default'}")
        print("-" * 55)
        for m in models:
            adapter_count = len(m.get("adapters", []))
            comp = m.get("composition") or "-"
            default_marker = "*" if m.get("is_default") else ""
            print(f"{m['alias']:<20} {adapter_count:<12} {comp:<14} {default_marker}")

    elif args.command == "info":
        info = get_model_info(args.name)
        if not info:
            print(f"Model '{args.name}' not found.")
            return
        print(json.dumps(info, indent=2))

    elif args.command == "set-default":
        set_default_model(args.name)
        print(f"Default model set to '{args.name}'")

    elif args.command == "register":
        entry = register_model(
            alias=args.alias,
            path=args.path,
            base_model=args.base_model,
            notes=args.notes,
            set_default=args.set_default,
        )
        print(f"Registered '{args.alias}' -> {args.path}")

    else:
        parser.print_help()
