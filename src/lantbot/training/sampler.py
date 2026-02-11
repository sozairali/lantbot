"""
Create a sampler checkpoint from a training checkpoint.

Training checkpoints (save_state) can't be used directly for sampling.
We need to load the training state and save it for sampling.
"""

import os
from typing import Optional, Tuple

from dotenv import load_dotenv

from lantbot.config import TRAINING_CONFIG
from lantbot.utils.youtube import get_project_root

# Check if tinker is available
TINKER_AVAILABLE = False
tinker = None

try:
    import tinker as _tinker

    tinker = _tinker
    TINKER_AVAILABLE = True
except ImportError:
    pass


# The best training checkpoint - set via TRAINING_CHECKPOINT env var or pass to create_sampler()
# After training, check the logs for the best epoch checkpoint path
DEFAULT_TRAINING_CHECKPOINT = (
    None  # e.g., "tinker://your-training-id:train:0/weights/epoch_03"
)

# Pull from training config to stay in sync
BASE_MODEL = TRAINING_CONFIG["model_name"]
LORA_RANK = TRAINING_CONFIG["lora_rank"]


def create_sampler(
    training_checkpoint: Optional[str] = None,
    sampler_name: str = "lantbot_sampler",
    alias: Optional[str] = None,
) -> Tuple[Optional[object], Optional[str]]:
    """
    Convert a training checkpoint to a sampler checkpoint.

    Args:
        training_checkpoint: Path to the Tinker training checkpoint.
            If not provided, uses TRAINING_CHECKPOINT environment variable.
        sampler_name: Name for the sampler checkpoint
        alias: Registry alias for the model. Defaults to sampler_name.

    Returns:
        Tuple of (sampling_client, sampler_path) or (None, None) if failed
    """
    if not TINKER_AVAILABLE:
        print("Error: Tinker not available. Install with: pip install tinker")
        return None, None

    api_key = os.getenv("TINKER_API_KEY")
    if not api_key:
        print("Error: TINKER_API_KEY not found in environment")
        return None, None

    # Get checkpoint from argument or environment variable
    if training_checkpoint is None:
        training_checkpoint = os.getenv(
            "TRAINING_CHECKPOINT", DEFAULT_TRAINING_CHECKPOINT
        )

    if not training_checkpoint:
        print("Error: No training checkpoint provided.")
        print(
            "Either pass training_checkpoint argument or set TRAINING_CHECKPOINT environment variable."
        )
        print("After training, check the logs for the best epoch checkpoint path.")
        print("Example: tinker://your-training-id:train:0/weights/epoch_03")
        return None, None

    print("Converting training checkpoint to sampler checkpoint...")
    print(f"Source: {training_checkpoint}")

    service_client = tinker.ServiceClient()

    # Step 1: Create a training client and load the saved state
    print("\n1. Creating training client...")
    training_client = service_client.create_lora_training_client(
        base_model=BASE_MODEL, rank=LORA_RANK
    )

    print("2. Loading training checkpoint...")
    training_client.load_state(training_checkpoint).result()

    # Step 2: Save weights for sampling
    print("3. Saving weights for sampler...")
    sampler_result = training_client.save_weights_for_sampler(
        name=sampler_name
    ).result()
    sampler_path = sampler_result.path

    print(f"\nSampler checkpoint created at: {sampler_path}")

    # Step 3: Create sampling client from the new checkpoint
    print("4. Creating sampling client...")
    sampling_client = service_client.create_sampling_client(model_path=sampler_path)

    # Step 4: Auto-register in model registry
    from lantbot.inference.model_loader import register_model

    model_alias = alias or sampler_name
    register_model(
        alias=model_alias,
        path=sampler_path,
        base_model=BASE_MODEL,
        adapters=[
            {
                "name": model_alias,
                "rank": LORA_RANK,
                "checkpoint": training_checkpoint,
            }
        ],
        set_default=True,
    )
    print(f"\nRegistered as '{model_alias}' in outputs/models.json (set as default)")
    print(f'You can also set MODEL_PATH="{sampler_path}" in your .env file')

    return sampling_client, sampler_path


def main():
    """Main entry point for sampler creation."""
    paths_root = get_project_root()
    env_file = paths_root / ".env"

    # Load environment variables
    if env_file.exists():
        load_dotenv(env_file)

    create_sampler()


if __name__ == "__main__":
    main()
