"""
Create a sampler checkpoint from a training checkpoint.

Training checkpoints (save_state) can't be used directly for sampling.
We need to load the training state and save it for sampling.
"""

import tinker
from dotenv import load_dotenv

from config import TRAINING_CONFIG

load_dotenv()

# The best training checkpoint - update this after each training run
TRAINING_CHECKPOINT = "tinker://52163ac0-d777-539a-a507-4a2caf537672:train:0/weights/epoch_03"

# Pull from training config to stay in sync
BASE_MODEL = TRAINING_CONFIG["model_name"]
LORA_RANK = TRAINING_CONFIG["lora_rank"]

def main():
    print("Converting training checkpoint to sampler checkpoint...")
    print(f"Source: {TRAINING_CHECKPOINT}")

    service_client = tinker.ServiceClient()

    # Step 1: Create a training client and load the saved state
    print("\n1. Creating training client...")
    training_client = service_client.create_lora_training_client(
        base_model=BASE_MODEL,
        rank=LORA_RANK
    )

    print("2. Loading training checkpoint...")
    training_client.load_state(TRAINING_CHECKPOINT).result()

    # Step 2: Save weights for sampling
    print("3. Saving weights for sampler...")
    sampler_result = training_client.save_weights_for_sampler(name="lantbot_sampler").result()
    sampler_path = sampler_result.path

    print(f"\nSampler checkpoint created at: {sampler_path}")

    # Step 3: Create sampling client from the new checkpoint
    print("4. Creating sampling client...")
    sampling_client = service_client.create_sampling_client(model_path=sampler_path)

    print("\nDone! You can now use this path in chat.py:")
    print(f'MODEL_PATH = "{sampler_path}"')

    return sampling_client, sampler_path


if __name__ == "__main__":
    main()
