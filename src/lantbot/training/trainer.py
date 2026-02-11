"""
Fine-tune a language model on Lant Pritchett transcripts using Tinker API.

Based on tinker-cookbook's supervised learning loop.
"""

import csv
import json
import logging
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

from lantbot.config import (
    SYSTEM_PROMPT,
    TRAINING_CONFIG,
    STAGE2_TRAINING_CONFIG,
    LLAMA3_TOKENS,
    EOT_WEIGHT,
)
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


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Reproducibility
RANDOM_SEED = 42

# Use config
CONFIG = TRAINING_CONFIG


def get_paths():
    """Get project paths for training."""
    project_root = get_project_root()
    return {
        "data_path": project_root / "data" / "processed" / "training_data.jsonl",
        "log_path": Path(CONFIG["log_path"]),
        "env_file": project_root / ".env",
    }


def load_training_data(path: Path) -> List[Dict]:
    """Load JSONL training data."""
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            examples.append(json.loads(line))
    return examples


def update_system_prompt(messages: List[Dict]) -> List[Dict]:
    """Replace the system prompt with our enhanced version."""
    updated = []
    for msg in messages:
        if msg["role"] == "system":
            updated.append({"role": "system", "content": SYSTEM_PROMPT})
        else:
            updated.append(msg)
    return updated


def messages_to_datum(messages: List[Dict], tokenizer, max_length: int):
    """
    Convert chat messages to Tinker Datum format.

    Weight = 1 for assistant tokens (train on these)
    Weight = 0 for system/user tokens (context only)
    """
    # Apply chat template
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )

    tokens = tokenizer.encode(text, add_special_tokens=False)

    if len(tokens) > max_length:
        tokens = tokens[:max_length]

    weights = build_training_weights(messages, tokens, tokenizer)

    input_tokens = tokens[:-1]
    target_tokens = tokens[1:]
    weights = weights[1:]

    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(tokens=input_tokens),
        loss_fn_inputs={
            "weights": tinker.TensorData(
                data=[float(w) for w in weights],
                dtype="float32",
                shape=[len(weights)],
            ),
            "target_tokens": tinker.TensorData(
                data=target_tokens,
                dtype="int64",
                shape=[len(target_tokens)],
            ),
        },
    )


def build_training_weights(
    messages: List[Dict], tokens: List[int], tokenizer
) -> List[float]:
    """
    Build token-level weights. Train only on assistant responses.
    Includes the <|eot_id|> token with higher weight so model learns to stop.
    """
    weights = [0.0] * len(tokens)
    full_text = tokenizer.decode(tokens)

    # Use config values
    eot_token_id = LLAMA3_TOKENS["eot_id"]

    for msg in messages:
        if msg["role"] == "assistant":
            content = msg["content"]
            start_idx = full_text.find(content)
            if start_idx == -1:
                continue

            prefix = full_text[:start_idx]
            prefix_tokens = tokenizer.encode(prefix, add_special_tokens=False)
            content_tokens = tokenizer.encode(content, add_special_tokens=False)

            start_token = len(prefix_tokens)
            end_token = min(start_token + len(content_tokens), len(tokens))

            # Mark assistant content tokens
            for i in range(start_token, end_token):
                if i < len(weights):
                    weights[i] = 1.0

            # Mark the eot_id token with higher weight
            for i in range(end_token, min(end_token + 5, len(tokens))):
                if tokens[i] == eot_token_id:
                    weights[i] = EOT_WEIGHT
                    break

    return weights


def compute_val_loss(training_client, val_datums: List, batch_size: int) -> float:
    """
    Compute validation loss without gradient updates.
    Uses forward pass only.
    """
    total_weighted_logprobs = 0.0
    total_weights = 0.0

    num_batches = len(val_datums) // batch_size
    if num_batches == 0:
        num_batches = 1

    for batch_idx in range(num_batches):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, len(val_datums))
        batch = val_datums[batch_start:batch_end]

        if not batch:
            continue

        # Forward only - no backward pass, no optimizer step
        fwd_result = training_client.forward(batch, loss_fn="cross_entropy").result()

        for output, datum in zip(fwd_result.loss_fn_outputs, batch):
            logprobs = output["logprobs"].to_torch()
            weights = datum.loss_fn_inputs["weights"].to_torch()
            total_weighted_logprobs += logprobs.dot(weights).item()
            total_weights += weights.sum().item()

    if total_weights == 0:
        return float("nan")

    return -total_weighted_logprobs / total_weights


def train(
    config: Dict,
    data_path: Path,
    from_checkpoint: Optional[str] = None,
) -> Optional[object]:
    """
    Run the training loop with train/validation split.

    Args:
        config: Training configuration dict.
        data_path: Path to JSONL training data.
        from_checkpoint: If provided, load weights from this tinker:// path
            instead of starting fresh from base model. Use for Stage 2+ training.

    Returns:
        The training_client on success, None on failure.
    """
    # Fail fast: check tinker availability
    if not TINKER_AVAILABLE:
        raise ImportError("Tinker not available. Install with: pip install tinker")

    # Fail fast: check API key
    api_key = os.getenv("TINKER_API_KEY")
    if not api_key:
        raise ValueError("TINKER_API_KEY environment variable must be set")

    # Fail fast: validate checkpoint path format if provided
    if from_checkpoint and not from_checkpoint.startswith("tinker://"):
        raise ValueError(
            f"from_checkpoint must be a tinker:// URI, got: {from_checkpoint}"
        )

    # Set random seed for reproducibility
    random.seed(RANDOM_SEED)

    log_path = Path(config["log_path"])
    log_path.mkdir(parents=True, exist_ok=True)

    # Initialize metrics log file (append mode, write header only if new)
    metrics_file = log_path / "training_metrics.csv"
    write_header = not metrics_file.exists() or metrics_file.stat().st_size == 0
    if write_header:
        with open(metrics_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "timestamp",
                    "epoch",
                    "step",
                    "train_loss",
                    "val_loss",
                    "learning_rate",
                ]
            )
    logger.info(f"Metrics will be appended to: {metrics_file}")

    # Load and prepare data
    logger.info(f"Loading training data from {data_path}")
    examples = load_training_data(data_path)
    logger.info(f"Loaded {len(examples)} examples")

    # Update system prompts with enhanced version
    examples = [
        {"messages": update_system_prompt(ex["messages"]), "source": ex.get("source")}
        for ex in examples
    ]

    # Initialize Tinker training client
    service_client = tinker.ServiceClient()

    if from_checkpoint:
        # Continue training from existing checkpoint (loads weights only, fresh optimizer)
        logger.info(f"Loading weights from checkpoint: {from_checkpoint}")
        training_client = service_client.create_training_client_from_state(
            path=from_checkpoint
        )
    else:
        # Fresh LoRA training from base model
        logger.info(f"Initializing fresh LoRA from: {config['model_name']}")
        training_client = service_client.create_lora_training_client(
            base_model=config["model_name"], rank=config["lora_rank"]
        )

    tokenizer = training_client.get_tokenizer()
    logger.info("Tokenizer loaded")

    # Convert to datums
    logger.info("Converting examples to training format...")
    datums = []
    skipped = 0
    for ex in examples:
        try:
            datum = messages_to_datum(ex["messages"], tokenizer, config["max_length"])
            datums.append(datum)
        except Exception as e:
            skipped += 1
            if skipped <= 3:
                logger.warning(f"Skipped example: {e}")

    logger.info(f"Prepared {len(datums)} datums ({skipped} skipped)")

    # Train/validation split
    random.shuffle(datums)
    val_size = int(len(datums) * config["val_split"])
    val_datums = datums[:val_size]
    train_datums = datums[val_size:]

    logger.info(f"Split: {len(train_datums)} train, {len(val_datums)} validation")

    # Training setup
    batch_size = config["batch_size"]
    num_epochs = config["num_epochs"]
    steps_per_epoch = len(train_datums) // batch_size
    total_steps = steps_per_epoch * num_epochs

    logger.info(
        f"Training: {num_epochs} epochs, {steps_per_epoch} steps/epoch, {total_steps} total"
    )

    # Training loop
    step = 0
    best_val_loss = float("inf")
    best_epoch = 0
    current_lr = config["learning_rate"]

    for epoch in range(num_epochs):
        logger.info(f"\n{'='*60}")
        logger.info(f"Epoch {epoch + 1}/{num_epochs}")
        logger.info(f"{'='*60}")

        # Shuffle training data each epoch (not validation)
        random.shuffle(train_datums)
        epoch_train_loss = 0.0
        epoch_steps = 0

        for batch_idx in range(steps_per_epoch):
            start_time = time.time()

            batch_start = batch_idx * batch_size
            batch = train_datums[batch_start : batch_start + batch_size]

            # Cosine learning rate with warmup
            warmup_steps = min(50, total_steps // 10)
            if step < warmup_steps:
                lr_mult = step / warmup_steps
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps)
                lr_mult = 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2

            current_lr = config["learning_rate"] * lr_mult

            adam_params = tinker.AdamParams(
                learning_rate=current_lr, beta1=0.9, beta2=0.95, eps=1e-8
            )

            # Training step: forward, backward, optimize
            fwd_bwd_future = training_client.forward_backward(
                batch, loss_fn="cross_entropy"
            )
            optim_future = training_client.optim_step(adam_params)

            fwd_bwd_result = fwd_bwd_future.result()
            optim_future.result()

            # Compute batch training loss
            total_weighted_logprobs = 0.0
            total_weights = 0.0
            for output, datum in zip(fwd_bwd_result.loss_fn_outputs, batch):
                logprobs = output["logprobs"].to_torch()
                weights = datum.loss_fn_inputs["weights"].to_torch()
                total_weighted_logprobs += logprobs.dot(weights).item()
                total_weights += weights.sum().item()

            batch_loss = -total_weighted_logprobs / max(total_weights, 1)

            # Check for NaN/inf
            if math.isnan(batch_loss) or math.isinf(batch_loss):
                logger.warning(
                    f"Step {step}: Invalid loss detected ({batch_loss}). Skipping."
                )
                step += 1
                continue

            epoch_train_loss += batch_loss
            epoch_steps += 1
            elapsed = time.time() - start_time

            if step % 10 == 0:
                logger.info(
                    f"Step {step:4d}/{total_steps} | "
                    f"Train Loss: {batch_loss:.4f} | "
                    f"LR: {current_lr:.2e} | "
                    f"Time: {elapsed:.1f}s"
                )

            # Periodic checkpoint
            if (
                config["save_every"] > 0
                and step > 0
                and step % config["save_every"] == 0
            ):
                checkpoint_name = f"checkpoint_{step:05d}"
                logger.info(f"Saving checkpoint: {checkpoint_name}")
                training_client.save_state(name=checkpoint_name)

            step += 1

        # End of epoch: compute validation loss
        avg_train_loss = epoch_train_loss / max(epoch_steps, 1)

        logger.info("Computing validation loss...")
        val_loss = compute_val_loss(training_client, val_datums, batch_size)

        logger.info(
            f"Epoch {epoch + 1} complete | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f}"
        )

        # Log metrics to file
        with open(metrics_file, "a", newline="") as f:
            writer = csv.writer(f)
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            writer.writerow(
                [
                    timestamp,
                    epoch + 1,
                    step,
                    f"{avg_train_loss:.6f}",
                    f"{val_loss:.6f}",
                    f"{current_lr:.2e}",
                ]
            )

        # Save checkpoint for this epoch
        epoch_checkpoint_name = f"epoch_{epoch + 1:02d}"
        logger.info(f"Saving epoch checkpoint: {epoch_checkpoint_name}")
        training_client.save_state(name=epoch_checkpoint_name)

        # Track best model based on VALIDATION loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            logger.info(f"New best validation loss! Best epoch is now {best_epoch}")

    logger.info("\nTraining complete!")
    logger.info(f"Best validation loss: {best_val_loss:.4f} (epoch {best_epoch})")
    logger.info(f"Metrics saved to: {metrics_file}")
    logger.info(f"")
    logger.info(f"USE THIS CHECKPOINT: epoch_{best_epoch:02d}")
    logger.info(
        f"Update create_sampler.py with the checkpoint path for epoch_{best_epoch:02d}"
    )

    return training_client


def main():
    """Main training entry point (Stage 1: fresh LoRA from base model)."""
    paths = get_paths()

    # Load environment variables
    if paths["env_file"].exists():
        load_dotenv(paths["env_file"])

    # Fail fast: check training data exists
    if not paths["data_path"].exists():
        raise FileNotFoundError(
            f"Training data not found at {paths['data_path']}\n"
            "Run lantbot-prepare first."
        )

    print("=" * 60)
    print("LantBot Tinker Fine-tuning")
    print("=" * 60)
    print(f"Model: {CONFIG['model_name']}")
    print(f"LoRA Rank: {CONFIG['lora_rank']}")
    print(f"Learning Rate: {CONFIG['learning_rate']}")
    print(f"Epochs: {CONFIG['num_epochs']}")
    print(f"Validation Split: {CONFIG['val_split']*100:.0f}%")
    print(f"Random Seed: {RANDOM_SEED}")
    print("=" * 60)
    print("\nCapturing Lant's tone:")
    print("  - Memorable analogies and stories")
    print("  - Contrarian framing")
    print("  - Thinking-out-loud lecture style")
    print("  - Self-described inciter")
    print("=" * 60 + "\n")

    train(CONFIG, paths["data_path"])


def train_stage2_main():
    """Stage 2 training: Add knowledge from publications to tone-trained model."""
    from lantbot.inference.model_loader import get_model_info

    project_root = get_project_root()
    env_file = project_root / ".env"
    pub_data = project_root / "data" / "publications" / "training_data.jsonl"

    if env_file.exists():
        load_dotenv(env_file)

    # Fail fast: check publications data exists
    if not pub_data.exists():
        raise FileNotFoundError(
            f"Publications training data not found at {pub_data}\n"
            "Run lantbot-generate-qa and lantbot-format-qa first."
        )

    # Fail fast: get Stage 1 checkpoint from model registry
    stage1_model = get_model_info("style-v1-weights")
    if not stage1_model:
        raise ValueError(
            "Model 'style-v1-weights' not found in registry.\n"
            "Register Stage 1 checkpoint first with: lantbot-models register"
        )

    checkpoint_path = stage1_model["path"]

    # Stage 2 config: lower LR, fewer epochs
    stage2_config = {
        **TRAINING_CONFIG,
        "learning_rate": STAGE2_TRAINING_CONFIG["learning_rate"],
        "num_epochs": STAGE2_TRAINING_CONFIG["num_epochs"],
        "val_split": STAGE2_TRAINING_CONFIG["val_split"],
    }

    print("=" * 60)
    print("LantBot Stage 2 Fine-tuning (Publications)")
    print("=" * 60)
    print(f"Base checkpoint: style-v1-weights")
    print(f"  Path: {checkpoint_path}")
    print(f"Learning Rate: {stage2_config['learning_rate']} (lower to preserve tone)")
    print(f"Epochs: {stage2_config['num_epochs']} (fewer - adding knowledge)")
    print(f"Training data: {pub_data}")
    print("=" * 60)
    print("\nAdding Lant's academic ideas to his conversational tone")
    print("=" * 60 + "\n")

    train(stage2_config, pub_data, from_checkpoint=checkpoint_path)


if __name__ == "__main__":
    main()
