"""Debug script to check tokenization."""

import json
from pathlib import Path
import tinker
from tinker_cookbook import renderers
from dotenv import load_dotenv

from config import TRAINING_CONFIG, LLAMA3_TOKENS

load_dotenv()

# Load one example
data_path = Path(__file__).parent.parent / "data" / "processed" / "training_data.jsonl"
with open(data_path, 'r', encoding='utf-8') as f:
    example = json.loads(f.readline())

messages = example["messages"]
print("=== MESSAGES ===")
for msg in messages:
    print(f"{msg['role']}: {msg['content'][:100]}...")

# Get tokenizer using config
service_client = tinker.ServiceClient()
training_client = service_client.create_lora_training_client(
    base_model=TRAINING_CONFIG["model_name"],
    rank=TRAINING_CONFIG["lora_rank"]
)
tokenizer = training_client.get_tokenizer()

EOT_ID = LLAMA3_TOKENS["eot_id"]

print("\n=== METHOD 1: apply_chat_template + encode ===")
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=False
)
print(f"Text (last 200 chars): ...{text[-200:]}")

tokens = tokenizer.encode(text, add_special_tokens=False)
print(f"Total tokens: {len(tokens)}")
print(f"Last 10 tokens: {tokens[-10:]}")
print(f"Contains EOT_ID (eot_id): {EOT_ID in tokens}")
if EOT_ID in tokens:
    print(f"Position of EOT_ID: {tokens.index(EOT_ID)}")

print("\n=== METHOD 2: apply_chat_template with tokenize=True ===")
tokens2 = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=False
)
print(f"Total tokens: {len(tokens2)}")
print(f"Last 10 tokens: {tokens2[-10:]}")
print(f"Contains EOT_ID (eot_id): {EOT_ID in tokens2}")

print("\n=== METHOD 3: renderer (used in inference) ===")
renderer = renderers.get_renderer(name="llama3", tokenizer=tokenizer)
prompt = renderer.build_generation_prompt(messages[:-1])  # Without assistant response
print(f"Prompt type: {type(prompt)}")
print(f"Stop sequences: {renderer.get_stop_sequences()}")

print("\n=== TOKEN DECODE CHECK ===")
print(f"Token EOT_ID decodes to: '{tokenizer.decode([EOT_ID])}'")
print(f"Token 128006 decodes to: '{tokenizer.decode([128006])}'")  # start_header_id
print(f"Token 128007 decodes to: '{tokenizer.decode([128007])}'")  # end_header_id

print("\n=== WEIGHT ASSIGNMENT CHECK ===")
from train_tinker import build_training_weights

weights = build_training_weights(messages, tokens, tokenizer)
print(f"Total weights: {len(weights)}")
print(f"Weights with value 1: {sum(weights)}")

# Find all EOT_ID positions and their weights
eot_positions = [i for i, t in enumerate(tokens) if t == EOT_ID]
print(f"All EOT_ID positions: {eot_positions}")
print(f"Weights at those positions: {[weights[i] for i in eot_positions]}")

# Show weights around the last EOT_ID
last_eot = eot_positions[-1] if eot_positions else -1
if last_eot >= 0:
    start = max(0, last_eot - 5)
    end = min(len(tokens), last_eot + 2)
    print(f"\nTokens around last eot_id (pos {last_eot}):")
    for i in range(start, end):
        decoded = tokenizer.decode([tokens[i]])
        print(f"  [{i}] token={tokens[i]}, weight={weights[i]}, decoded='{decoded}'")
