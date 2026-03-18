"""
Chat with the fine-tuned LantBot model.

Usage:
    python scripts/chat.py                    # Interactive chat (default/style model)
    python scripts/chat.py --knowledge        # Use knowledge-v1 model
    python scripts/chat.py "question"         # Single question mode
    python scripts/chat.py --knowledge "q"    # Single question with knowledge model
"""

import argparse
import sys
from typing import Optional

from dotenv import load_dotenv

from lantbot.config import SYSTEM_PROMPT, KNOWLEDGE_SYSTEM_PROMPT, SAMPLING_CONFIG
from lantbot.utils.youtube import get_project_root

# Model paths
KNOWLEDGE_MODEL_PATH = "tinker://02c40f7e-20ed-57f7-bec5-91d877274191:train:0/sampler_weights/knowledge_v1_sampler"

# Check if tinker is available
TINKER_AVAILABLE = False
tinker = None
renderers = None

try:
    import tinker as _tinker
    from tinker_cookbook import renderers as _renderers

    tinker = _tinker
    renderers = _renderers
    TINKER_AVAILABLE = True
except ImportError:
    pass


def chat(name_or_path: Optional[str] = None, knowledge_mode: bool = False):
    """Interactive chat loop.

    Args:
        name_or_path: Model alias or tinker:// URI. If None, uses default.
        knowledge_mode: If True, use knowledge model and prompt.
    """
    if not TINKER_AVAILABLE:
        print(
            "Error: Tinker not available. Install with: pip install tinker tinker-cookbook"
        )
        return

    # Select model and prompt based on mode
    if knowledge_mode:
        model_path = name_or_path or KNOWLEDGE_MODEL_PATH
        system_prompt = KNOWLEDGE_SYSTEM_PROMPT
        mode_name = "Knowledge"
    else:
        model_path = name_or_path
        system_prompt = SYSTEM_PROMPT
        mode_name = "Style"

    print("=" * 60)
    print(f"LantBot - Chat with Lant Pritchett ({mode_name} mode)")
    print("=" * 60)
    print("Type 'quit' or 'exit' to end the conversation.")
    print("Type 'clear' to start a new conversation.")
    print("=" * 60 + "\n")

    from lantbot.inference.model_loader import load_model

    print("Loading model...")
    sampling_client, tokenizer = load_model(model_path, backend="tinker")
    print("Model loaded!\n")

    # Conversation history
    messages = [{"role": "system", "content": system_prompt}]

    while True:
        # Get user input
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ["quit", "exit"]:
            print("Goodbye!")
            break

        if user_input.lower() == "clear":
            messages = [{"role": "system", "content": system_prompt}]
            print("\n[Conversation cleared]\n")
            continue

        # Add user message
        messages.append({"role": "user", "content": user_input})

        renderer = renderers.get_renderer(name="llama3", tokenizer=tokenizer)

        # Generate prompt
        prompt = renderer.build_generation_prompt(messages)

        # Get stop IDs
        stop_ids = renderer.get_stop_sequences()

        # Sample from the model
        sampling_params = tinker.SamplingParams(
            max_tokens=SAMPLING_CONFIG["max_tokens"],
            temperature=SAMPLING_CONFIG["temperature"],
            top_p=SAMPLING_CONFIG["top_p"],
            repetition_penalty=SAMPLING_CONFIG["repetition_penalty"],
            stop=stop_ids,
        )

        response = sampling_client.sample(
            prompt=prompt, num_samples=1, sampling_params=sampling_params
        ).result()

        assistant_message, ok = renderer.parse_response(response.sequences[0].tokens)

        # Add to history (assistant_message is already a dict with role/content)
        messages.append(assistant_message)

        # Print response
        print(f"\nLant: {assistant_message['content']}\n")


def single_query(
    question: str, name_or_path: Optional[str] = None, knowledge_mode: bool = False
) -> str:
    """
    Ask a single question and get a response.

    Args:
        question: The question to ask
        name_or_path: Model alias or tinker:// URI. If None, uses default.
        knowledge_mode: If True, use knowledge model and prompt.

    Returns:
        The model's response as a string
    """
    if not TINKER_AVAILABLE:
        return "Error: Tinker not available. Install with: pip install tinker tinker-cookbook"

    # Select model and prompt based on mode
    if knowledge_mode:
        model_path = name_or_path or KNOWLEDGE_MODEL_PATH
        system_prompt = KNOWLEDGE_SYSTEM_PROMPT
    else:
        model_path = name_or_path
        system_prompt = SYSTEM_PROMPT

    from lantbot.inference.model_loader import load_model

    sampling_client, tokenizer = load_model(model_path, backend="tinker")

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    renderer = renderers.get_renderer(name="llama3", tokenizer=tokenizer)

    # Generate prompt
    prompt = renderer.build_generation_prompt(messages)

    # Get stop IDs
    stop_ids = renderer.get_stop_sequences()

    # Sample from the model
    sampling_params = tinker.SamplingParams(
        max_tokens=SAMPLING_CONFIG["max_tokens"],
        temperature=SAMPLING_CONFIG["temperature"],
        top_p=SAMPLING_CONFIG["top_p"],
        repetition_penalty=SAMPLING_CONFIG["repetition_penalty"],
        stop=stop_ids,
    )

    response = sampling_client.sample(
        prompt=prompt, num_samples=1, sampling_params=sampling_params
    ).result()

    assistant_message, ok = renderer.parse_response(response.sequences[0].tokens)

    return assistant_message["content"]


def main():
    """Main entry point for chat."""
    paths_root = get_project_root()
    env_file = paths_root / ".env"

    # Load environment variables
    if env_file.exists():
        load_dotenv(env_file)

    # Parse arguments
    parser = argparse.ArgumentParser(description="Chat with LantBot")
    parser.add_argument(
        "--knowledge", "-k",
        action="store_true",
        help="Use knowledge model (trained on publications) instead of style model"
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Question to ask (if not provided, enters interactive mode)"
    )

    args = parser.parse_args()

    if args.question:
        # Single question mode
        question = " ".join(args.question)
        mode = "Knowledge" if args.knowledge else "Style"
        print(f"[{mode} mode]")
        print(f"Question: {question}\n")
        answer = single_query(question, knowledge_mode=args.knowledge)
        print(f"Lant: {answer}")
    else:
        # Interactive chat mode
        chat(knowledge_mode=args.knowledge)


if __name__ == "__main__":
    main()
