"""
Chat with the fine-tuned LantBot model.
"""

import sys
from typing import Optional

from dotenv import load_dotenv

from lantbot.config import SYSTEM_PROMPT, SAMPLING_CONFIG
from lantbot.utils.youtube import get_project_root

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


def chat(name_or_path: Optional[str] = None):
    """Interactive chat loop.

    Args:
        name_or_path: Model alias or tinker:// URI. If None, uses default.
    """
    if not TINKER_AVAILABLE:
        print(
            "Error: Tinker not available. Install with: pip install tinker tinker-cookbook"
        )
        return

    print("=" * 60)
    print("LantBot - Chat with Lant Pritchett")
    print("=" * 60)
    print("Type 'quit' or 'exit' to end the conversation.")
    print("Type 'clear' to start a new conversation.")
    print("=" * 60 + "\n")

    from lantbot.inference.model_loader import load_model

    print("Loading model...")
    sampling_client, tokenizer = load_model(name_or_path, backend="tinker")
    print("Model loaded!\n")

    # Conversation history
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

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
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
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


def single_query(question: str, name_or_path: Optional[str] = None) -> str:
    """
    Ask a single question and get a response.

    Args:
        question: The question to ask
        name_or_path: Model alias or tinker:// URI. If None, uses default.

    Returns:
        The model's response as a string
    """
    if not TINKER_AVAILABLE:
        return "Error: Tinker not available. Install with: pip install tinker tinker-cookbook"

    from lantbot.inference.model_loader import load_model

    sampling_client, tokenizer = load_model(name_or_path, backend="tinker")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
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

    if len(sys.argv) > 1:
        # Single question mode
        question = " ".join(sys.argv[1:])
        print(f"Question: {question}\n")
        answer = single_query(question)
        print(f"Lant: {answer}")
    else:
        # Interactive chat mode
        chat()


if __name__ == "__main__":
    main()
