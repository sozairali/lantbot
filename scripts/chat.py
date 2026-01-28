"""
Chat with the fine-tuned LantBot model.
"""

import os
from dotenv import load_dotenv
import tinker
from tinker_cookbook import renderers

from config import SYSTEM_PROMPT, SAMPLING_CONFIG

load_dotenv()

# Model path from training - update this after each training run
MODEL_PATH = "tinker://51f22002-01da-58ea-a6cf-3c557828118d:train:0/sampler_weights/lantbot_sampler"


def chat():
    """Interactive chat loop."""
    print("=" * 60)
    print("LantBot - Chat with Lant Pritchett")
    print("=" * 60)
    print("Type 'quit' or 'exit' to end the conversation.")
    print("Type 'clear' to start a new conversation.")
    print("=" * 60 + "\n")

    # Initialize Tinker client
    service_client = tinker.ServiceClient()

    # Load the fine-tuned model
    print(f"Loading model from: {MODEL_PATH}...")
    sampling_client = service_client.create_sampling_client(model_path=MODEL_PATH)
    tokenizer = sampling_client.get_tokenizer()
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

        if user_input.lower() in ['quit', 'exit']:
            print("Goodbye!")
            break

        if user_input.lower() == 'clear':
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("\n[Conversation cleared]\n")
            continue

        # Add user message
        messages.append({"role": "user", "content": user_input})

        renderer = renderers.get_renderer(name="llama3", tokenizer=tokenizer)  

        #Generate prompt
        prompt = renderer.build_generation_prompt(messages)     # returns a ModelInput :contentReference[oaicite:4]{index=4}
        
        #Get stop IDs
        stop_ids = renderer.get_stop_sequences()                # token-id stop sequences :contentReference[oaicite:5]{index=5}
        print(f"DEBUG - Stop sequences: {stop_ids}")
        print(f"DEBUG - Stop sequences type: {type(stop_ids)}")

        # Sample from the model
        sampling_params = tinker.SamplingParams(
            max_tokens=SAMPLING_CONFIG["max_tokens"],
            temperature=SAMPLING_CONFIG["temperature"],
            top_p=SAMPLING_CONFIG["top_p"],
            repetition_penalty=SAMPLING_CONFIG["repetition_penalty"],
            stop=stop_ids
        )
        
        response = sampling_client.sample(
            prompt=prompt,
            num_samples=1,
            sampling_params=sampling_params
        ).result()

        generated_tokens = response.sequences[0].tokens
        print(f"DEBUG - Generated {len(generated_tokens)} tokens")
        print(f"DEBUG - Last 5 tokens: {generated_tokens[-5:]}")
        print(f"DEBUG - Stop token 128009 in output: {128009 in generated_tokens}")
        if 128009 in generated_tokens:
            print(f"DEBUG - Stop token position: {generated_tokens.index(128009)}")

        assistant_message, ok = renderer.parse_response(response.sequences[0].tokens)
        
        raw_text = tokenizer.decode(response.sequences[0].tokens)
        print(f"DEBUG - Raw decoded: {raw_text[:500]}")
        
        
        print(f"DEBUG - Parse ok: {ok}")
        
        # Add to history (assistant_message is already a dict with role/content)
        messages.append(assistant_message)

        # Print response
        print(f"\nLant: {assistant_message['content']}\n")


def single_query(question):
    """Ask a single question and get a response."""
    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(model_path=MODEL_PATH)
    tokenizer = sampling_client.get_tokenizer()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question}
    ]
    renderer = renderers.get_renderer(name="llama3", tokenizer=tokenizer)  

    #Generate prompt
    prompt = renderer.build_generation_prompt(messages)     # returns a ModelInput :contentReference[oaicite:4]{index=4}
    
    #Get stop IDs
    stop_ids = renderer.get_stop_sequences()                # token-id stop sequences :contentReference[oaicite:5]{index=5}

    # Sample from the model
    sampling_params = tinker.SamplingParams(
        max_tokens=SAMPLING_CONFIG["max_tokens"],
        temperature=SAMPLING_CONFIG["temperature"],
        top_p=SAMPLING_CONFIG["top_p"],
        repetition_penalty=SAMPLING_CONFIG["repetition_penalty"],
        stop=stop_ids
    )

    response = sampling_client.sample(
        prompt=prompt,
        num_samples=1,
        sampling_params=sampling_params
    ).result()

    assistant_message, ok = renderer.parse_response(response.sequences[0].tokens)

    return assistant_message['content']
        
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # Single question mode
        question = " ".join(sys.argv[1:])
        print(f"Question: {question}\n")
        answer = single_query(question)
        print(f"Lant: {answer}")
    else:
        # Interactive chat mode
        chat()
