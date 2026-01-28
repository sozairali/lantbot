import tinker
from tinker import types
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("TINKER_API_KEY")

service_client = tinker.ServiceClient()

# 1) Pick any Qwen model the server says is available
caps = service_client.get_server_capabilities()
qwen_models = [m.model_name for m in caps.supported_models if m.model_name.lower().startswith("qwen/")]
assert qwen_models, "No Qwen models available on your server."
base_model = qwen_models[0]
print("Using base_model:", base_model)

# 2) Get a tokenizer from Tinker (no HF needed)
training_client = service_client.create_lora_training_client(base_model=base_model)
tokenizer = training_client.get_tokenizer()  # Tinker quickstart pattern :contentReference[oaicite:1]{index=1}

# 3) Create sampling client and send ModelInput
sampling_client = service_client.create_sampling_client(base_model=base_model)
prompt_text = "English: coffee break\nPig Latin:"
prompt = types.ModelInput.from_ints(tokenizer.encode(prompt_text))

params = tinker.SamplingParams(max_tokens=30, temperature=0.0, stop=["\n"])
future = sampling_client.sample(prompt=prompt, sampling_params=params, num_samples=1)

resp = future.result()
print("Decoded:", tokenizer.decode(resp.sequences[0].tokens))
