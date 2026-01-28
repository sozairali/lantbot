"""
LantBot Web Application

A simple chat interface for the fine-tuned Lant Pritchett model.
"""

import os
import sys
from pathlib import Path

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from flask import Flask, render_template, request, jsonify, session
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from dotenv import load_dotenv

import tinker
from tinker_cookbook import renderers

from config import SYSTEM_PROMPT, SAMPLING_CONFIG

load_dotenv(PROJECT_ROOT / ".env")

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", os.urandom(24))

# Rate limiting
limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    default_limits=["200 per day", "50 per hour"]
)

# Model configuration
MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "tinker://51f22002-01da-58ea-a6cf-3c557828118d:train:0/sampler_weights/lantbot_sampler"
)

# Global model components (initialized once)
_model_components = {
    "sampling_client": None,
    "tokenizer": None,
    "renderer": None,
    "initialized": False
}


def get_model():
    """Get or initialize the model components."""
    if not _model_components["initialized"]:
        print(f"Initializing model from: {MODEL_PATH}")
        service_client = tinker.ServiceClient()
        _model_components["sampling_client"] = service_client.create_sampling_client(
            model_path=MODEL_PATH
        )
        _model_components["tokenizer"] = _model_components["sampling_client"].get_tokenizer()
        _model_components["renderer"] = renderers.get_renderer(
            name="llama3",
            tokenizer=_model_components["tokenizer"]
        )
        _model_components["initialized"] = True
        print("Model initialized successfully!")

    return (
        _model_components["sampling_client"],
        _model_components["tokenizer"],
        _model_components["renderer"]
    )


def generate_response(messages):
    """Generate a response from the model given conversation history."""
    sampling_client, tokenizer, renderer = get_model()

    # Build prompt
    prompt = renderer.build_generation_prompt(messages)
    stop_ids = renderer.get_stop_sequences()

    # Sampling parameters
    sampling_params = tinker.SamplingParams(
        max_tokens=SAMPLING_CONFIG["max_tokens"],
        temperature=SAMPLING_CONFIG["temperature"],
        top_p=SAMPLING_CONFIG["top_p"],
        repetition_penalty=SAMPLING_CONFIG["repetition_penalty"],
        stop=stop_ids
    )

    # Generate
    response = sampling_client.sample(
        prompt=prompt,
        num_samples=1,
        sampling_params=sampling_params
    ).result()

    # Parse response
    assistant_message, ok = renderer.parse_response(response.sequences[0].tokens)

    return assistant_message["content"]


@app.route("/")
def index():
    """Serve the main chat interface."""
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
@limiter.limit("30 per minute")
def chat():
    """Handle chat API requests."""
    try:
        data = request.get_json()

        if not data or "message" not in data:
            return jsonify({"error": "No message provided"}), 400

        user_message = data["message"].strip()
        if not user_message:
            return jsonify({"error": "Empty message"}), 400

        # Get conversation history from request (or start fresh)
        history = data.get("history", [])

        # Build messages list with system prompt
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Add history
        for msg in history:
            messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })

        # Add current user message
        messages.append({"role": "user", "content": user_message})

        # Generate response
        response_text = generate_response(messages)

        return jsonify({
            "response": response_text,
            "success": True
        })

    except Exception as e:
        print(f"Error in chat endpoint: {e}")
        return jsonify({
            "error": "An error occurred while generating a response. Please try again.",
            "success": False
        }), 500


@app.route("/api/health")
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy"})


@app.route("/api/clear", methods=["POST"])
def clear():
    """Clear conversation (for session-based storage if implemented)."""
    return jsonify({"success": True, "message": "Conversation cleared"})


# Error handlers
@app.errorhandler(429)
def ratelimit_handler(e):
    return jsonify({
        "error": "Rate limit exceeded. Please slow down.",
        "success": False
    }), 429


@app.errorhandler(500)
def internal_error(e):
    return jsonify({
        "error": "Internal server error",
        "success": False
    }), 500


if __name__ == "__main__":
    # Pre-initialize model on startup
    print("Starting LantBot Web Server...")
    get_model()

    # Run server
    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    port = int(os.getenv("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=debug_mode
    )
