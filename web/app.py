"""
LantBot Web Application

A simple chat interface for the fine-tuned Lant Pritchett model.
Uses Tinker's OpenAI-compatible API for lightweight inference.
"""

import os
from flask import Flask, render_template, request, jsonify
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from dotenv import load_dotenv
from openai import OpenAI

from lantbot.config import SYSTEM_PROMPT, SAMPLING_CONFIG

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", os.urandom(24))

# Rate limiting
limiter = Limiter(
    key_func=get_remote_address, app=app, default_limits=["200 per day", "50 per hour"]
)

# Tinker OpenAI-compatible API configuration
TINKER_API_BASE = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
TINKER_API_KEY = os.getenv("TINKER_API_KEY")
MODEL_PATH = os.getenv("MODEL_PATH")
if not MODEL_PATH:
    raise ValueError(
        "MODEL_PATH environment variable must be set (e.g., tinker://your-model-path)"
    )

# Initialize OpenAI client pointing to Tinker
client = OpenAI(base_url=TINKER_API_BASE, api_key=TINKER_API_KEY)


def generate_response(messages):
    """Generate a response using Tinker's OpenAI-compatible API."""
    try:
        response = client.chat.completions.create(
            model=MODEL_PATH,
            messages=messages,
            max_tokens=SAMPLING_CONFIG["max_tokens"],
            temperature=SAMPLING_CONFIG["temperature"],
            top_p=SAMPLING_CONFIG["top_p"],
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error generating response: {e}")
        raise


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
            messages.append({"role": msg["role"], "content": msg["content"]})

        # Add current user message
        messages.append({"role": "user", "content": user_message})

        # Generate response
        response_text = generate_response(messages)

        return jsonify({"response": response_text, "success": True})

    except Exception as e:
        print(f"Error in chat endpoint: {e}")
        return (
            jsonify(
                {
                    "error": "An error occurred while generating a response. Please try again.",
                    "success": False,
                }
            ),
            500,
        )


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
    return (
        jsonify({"error": "Rate limit exceeded. Please slow down.", "success": False}),
        429,
    )


@app.errorhandler(500)
def internal_error(e):
    return jsonify({"error": "Internal server error", "success": False}), 500


if __name__ == "__main__":
    print("Starting LantBot Web Server...")
    print(f"Using Tinker API at: {TINKER_API_BASE}")
    print(f"Model: {MODEL_PATH}")

    # Run server
    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    port = int(os.getenv("PORT", 5000))

    app.run(host="0.0.0.0", port=port, debug=debug_mode)
