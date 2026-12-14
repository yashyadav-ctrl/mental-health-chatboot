"""
Flask backend for Mental Health Support Chatbot.
"""

import os
import uuid
from typing import Any, Dict

from flask import Flask, jsonify, render_template, request, session

from chatbot.classifier import IntentClassifier
from chatbot.response_generator import ResponseGenerator


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTENTS_PATH = os.path.join(BASE_DIR, "chatbot", "intents.json")
MODEL_PATH = os.path.join(BASE_DIR, "chatbot_model.joblib")  # optional cached model


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=os.path.join(BASE_DIR, "templates"),
        static_folder=os.path.join(BASE_DIR, "static"),
    )
    app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-me")

    # Initialize classifier and response generator
    try:
        classifier = IntentClassifier(
            intents_path=INTENTS_PATH,
            model_path=MODEL_PATH,
            confidence_threshold=0.45,
        )
    except Exception as e:
        # If training fails at startup, raise a clear error
        raise RuntimeError(f"Failed to initialize chatbot classifier: {e}")

    generator = ResponseGenerator(classifier)

    @app.route("/", methods=["GET"])
    def index():
        # Ensure a session id exists
        if "sid" not in session:
            session["sid"] = str(uuid.uuid4())
        # Initialize conversation history in session (limit to last 20 messages)
        if "history" not in session:
            session["history"] = []
        return render_template("index.html")

    @app.route("/chat", methods=["POST"])
    def chat():
        # Validate JSON
        if not request.is_json:
            return jsonify({"error": "Request must be JSON."}), 400

        data: Dict[str, Any] = request.get_json(silent=True) or {}
        message = data.get("message", "")

        if not isinstance(message, str):
            return jsonify({"error": "Message must be a string."}), 400

        if message.strip() == "":
            return jsonify({"error": "Message cannot be empty."}), 400

        # Ensure session id
        if "sid" not in session:
            session["sid"] = str(uuid.uuid4())
        sid = session["sid"]

        # Keep history (optional context) - limited to last 20 entries
        history = session.get("history", [])
        if not isinstance(history, list):
            history = []

        try:
            result = generator.generate(message=message, session_id=sid, conversation_history=history)
        except Exception:
            return jsonify({"error": "Sorry, something went wrong on the server."}), 500

        # Update history
        history.append({"role": "user", "text": message})
        history.append({"role": "bot", "text": result["response"], "intent": result.get("intent")})
        # Limit history length
        if len(history) > 20:
            history = history[-20:]
        session["history"] = history

        return jsonify(
            {
                "response": result["response"],
                "intent": result.get("intent", "unknown"),
                "confidence": result.get("confidence", 0.0),
            }
        )

    @app.route("/reset", methods=["POST"])
    def reset():
        if "sid" in session:
            sid = session["sid"]
        else:
            sid = str(uuid.uuid4())
            session["sid"] = sid

        # Reset generator session memory
        generator.reset_session(sid)
        session["history"] = []
        return jsonify({"message": "Conversation reset successfully."})

    return app


if __name__ == "__main__":
    app = create_app()
    # For local dev
    app.run(host="127.0.0.1", port=5000, debug=True)
