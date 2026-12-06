import os
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, request
from werkzeug.exceptions import BadRequest, HTTPException

from assistant import PolicyAssistant


load_dotenv()


def create_app(assistant: Any | None = None) -> Flask:
    app = Flask(__name__)
    app.extensions["policy_assistant"] = assistant

    @app.get("/health")
    def health() -> tuple[Any, int]:
        return jsonify({"status": "ok"}), 200

    @app.post("/ask")
    def ask() -> tuple[Any, int]:
        if not request.is_json:
            return jsonify({"error": "Request body must be JSON."}), 400
        try:
            payload = request.get_json()
        except BadRequest:
            return jsonify({"error": "Invalid JSON body."}), 400

        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 422
        question = payload.get("question")
        if not isinstance(question, str) or not question.strip():
            return jsonify({"error": "question must be a non-empty string."}), 422
        if len(question) > 1000:
            return jsonify({"error": "question must be at most 1000 characters."}), 422

        try:
            service = app.extensions.get("policy_assistant")
            if service is None:
                service = PolicyAssistant.from_environment()
                app.extensions["policy_assistant"] = service
            result = service.ask(question)
            return (
                jsonify(
                    {
                        "question": question,
                        "answered": result["answered"],
                        "answer": result["answer"],
                        "citations": result["citations"],
                    }
                ),
                200,
            )
        except Exception as error:
            app.logger.exception("Failed to answer a policy question.")
            return jsonify({"error": str(error)}), 500

    @app.errorhandler(HTTPException)
    def handle_http_error(error: HTTPException) -> tuple[Any, int]:
        return jsonify({"error": error.description}), error.code or 500

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    assistant = PolicyAssistant.from_environment()
    assistant.prepare()
    app.extensions["policy_assistant"] = assistant
    app.run(host="0.0.0.0", port=port)
