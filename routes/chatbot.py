"""AI Career Assistant: chat page + JSON API. Read-only with respect to existing features -
it only reads the student's own profile/prediction data that other routes already expose."""
from flask import Blueprint, jsonify, render_template, request

from routes.student import get_profile
from services import chatbot_service
from utils.ai_client import AIClientError, is_configured
from utils.auth import current_user, student_required

chatbot_bp = Blueprint("chatbot", __name__)

MAX_MESSAGE_LENGTH = 2000


@chatbot_bp.route("/career-assistant")
@student_required
def chat_page():
    user = current_user()
    profile = get_profile(user)
    return render_template("chatbot.html", profile=profile, ai_ready=is_configured(),
                           suggestions=chatbot_service.SUGGESTED_QUESTIONS)


@chatbot_bp.route("/api/chat", methods=["POST"])
@student_required
def api_chat():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send a JSON object with a 'message' field."}), 400

    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "Type a message before sending."}), 400
    if len(message) > MAX_MESSAGE_LENGTH:
        return jsonify({"error": f"Please keep your message under {MAX_MESSAGE_LENGTH} characters."}), 400

    history = data.get("history")
    if history is not None and not isinstance(history, list):
        return jsonify({"error": "Invalid chat history format."}), 400
    if isinstance(history, list) and len(history) > 30:
        history = history[-30:]

    user = current_user()
    profile = get_profile(user)
    try:
        reply = chatbot_service.answer(user, profile, message, history)
    except AIClientError as exc:
        return jsonify({"error": str(exc)}), 503
    return jsonify({"reply": reply})
