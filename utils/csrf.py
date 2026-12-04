"""
Minimal CSRF protection.
A random token is stored in the session; every POST must send it back either as a hidden form field
(`csrf_token`) or in the `X-CSRFToken` header (used by fetch() calls).
"""
import hmac
import secrets

from flask import jsonify, request, session, flash, redirect

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def get_token():
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_hex(16)
    return session["_csrf"]


def protect():
    """before_request hook: reject state-changing requests without a valid token."""
    if request.method in SAFE_METHODS:
        return None
    sent = request.form.get("csrf_token") or request.headers.get("X-CSRFToken") or ""
    expected = session.get("_csrf", "")
    if expected and hmac.compare_digest(sent, expected):
        return None
    if request.path.startswith("/api/"):
        return jsonify({"error": "Security token missing or expired. Reload the page and try again."}), 400
    flash("Your session expired or the form was invalid. Please try again.", "danger")
    return redirect(request.referrer or "/")
