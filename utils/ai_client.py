"""
Minimal client for the Google Gemini API (Generative Language API, native REST endpoint).

The API key is NEVER hard-coded - it is read from the GEMINI_API_KEY environment variable at
request time. GEMINI_API_KEY (and the optional GEMINI_MODEL / GEMINI_API_URL overrides) can be
set either as a real OS environment variable or in a local ".env" file in the project root (see
.env.example); config.py loads that file automatically via python-dotenv before anything reads
os.environ, so by the time this module runs, a value from .env is already a normal environment
variable here - no extra wiring needed in this file.

Key formats: Google AI Studio issues two kinds of Gemini API keys -
  - legacy "Standard" keys, prefixed "AIza" (older projects)
  - current "Auth" keys, prefixed "AQ." (what AI Studio issues by default since May 2026)
Both are accepted here. Per Google's own docs (https://ai.google.dev/gemini-api/docs/api-key and
https://ai.google.dev/gemini-api/docs/generate-content/api-key), BOTH key types authenticate the
exact same way against the native generativelanguage.googleapis.com REST endpoint: a single
"x-goog-api-key: YOUR_API_KEY" request header. No SDK, OAuth flow, or Interactions API session
is required for this - the stateless generateContent call below (one HTTP request per chat turn,
with the running conversation re-sent as "contents" each time) is Google's officially documented,
fully supported way to call Gemini, and keeps this project's existing "chat history lives in the
browser only" design intact (no new session/interaction state to store server-side).

If the key is missing, badly formatted, or the API call fails, callers get a clear AIClientError
so the chat page can show a friendly message instead of crashing.

Only the standard library is used for the HTTP call itself (urllib), so no SDK is required.
Docs: https://ai.google.dev/gemini-api/docs
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

DEFAULT_API_URL = "https://generativelanguage.googleapis.com/v1beta/models"
# Stable, faster general-purpose Flash model; override with GEMINI_MODEL if needed.
DEFAULT_MODEL = "gemini-3.6-flash"
# Gemini 3.x models "think" before answering, which can take well over 20s for longer career-advice
# prompts - 20s was too tight and caused spurious client-side timeouts. 45s is generous enough for
# that while still failing fast on a genuinely dead connection; override with GEMINI_TIMEOUT.
DEFAULT_REQUEST_TIMEOUT = 70  # seconds
# IMPORTANT: on Gemini 3.x, maxOutputTokens is ONE shared budget for the hidden "thinking" tokens
# PLUS the visible answer. 700 was far too small - thinking used most of it and replies were cut off
# mid-sentence (finishReason MAX_TOKENS). 4096 leaves room for a full study plan; override with
# GEMINI_MAX_OUTPUT_TOKENS.
MAX_REPLY_TOKENS = 4096

# Only 429 (rate/quota limit) and 503 (temporarily overloaded) are transient - everything else
# (400/401/403, bad response, timeout, network error) is retried zero times, per spec.
_RETRYABLE_STATUS_CODES = (429, 503)
_MAX_RETRIES = 2  # up to 2 retries = 3 attempts total
_RETRY_BACKOFF_SECONDS = 1.5  # exponential: 1.5s, then 3s between attempts

# Both current Google AI Studio key formats: legacy "AIza..." Standard keys and the current
# "AQ...." Auth keys (https://ai.google.dev/gemini-api/docs/api-key). Length is only sanity-checked
# (not pinned to one format's exact length) since both formats are accepted.
_VALID_KEY_PREFIXES = ("AIza", "AQ.")
_MIN_KEY_LENGTH = 20


class AIClientError(Exception):
    """Raised when the AI API key is missing/invalid or the request fails - always safe to show to the user."""


def is_configured():
    return bool(os.environ.get("GEMINI_API_KEY"))


def _require_api_key():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise AIClientError(
            "The AI Career Assistant is not configured yet. Set GEMINI_API_KEY to your Google "
            "Gemini API key - either as a real environment variable, or in a .env file in the "
            "project root (copy .env.example to .env), then restart the server.")
    if (not api_key.startswith(_VALID_KEY_PREFIXES) or len(api_key) < _MIN_KEY_LENGTH
            or re.search(r"\s", api_key)):
        raise AIClientError(
            "The GEMINI_API_KEY value does not look like a valid Google Gemini API key (it "
            "should start with 'AIza' (standard key) or 'AQ.' (auth key), with no spaces). Get "
            "one at https://aistudio.google.com/app/apikey, then check your .env file or "
            "environment variable and restart the server.")
    return api_key


def _request_timeout():
    """Per-request timeout in seconds; override with GEMINI_TIMEOUT if the default isn't enough."""
    raw = os.environ.get("GEMINI_TIMEOUT", "").strip()
    if raw:
        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return DEFAULT_REQUEST_TIMEOUT


def _max_output_tokens():
    raw = os.environ.get("GEMINI_MAX_OUTPUT_TOKENS", "").strip()
    if raw.isdigit() and int(raw) >= 256:
        return int(raw)
    return MAX_REPLY_TOKENS


def _generation_config(model):
    config = {"maxOutputTokens": _max_output_tokens(), "temperature": 0.7}
    # Keep Gemini 3.x thinking light so tokens go to the visible answer (chat replies don't need
    # deep reasoning). "low" is accepted by every Gemini 3 model; other models are left untouched.
    if model.lower().startswith("gemini-3"):
        config["thinkingConfig"] = {"thinkingLevel": "low"}
    return config


def _to_gemini_role(role):
    """Gemini uses "user"/"model" instead of "user"/"assistant"."""
    return "model" if role == "assistant" else "user"


def _error_detail(exc):
    """Best-effort extraction of Google's own error message from an HTTPError body."""
    try:
        return json.loads(exc.read().decode("utf-8")).get("error", {}).get("message", "")
    except Exception:  # noqa: BLE001
        return ""


def _raise_for_status(exc):
    """
    Turn an HTTPError from the Gemini API into a specific, friendly AIClientError.
    Handles the status codes Gemini actually returns: 400, 401, 403, 429, 503 (plus a generic
    fallback for anything else).
    """
    detail = _error_detail(exc)
    suffix = f" ({detail})" if detail else ""

    if exc.code == 400:
        raise AIClientError(
            "Google Gemini rejected the request (400 Bad Request)." + suffix +
            " Check that the API key is valid and GEMINI_MODEL supports generateContent. "
            "Try GEMINI_MODEL=gemini-3.6-flash in .env, then restart the server.") from exc
    if exc.code == 404:
        raise AIClientError(
            "The selected Gemini model or API endpoint was not found (404)." + suffix +
            " Set GEMINI_MODEL=gemini-3.6-flash in .env and restart the server.") from exc
    if exc.code == 401:
        raise AIClientError(
            "Google Gemini rejected the API key (401 Unauthorized). Double-check the "
            f"GEMINI_API_KEY value in your .env file or environment variable{suffix}, then "
            "restart the server.") from exc
    if exc.code == 403:
        raise AIClientError(
            "Google Gemini refused this request (403 Forbidden). The key may not be enabled for "
            "the Generative Language API, may be restricted to a different API/app, or your "
            f"project may need billing enabled{suffix}. Check the key's settings at "
            "https://aistudio.google.com/app/apikey.") from exc
    if exc.code == 429:
        raise AIClientError(
            "The AI Career Assistant hit Google Gemini's rate/quota limit and retried "
            f"{_MAX_RETRIES} times without success (429 Too Many Requests){suffix}. Please wait "
            "a minute and try again.") from exc
    if exc.code == 503:
        raise AIClientError(
            "Google Gemini's servers are still overloaded after "
            f"{_MAX_RETRIES} retries (503 Service Unavailable). This is not a problem with your "
            "API key - please try again shortly.") from exc
    raise AIClientError(f"The AI service returned an error ({exc.code}){suffix}.") from exc


def ask_ai(system_prompt, messages):
    """
    messages: list of {"role": "user"|"assistant", "content": "..."} (chat history, oldest first).
    Returns the assistant's reply text. Raises AIClientError on any problem.
    """
    api_key = _require_api_key()
    api_url = os.environ.get("GEMINI_API_URL", DEFAULT_API_URL)
    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": _to_gemini_role(m["role"]), "parts": [{"text": m["content"]}]} for m in messages],
        "generationConfig": _generation_config(model),
    }
    endpoint = f"{api_url.rstrip('/')}/{model}:generateContent"
    request = urllib.request.Request(
        endpoint, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={
            "Content-Type": "application/json",
            # The single header Google's docs specify for BOTH "AIza" standard keys and "AQ."
            # auth keys on the native generativelanguage.googleapis.com endpoint - see module
            # docstring. No different header/flow is needed for either key format.
            "x-goog-api-key": api_key,
        },
    )
    timeout = _request_timeout()
    body = None
    for attempt in range(_MAX_RETRIES + 1):  # attempt 0, 1, 2 -> up to 3 tries total
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            break  # success - stop retrying
        except urllib.error.HTTPError as exc:
            # Only retry genuinely transient errors (429/503), and only if attempts remain.
            # 400/401/403 (and anything else) fail immediately - retrying them would never help.
            if exc.code in _RETRYABLE_STATUS_CODES and attempt < _MAX_RETRIES:
                time.sleep(_RETRY_BACKOFF_SECONDS * (2 ** attempt))  # 1.5s, then 3s
                continue
            _raise_for_status(exc)
        except urllib.error.URLError as exc:
            raise AIClientError("Could not reach the AI service. Check your internet connection and try again.") from exc
        except (TimeoutError, OSError) as exc:
            raise AIClientError(
                f"The AI service did not respond within {int(timeout)} seconds. This can happen "
                "on a complex question or a slow connection. Please try again, or ask a shorter "
                "question.") from exc
        except (ValueError, json.JSONDecodeError) as exc:
            raise AIClientError("The AI service returned an unexpected response. Please try again.") from exc

    try:
        candidates = body.get("candidates") or []
        if not candidates:
            # Gemini omits "candidates" (with a promptFeedback.blockReason) when its safety
            # filters blocked the prompt - give a specific, friendly reason instead of a crash.
            block_reason = (body.get("promptFeedback") or {}).get("blockReason")
            if block_reason:
                raise AIClientError(
                    f"The AI service could not answer that message (reason: {block_reason}). "
                    "Please rephrase and try again.")
            raise AIClientError("The AI service returned an empty response. Please try again.")
        parts = candidates[0].get("content", {}).get("parts", [])
        reply = "\n".join(p.get("text", "") for p in parts
                          if p.get("text") and not p.get("thought")).strip()
        truncated = candidates[0].get("finishReason") == "MAX_TOKENS"
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise AIClientError("The AI service returned an unexpected response. Please try again.") from exc
    if not reply:
        if truncated:
            raise AIClientError(
                "The AI ran out of its reply length limit before writing an answer. Please ask "
                "again, or raise GEMINI_MAX_OUTPUT_TOKENS in your .env file.")
        raise AIClientError("The AI service returned an empty response. Please try again.")
    if truncated:
        reply += "\n\n(The reply was cut short by the length limit - type \"continue\" to get the rest.)"
    return reply
