# utils.py
"""LLM calls for category, Belbin role and tone classification.

Backends: Claude (Anthropic), a local OpenAI-compatible server such as Ollama,
and Gemini (google-genai). Pick one with LLM_BACKEND in config.py or the
LLM_BACKEND environment variable: "claude", "ollama", "gemini" or "auto".
"auto" uses Claude if a key is set, else Ollama if the server answers, else Gemini.

Clients are created on first use, so importing this module makes no network
calls and downloads nothing.
"""
import json
import logging
import os
import sys
import time

from prompts import FIRST_LEVEL_PROMPT, BELBIN_ROLE_PROMPTS, SYNONYM_PROMPT, TONE_PROMPT

logger = logging.getLogger(__name__)

try:
    import config
except ImportError:
    logger.critical("config.py not found. Copy config.example.py to config.py and fill it in.")
    sys.exit(1)


def _cfg(name, default=None, env=None):
    """Environment variable wins over config.py, which wins over the default."""
    value = os.environ.get(env or name)
    if value not in (None, ""):
        return value
    return getattr(config, name, default)


DELAY_SECONDS = float(_cfg("DELAY_SECONDS", 2))
MAX_RETRIES = int(_cfg("MAX_RETRIES", 3))

ANTHROPIC_API_KEY = _cfg("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL_NAME = _cfg("ANTHROPIC_MODEL_NAME", "claude-sonnet-5-5")

LOCAL_LLM_URL = _cfg("LOCAL_LLM_URL")
LOCAL_LLM_MODEL_NAME = _cfg("LOCAL_LLM_MODEL_NAME")
LOCAL_LLM_API_KEY = _cfg("LOCAL_LLM_API_KEY", "ollama")

GOOGLE_API_KEY = _cfg("GOOGLE_API_KEY")
GOOGLE_MODEL_NAME = _cfg("GOOGLE_MODEL_NAME", "gemini-helium")

LLM_BACKEND = str(_cfg("LLM_BACKEND", "auto")).lower()
BACKENDS = ("claude", "ollama", "gemini")

SYSTEM_PROMPT = "You are an expert assistant. Respond ONLY in the requested format."
ERROR_LABELS = {"JSONERROR", "APIERROR", "SAFETY_BLOCKED", "LOCAL_API_ERROR", "PROCESSERROR", "FATALERROR"}


# --- Clients (created lazily) ---

_clients = {}


def _claude():
    if "claude" not in _clients:
        import anthropic
        _clients["claude"] = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    return _clients["claude"]


def _ollama():
    if "ollama" not in _clients:
        from openai import OpenAI
        _clients["ollama"] = OpenAI(base_url=LOCAL_LLM_URL, api_key=LOCAL_LLM_API_KEY)
    return _clients["ollama"]


def _gemini():
    if "gemini" not in _clients:
        from google import genai
        _clients["gemini"] = genai.Client(api_key=GOOGLE_API_KEY)
    return _clients["gemini"]


def _ollama_reachable():
    if not (LOCAL_LLM_URL and LOCAL_LLM_MODEL_NAME):
        return False
    try:
        import requests
        requests.get(LOCAL_LLM_URL.replace("/v1", ""), timeout=3).raise_for_status()
        return True
    except Exception as e:
        logger.warning(f"Local LLM server at {LOCAL_LLM_URL} not reachable: {e}")
        return False


_resolved_backend = None


def active_backend():
    """Returns (backend, model_name) that call_llm will use."""
    global _resolved_backend
    if _resolved_backend is None:
        if LLM_BACKEND in BACKENDS:
            _resolved_backend = LLM_BACKEND
        elif ANTHROPIC_API_KEY:
            _resolved_backend = "claude"
        elif _ollama_reachable():
            _resolved_backend = "ollama"
        else:
            _resolved_backend = "gemini"
        logger.info(f"LLM backend: {_resolved_backend} ({model_name(_resolved_backend)})")
    return _resolved_backend, model_name(_resolved_backend)


def model_name(backend):
    return {"claude": ANTHROPIC_MODEL_NAME, "ollama": LOCAL_LLM_MODEL_NAME, "gemini": GOOGLE_MODEL_NAME}[backend]


# --- One call per backend; each returns the response text or raises ---

def _call_claude(prompt):
    response = _claude().messages.create(
        model=ANTHROPIC_MODEL_NAME, max_tokens=1000, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        raise _Blocked("refusal")
    return "".join(b.text for b in response.content if getattr(b, "type", "") == "text")


def _call_ollama(prompt):
    response = _ollama().chat.completions.create(
        model=LOCAL_LLM_MODEL_NAME, max_tokens=1000, temperature=0,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content if response.choices else ""


def _call_gemini(prompt):
    from google.genai import types
    response = _gemini().models.generate_content(
        model=GOOGLE_MODEL_NAME, contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0),
    )
    feedback = getattr(response, "prompt_feedback", None)
    if feedback is not None and getattr(feedback, "block_reason", None):
        raise _Blocked(str(feedback.block_reason))
    return response.text or ""


class _Blocked(Exception):
    pass


_CALLERS = {"claude": _call_claude, "ollama": _call_ollama, "gemini": _call_gemini}


def call_llm(prompt_template, sentence, delay=DELAY_SECONDS, max_retries=MAX_RETRIES, **_ignored):
    """Formats the prompt and calls the active backend with retries.

    Returns (text, status) where status is "SUCCESS", "SAFETY_BLOCKED",
    "PROMPT_FORMAT_ERROR" or "<BACKEND>_API_ERROR".
    """
    try:
        prompt = prompt_template.format(sentence=sentence)
    except Exception as e:
        logger.error(f"Error formatting prompt: {e}")
        return None, "PROMPT_FORMAT_ERROR"

    backend, _ = active_backend()
    caller = _CALLERS[backend]
    for attempt in range(1, max_retries + 1):
        try:
            text = caller(prompt)
            if text:
                return text, "SUCCESS"
            raise ValueError("empty response")
        except _Blocked as e:
            logger.warning(f"{backend} blocked the request: {e}")
            return None, "SAFETY_BLOCKED"
        except Exception as e:
            logger.warning(f"{backend} API error (attempt {attempt}/{max_retries}): {e}")
            if attempt == max_retries:
                return None, f"{backend.upper()}_API_ERROR"
            wait = max(0.5, delay * (1.5 ** (attempt - 1)))
            if "429" in str(e):
                wait = max(wait, 5)
            time.sleep(wait)
    return None, f"{backend.upper()}_API_ERROR"


# --- Parsing helpers ---

def parse_json_response(response_text):
    """Parses a JSON object from model output, tolerating ```json fences and surrounding text."""
    if not response_text:
        return None
    text = response_text.strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        logger.error(f"No JSON object in response: {response_text!r}")
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as e:
        logger.error(f"Error parsing JSON: {e}. Response text: {response_text!r}")
        return None
    return data if isinstance(data, dict) else None


def _handle_api_call_result(response_text, status_code, step_name, sentence_snippet):
    """Returns (error_label, parsed_json, error_context); error_label is None on success."""
    if status_code != "SUCCESS":
        logger.error(f"API call failed for {step_name} step ({status_code}) for: '{sentence_snippet}'")
        if "SAFETY_BLOCKED" in status_code:
            return "SAFETY_BLOCKED", None, f"API Call Blocked ({status_code})"
        return "APIERROR", None, f"API Call Failed ({status_code})"
    data = parse_json_response(response_text)
    if data is None:
        return "JSONERROR", None, "JSON Parse Error"
    return None, data, None


def _as_list(value):
    return value if isinstance(value, list) else []


# --- Classification steps ---

def get_llm_category(sentence, delay=DELAY_SECONDS, max_retries=MAX_RETRIES):
    """Returns (category, keywords, context). category is action/thought/people/unknown or an error label."""
    snippet = sentence[:50] + "..."
    text, status = call_llm(FIRST_LEVEL_PROMPT, sentence, delay=delay, max_retries=max_retries)
    error_label, data, error_context = _handle_api_call_result(text, status, "category", snippet)
    if error_label:
        return error_label, [], error_context
    return str(data.get("category", "unknown")).lower(), _as_list(data.get("keywords")), "Success"


def get_llm_belbin_role(sentence, category=None, category_prompt_map=BELBIN_ROLE_PROMPTS,
                        delay=DELAY_SECONDS, max_retries=MAX_RETRIES):
    """Returns (role, keywords, context). Classifies the category first unless one is passed in."""
    snippet = sentence[:50] + "..."
    if category is None:
        category, _, category_context = get_llm_category(sentence, delay=delay, max_retries=max_retries)
        if category in ERROR_LABELS:
            return category, [], f"Error in Category Step: {category_context}"
    category = str(category).lower()
    if category not in category_prompt_map:
        return "Unknown", [], "Category Unknown or Not Mapped"
    text, status = call_llm(category_prompt_map[category], sentence, delay=delay, max_retries=max_retries)
    error_label, data, error_context = _handle_api_call_result(text, status, f"role (cat: {category})", snippet)
    if error_label:
        return error_label, [], error_context
    return (data.get("belbin_role", "Unknown"), _as_list(data.get("belbin_role_keywords")),
            data.get("belbin_role_context", "Unknown"))


_NEEDS_TRAINING = {"model needs training", "need more training", "needs more training"}


def get_llm_synonyms(sentence, delay=DELAY_SECONDS, max_retries=MAX_RETRIES):
    """Fallback: asks for any of the nine roles. Returns (role, keywords, context)."""
    snippet = sentence[:50] + "..."
    text, status = call_llm(SYNONYM_PROMPT, sentence, delay=delay, max_retries=max_retries)
    error_label, data, error_context = _handle_api_call_result(text, status, "synonym", snippet)
    if error_label:
        return error_label, [], error_context
    role = data.get("belbin_role", "Unknown")
    context = data.get("belbin_role_context", "Unknown")
    if str(role).strip().lower() in _NEEDS_TRAINING:
        role = "Unknown"
    if isinstance(context, str) and context.strip().lower() in _NEEDS_TRAINING:
        context = "Unknown"
    return role, _as_list(data.get("belbin_role_keywords")), context


_TONES = ("positive", "neutral", "negative")


def get_llm_tone(sentence, delay=DELAY_SECONDS, max_retries=MAX_RETRIES):
    """Returns positive/neutral/negative, "unknown", or an error label."""
    text, status = call_llm(TONE_PROMPT, sentence, delay=delay, max_retries=max_retries)
    if status != "SUCCESS":
        return "SAFETY_BLOCKED" if "SAFETY" in status else "APIERROR"
    word = text.strip().strip(".").lower()
    for tone in _TONES:
        if word.startswith(tone):
            return tone
    return "unknown"
