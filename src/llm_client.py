"""llm_client.py -- reliable chat-completion client (offline mock by default, real endpoint via LLM_MODE=live)."""
import logging
import os
import time

import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
MODEL = "openai/gpt-4o-mini"
LIVE_URL = os.getenv("LLM_URL", "https://openrouter.ai/api/v1/chat/completions")
STATS = {"rate_limited": 0, "length_truncations": 0, "last_finish_reason": None}
ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant"}
log = logging.getLogger("llm_client")


class LLMError(RuntimeError):
    """Raised for non-retryable HTTP errors (400, 401, 404) and when 429 retries are exhausted."""


def reset_stats():
    """Zero the counters used to report recovered rate limits and truncations."""
    STATS.update(rate_limited=0, length_truncations=0, last_finish_reason=None)


def messages_from_prompt(prompt_value):
    """Convert a LangChain prompt value into a list of {'role', 'content'} dictionaries."""
    return [{"role": ROLE_MAP[m.type], "content": m.content} for m in prompt_value.to_messages()]


def _headers(api_key):
    """Build the Authorization and Content-Type headers."""
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def _payload(messages, temperature, max_tokens):
    """Build the request body."""
    return {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}


def _send(url, headers, payload):
    """POST to the mock by default, or to the real endpoint when LLM_MODE=live."""
    if os.getenv("LLM_MODE", "").lower() == "live":
        import requests
        return requests.post(url or LIVE_URL, headers=headers, json=payload, timeout=60)
    return mock_llm.post(url or mock_llm.URL, headers=headers, json=payload)


def _error_text(resp):
    """Extract a readable error message from a failed response."""
    try:
        return resp.json().get("error", {}).get("message", resp.text)
    except Exception:
        return getattr(resp, "text", "")


def call_llm_full(messages, temperature=0.0, max_tokens=300, api_key=None, url=None):
    """Call the chat API and return (text, finish_reason).

    Retries only on 429 (at most 3 retries, waiting BASE_DELAY * 2**n before retry n).
    Raises LLMError without retrying on 400, 401 and 404. Logs a note when finish_reason is 'length'.
    The live key is read from OPENROUTER_API_KEY; no key is ever stored in code.
    """
    live = os.getenv("LLM_MODE", "").lower() == "live"
    if api_key is None:
        api_key = os.getenv("OPENROUTER_API_KEY", "") if live else "mock-key"
        if live and not api_key:
            raise LLMError("LLM_MODE=live needs the OPENROUTER_API_KEY environment variable")
    headers, payload = _headers(api_key), _payload(messages, temperature, max_tokens)
    for n in range(MAX_RETRIES + 1):
        resp = _send(url, headers, payload)
        code = resp.status_code
        if code == 200:
            choice = resp.json()["choices"][0]
            text, finish = choice["message"]["content"], choice["finish_reason"]
            STATS["last_finish_reason"] = finish
            if finish == "length":
                STATS["length_truncations"] += 1
                log.warning("reply truncated: finish_reason is 'length' (max_tokens=%s)", max_tokens)
            return text, finish
        if code == 429:
            STATS["rate_limited"] += 1
            if n < MAX_RETRIES:
                time.sleep(BASE_DELAY * 2 ** n)
                continue
            raise LLMError("HTTP 429: rate limit persisted after 3 retries")
        if code in (400, 401, 404):
            raise LLMError(f"HTTP {code}: {_error_text(resp)}")
        raise LLMError(f"Unexpected HTTP {code}: {_error_text(resp)}")


def call_llm(messages, temperature=0.0, max_tokens=300, api_key=None, url=None):
    """Call the chat API and return only the generated text (see call_llm_full)."""
    return call_llm_full(messages, temperature, max_tokens, api_key, url)[0]
