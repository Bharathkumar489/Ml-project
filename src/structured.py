"""structured.py -- parse-validate-retry loop shared by ticket extraction and retention briefs."""
from llm_client import call_llm


def call_with_retry(messages, parser, max_retries=2, check=None):
    """Call the model and parse the reply; on failure append the bad reply and a VALIDATION ERROR message and retry.

    check: optional function that raises ValueError for extra consistency rules.
    Returns a dict: record, attempts, status ('valid' or 'manual_review'), first_failure, error. Never raises on bad replies.
    """
    msgs, first_failure, last_error = list(messages), None, None
    for attempt in range(max_retries + 1):
        reply = call_llm(msgs)
        try:
            record = parser.parse(reply)
            if check is not None:
                check(record)
            return {"record": record, "attempts": attempt + 1, "status": "valid",
                    "first_failure": first_failure, "error": None}
        except ValueError as e:      # OutputParserException and pydantic ValidationError are ValueErrors
            err = str(e)[:800]
            first_failure = first_failure or {"reply": reply, "error": err}
            last_error = err
            msgs = msgs + [{"role": "assistant", "content": reply},
                           {"role": "user", "content": "VALIDATION ERROR: " + err}]
    return {"record": None, "attempts": max_retries + 1, "status": "manual_review",
            "first_failure": first_failure, "error": last_error}
