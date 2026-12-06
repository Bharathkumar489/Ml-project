import mock_llm, llm_client
from llm_client import call_llm, call_llm_full, LLMError

AUTH = {"Authorization": "Bearer test", "Content-Type": "application/json"}
PAY = {"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}], "temperature": 0.0, "max_tokens": 50}

print("(a) error codes")
mock_llm.reset()
print("  no Authorization header ->", mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"}, json=PAY).status_code)
mock_llm.reset()
print("  wrong URL ->", mock_llm.post("https://example.com/wrong", headers=AUTH, json=PAY).status_code)
for label, kw, msgs in [("empty key via call_llm", {"api_key": ""}, PAY["messages"]),
                        ("wrong url via call_llm", {"url": "https://example.com/wrong"}, PAY["messages"]),
                        ("empty messages via call_llm", {}, [])]:
    mock_llm.reset()
    try:
        call_llm(msgs, **kw)
    except LLMError as e:
        print(f"  {label}: LLMError '{e}' | posts used: {mock_llm._state['calls']} (no retry)")

print("(b) max_tokens=3")
mock_llm.reset(); llm_client.reset_stats()
text, finish = call_llm_full([{"role": "user", "content": "Tell me about yourself."}], max_tokens=3)
print("  text:", repr(text), "| finish_reason:", finish)

print("(c) no memory")
mock_llm.reset()
print("  alone:", call_llm([{"role": "user", "content": "What is my name?"}]))
mock_llm.reset()
print("  with history:", call_llm([{"role": "user", "content": "My name is Asha."},
                                   {"role": "assistant", "content": "Nice to meet you."},
                                   {"role": "user", "content": "What is my name?"}]))

print("(d) 30 calls with retry")
mock_llm.reset(); llm_client.reset_stats()
for _ in range(30):
    call_llm([{"role": "user", "content": "hello"}])
print("  rate-limited responses recovered:", llm_client.STATS["rate_limited"], "| total calls to post:", mock_llm._state["calls"])
