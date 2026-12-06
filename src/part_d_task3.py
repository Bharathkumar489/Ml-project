import json, collections
from typing import Literal, Optional
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
import mock_llm, llm_client
from llm_client import messages_from_prompt
from structured import call_with_retry

CATS = ["billing", "signal", "plan_change", "cancellation", "other"]


class TicketRecord(BaseModel):
    """Structured fields extracted from one support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


print("=== What Pydantic does ===")
for label, kw in [("urgency '3' (string)", dict(category="billing", urgency="3", wants_refund=False)),
                  ("urgency=9", dict(category="billing", urgency=9, wants_refund=False)),
                  ("category='refund'", dict(category="refund", urgency=3, wants_refund=False))]:
    try:
        r = TicketRecord(**kw)
        print(f"  {label}: accepted, urgency={r.urgency!r} ({type(r.urgency).__name__})")
    except ValidationError as e:
        for err in e.errors():
            print(f"  {label}: ValidationError field={err['loc'][0]} error type={err['type']}")

parser = PydanticOutputParser(pydantic_object=TicketRecord)
SYSTEM = ("TICKET EXTRACTOR. You extract structured data from customer support tickets. "
          "Reply with one JSON object only and no other text. Use category 'other' if no category fits.\n"
          "{format_instructions}")
prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{ticket}")]).partial(
    format_instructions=parser.get_format_instructions())


def failure_kind(ff):
    """Name the kind of first-attempt failure from the model's bad reply."""
    try:
        d = json.loads(ff["reply"])
    except json.JSONDecodeError:
        return "not JSON: chatty prose" if "{" in ff["reply"] else "not JSON: unreadable ticket"
    if not isinstance(d, dict):
        return "schema: other"
    if d.get("urgency") not in (1, 2, 3, 4, 5):
        return "schema: urgency out of range"
    if d.get("category") not in CATS:
        return "schema: category outside list"
    return "schema: other"


tickets = pd.read_csv("data/raw/tickets.csv", keep_default_na=False)
mock_llm.reset(); llm_client.reset_stats()
status, kinds, valid_records = collections.Counter(), collections.Counter(), []
with open("outputs/ticket_extractions.jsonl", "w") as f:
    for _, t in tickets.iterrows():
        res = call_with_retry(messages_from_prompt(prompt.invoke({"ticket": t["text"]})), parser, max_retries=2)
        rec = res["record"]
        f.write(json.dumps({"ticket_id": t.ticket_id, "status": res["status"], "attempts": res["attempts"],
                            "record": json.loads(rec.model_dump_json()) if rec else None}) + "\n")
        if res["first_failure"]:
            kinds[failure_kind(res["first_failure"])] += 1
        if res["status"] == "valid":
            status["valid on first attempt" if res["attempts"] == 1 else "valid after one retry"] += 1
            valid_records.append(rec)
        else:
            status["manual_review"] += 1

print("\noutcomes:", dict(status))
print("first-attempt failures:", sum(kinds.values()), dict(kinds))
print("rate-limited responses recovered:", llm_client.STATS["rate_limited"])
print("valid records:", len(valid_records), "| wants_refund true:", sum(r.wants_refund for r in valid_records),
      "| null subscriber_id:", sum(r.subscriber_id is None for r in valid_records))
