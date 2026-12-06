"""copilot.py -- retention briefs for the priority subscribers."""
import json
import os
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser

import mock_llm
from features import build_features, FEAT, NUM
from rag import PolicyIndex, format_context
from structured import call_with_retry

DB = os.path.join("data", "tataplay.db")
POLICY_FILES = sorted(os.listdir(os.path.join("data", "policies")))
SYSTEM = ("RETENTION BRIEF. You write a short retention brief for one subscriber. "
          "Reply with one JSON object only, with the keys subscriber_id, risk_band, recommended_action and policy_source. "
          "Use only the policy context provided; policy_source is the file name that holds the policy you used.")
_CACHE = {}


class RetentionBrief(BaseModel):
    """Validated retention brief."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


parser = PydanticOutputParser(pydantic_object=RetentionBrief)


def _res():
    """Load (once) the model, policy index, priority list, segments and database connection."""
    if not _CACHE:
        _CACHE["model"] = joblib.load("outputs/churn_model.joblib")
        _CACHE["index"] = PolicyIndex(400, 60)
        _CACHE["priority"] = pd.read_csv("outputs/retention_priority.csv").set_index("subscriber_id")
        _CACHE["segments"] = pd.read_csv("outputs/segments.csv").set_index("subscriber_id")
        _CACHE["con"] = sqlite3.connect(DB)
    return _CACHE


def risk_band(p):
    """High if p >= 0.40, Medium if p >= 0.20, otherwise Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def feature_row(con, sid):
    """Build the one-row feature frame for re-scoring with the shared Part B feature function."""
    subs = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(sid,))
    rech = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=(sid,))
    df = build_features(subs, rech).replace({None: np.nan})
    df[NUM] = df[NUM].apply(pd.to_numeric, errors="coerce")
    return df


def expected_rule(band, tenure, n_failed):
    """Key phrase of the offer the policy text prescribes for these facts."""
    if band != "High":
        return "No retention offer applies"
    if n_failed >= 3:
        return "auto-renew setup call"
    return "loyalty discount of 15 percent" if tenure >= 12 else "free add-on pack for 2 months"


def build_brief(subscriber_id):
    """Build and validate the retention brief for one subscriber; returns a dict with the facts and the result."""
    r = _res(); con = r["con"]; sid = subscriber_id
    tenure = int(con.execute("SELECT tenure_months FROM subscribers WHERE subscriber_id = ?", (sid,)).fetchone()[0])
    n_failed = int(con.execute("SELECT COALESCE(SUM(status = 'failed'), 0) FROM recharges WHERE subscriber_id = ?",
                               (sid,)).fetchone()[0])
    df = feature_row(con, sid)
    assert int(df.n_failed_6m.iloc[0]) == n_failed, "SQL and feature function disagree on failed recharges"
    p_file = float(r["priority"].loc[sid, "churn_probability"])
    p_now = float(r["model"].predict_proba(df[FEAT])[:, 1][0])
    assert np.isclose(p_now, p_file, atol=1e-4), f"re-score {p_now:.4f} != file {p_file:.4f} for {sid}"
    band = risk_band(p_file)
    segment = r["segments"].loc[sid, "segment_name"]
    hits = r["index"].retrieve(f"retention offer for a {band} risk subscriber with {tenure} months tenure "
                               f"and {n_failed} failed recharges", 3)
    user = (f"FACTS:\nsubscriber_id: {sid}\nrisk_band: {band}\ntenure_months: {tenure}\n"
            f"failed_recharges_6m: {n_failed}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{format_context(hits)}")

    def check(rec):
        """Consistency checks against the facts that were sent."""
        if rec.subscriber_id != sid:
            raise ValueError(f"subscriber_id must be {sid}")
        if rec.risk_band != band:
            raise ValueError(f"risk_band must be {band}")
        if rec.policy_source not in POLICY_FILES:
            raise ValueError("policy_source must be the name of a real policy file")

    res = call_with_retry([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                          parser, max_retries=2, check=check)
    rec = res["record"]
    key = expected_rule(band, tenure, n_failed)
    rule_ok = bool(rec and key.lower() in rec.recommended_action.lower() and rec.policy_source == "retention_offers_policy.txt")
    return {"subscriber_id": sid, "facts": {"churn_probability": round(p_file, 4), "risk_band": band, "tenure_months": tenure,
            "failed_recharges_6m": n_failed, "segment": segment}, "status": res["status"], "attempts": res["attempts"],
            "brief": json.loads(rec.model_dump_json()) if rec else None, "expected_rule": key, "rule_ok": rule_ok}


def main():
    """Run the copilot for every subscriber in outputs/retention_priority.csv and write outputs/retention_briefs.jsonl."""
    mock_llm.reset()
    results = [build_brief(s) for s in _res()["priority"].index]
    with open("outputs/retention_briefs.jsonl", "w") as f:
        for x in results:
            f.write(json.dumps(x) + "\n")
    df = pd.DataFrame([{**x["facts"], "subscriber_id": x["subscriber_id"], "status": x["status"],
                        "action": x["brief"]["recommended_action"] if x["brief"] else None,
                        "source": x["brief"]["policy_source"] if x["brief"] else None,
                        "expected_rule": x["expected_rule"], "rule_ok": x["rule_ok"]} for x in results])
    print(df[["subscriber_id", "churn_probability", "risk_band", "tenure_months", "failed_recharges_6m",
              "expected_rule", "action", "rule_ok"]].to_string(index=False))
    print("\nvalid briefs:", (df.status == "valid").sum(), "of", len(df), "| all follow the rule:", bool(df.rule_ok.all()))
    print("per risk_band:", df.risk_band.value_counts().to_dict())
    print("per action:", df.action.value_counts().to_dict())


if __name__ == "__main__":
    main()
