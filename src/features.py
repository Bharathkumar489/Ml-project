"""features.py -- shared feature building, imported by Part B training and by copilot.py."""
import pandas as pd

SNAP = pd.Timestamp("2026-03-31")
NUM = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
       "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
       "n_success_6m", "n_failed_6m", "recency_days"]
CAT = ["city", "plan_id", "payment_mode", "auto_renew"]
FEAT = NUM + CAT


def build_features(subs, rech):
    """Add n_success_6m, n_failed_6m and recency_days (as of 2026-03-31) to a subscribers frame.

    subs: DataFrame with subscriber_id. rech: recharges with subscriber_id, recharge_date, status.
    Subscribers with no recharge rows get 0 counts and a missing recency_days.
    """
    rech = rech.copy()
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
    succ = rech[rech.status == "success"]
    fail = rech[rech.status == "failed"]
    feat = pd.DataFrame({"subscriber_id": subs.subscriber_id.values})
    feat["n_success_6m"] = feat.subscriber_id.map(succ.groupby("subscriber_id").size()).fillna(0).astype(int)
    feat["n_failed_6m"] = feat.subscriber_id.map(fail.groupby("subscriber_id").size()).fillna(0).astype(int)
    last = succ.groupby("subscriber_id").recharge_date.max()
    feat["recency_days"] = feat.subscriber_id.map((SNAP - last).dt.days)
    return subs.merge(feat, on="subscriber_id")
