import os
import re
import sqlite3

import numpy as np
import pandas as pd

RAW, CLEAN = "data/raw", "data/clean"
DB = "data/tataplay.db"

os.makedirs(CLEAN, exist_ok=True)

subs = pd.read_csv(f"{RAW}/subscribers.csv")
rech = pd.read_csv(f"{RAW}/recharges.csv")
plans = pd.read_csv(f"{RAW}/plans.csv")


def audit(df, name):
    print(f"\n=== {name}: shape {df.shape} ===")
    print(df.dtypes)
    miss = df.isna().sum()
    print(pd.DataFrame({"missing": miss, "pct": (miss / len(df) * 100).round(2)}))


audit(subs, "subscribers")
audit(rech, "recharges")

amt_num_raw = pd.to_numeric(rech["amount_inr"], errors="coerce")

print("\n--- audit figures ---")
print("subs rows", len(subs), "| exact dups", subs.duplicated().sum(),
      "| distinct ids", subs.subscriber_id.nunique())
print("blank age", subs.age.isna().sum(),
      "| age outside 10-100", ((subs.age < 10) | (subs.age > 100)).sum())
print("blank payment_mode", subs.payment_mode.isna().sum(),
      "| raw cities", subs.city.nunique(),
      "| raw auto_renew", subs.auto_renew.nunique(),
      "| blank next_cycle", subs.next_cycle_recharge_inr.isna().sum())
print("rech rows", len(rech), "| exact dups", rech.duplicated().sum(),
      "| distinct ids", rech.recharge_id.nunique())
print("non-numeric amount", (amt_num_raw.isna() & rech.amount_inr.notna()).sum(),
      "| raw status", rech.status.nunique(),
      "| orphan subscriber_id", (~rech.subscriber_id.isin(subs.subscriber_id)).sum())


# clean subscribers

s = subs.drop_duplicates().copy()
print("\nsubscribers dups removed:", len(subs) - len(s))

city_map = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad",
}
c = s.city.str.strip().str.lower()
new_city = c.replace(city_map).str.title()
print("city values changed:", (new_city != s.city).sum())
s["city"] = new_city

new_auto = s.auto_renew.str.strip().str.lower().map(
    {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
)
print("auto_renew values changed:", (new_auto != s.auto_renew).sum())
s["auto_renew"] = new_auto

bad_age = s.age.notna() & ~s.age.between(10, 100)
print("ages set to missing:", bad_age.sum())
s.loc[bad_age, "age"] = np.nan
s["age"] = s["age"].astype("Int64")

print(s.city.value_counts())
print(s.auto_renew.value_counts())
print("missing age", s.age.isna().sum(),
      "| missing payment_mode", s.payment_mode.isna().sum(),
      "| churned", s.churned.sum(), f"({s.churned.mean()*100:.2f}%)")


# clean recharges

r = rech.drop_duplicates()
print("\nrecharge dups removed:", len(rech) - len(r))

n0 = len(r)
r = r[r.subscriber_id.isin(s.subscriber_id)].copy()
print("orphan rows removed:", n0 - len(r), "| rows left:", len(r))

status_new = r.status.str.strip().str.lower()
print("status values lowercased:", (status_new != r.status).sum())
r["status"] = status_new

# fall back to the subscriber's usual monthly amount where amount_inr is junk
num = pd.to_numeric(r.amount_inr, errors="coerce")
bad = num.isna()
r["amount_inr"] = num
r.loc[bad, "amount_inr"] = r.loc[bad, "subscriber_id"].map(
    s.set_index("subscriber_id")["monthly_recharge_inr"]
)
print("amounts rebuilt:", bad.sum())

r["recharge_date"] = pd.to_datetime(r["recharge_date"])
print(r.status.value_counts())
print("total successful INR:", r.loc[r.status == "success", "amount_inr"].sum())


# save

s.to_csv(f"{CLEAN}/subscribers.csv", index=False)
r.to_csv(f"{CLEAN}/recharges.csv", index=False)
plans.to_csv(f"{CLEAN}/plans.csv", index=False)

if os.path.exists(DB):
    os.remove(DB)
con = sqlite3.connect(DB)
s.to_sql("subscribers", con, index=False)

r_db = r.copy()
r_db["recharge_date"] = r_db.recharge_date.dt.strftime("%Y-%m-%d")
r_db.to_sql("recharges", con, index=False)
plans.to_sql("plans", con, index=False)


# run sql/queries.sql

text = open("sql/queries.sql").read()
chunks = [c for c in re.split(r"(?m)^(?=-- Q\d)", text) if c.strip()]

results = {}
for ch in chunks:
    name = ch.split()[1]
    results[name] = pd.read_sql_query(ch, con)
    print(f"\n##### {name}")
    print(results[name].head(12).to_string(index=False))

print("\nQ2 rows:", len(results["Q2"]),
      "| tenure 0:", (results["Q2"].tenure_months == 0).sum())

q3 = results["Q3"]
print("rank-1 per city:\n", q3[q3.rnk == 1].groupby("city").size())
print("row_number=1 per city:\n", q3[q3.rn == 1].groupby("city").size())
print("Kolkata top 4:\n", q3[q3.city == "Kolkata"].head(4).to_string(index=False))
print("Q4 final running total:", results["Q4"].running_total.iloc[-1],
      "| rows:", len(results["Q4"]))


# cross-check Q1 in pandas

merged = (
    r[r.status == "success"]
    .merge(s[["subscriber_id", "plan_id"]], on="subscriber_id")
    .merge(plans, on="plan_id")
)
check = (
    merged.groupby("plan_name")
    .agg(revenue=("amount_inr", "sum"),
         avg=("amount_inr", "mean"),
         subs=("subscriber_id", "nunique"))
    .sort_values("revenue", ascending=False)
)
print("\npandas Q1 check:\n", check.round(2))

con.close()