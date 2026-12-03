# Tata Play Subscriber Retention & Support Copilot

## Overview

An end-to-end Subscriber Retention & Support Copilot built on synthetic Tata Play subscriber, recharge, support-ticket, and policy data:

- **Part A:** Data audit, cleaning, SQLite database creation, and analytical SQL queries.
- **Part B:** Leak-free churn prediction pipeline, cross-validation tuning, and cost-based threshold selection. *(In progress)*
- **Part C:** Subscriber segmentation, spend prediction, and ranked revenue-at-risk list. *(In progress)*
- **Part D:** Prompt-engineered ticket classification, Pydantic extraction, RAG policy assistant, and retention briefs. *(In progress)*

## Reproduce

> **Versions used:** `pandas==3.1.1`, `numpy==2.4.6` (with Python 3.11/3.12 recommended for the full project).

1. `python -m venv .venv`
2. `.venv\Scripts\activate` *(Windows)* or `source .venv/bin/activate` *(Mac/Linux)*
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python src/part_a.py`

## Part A

### 1. Raw Data Audit

**`data/raw/subscribers.csv` — shape `(2415, 17)`**

| Column | Dtype | Missing Count | Missing % |
| --- | --- | ---: | ---: |
| `subscriber_id` | `str` | 0 | 0.00% |
| `city` | `str` | 0 | 0.00% |
| `plan_id` | `str` | 0 | 0.00% |
| `tenure_months` | `int64` | 0 | 0.00% |
| `age` | `float64` | 99 | 4.10% |
| `payment_mode` | `str` | 116 | 4.80% |
| `auto_renew` | `str` | 0 | 0.00% |
| `add_on_count` | `int64` | 0 | 0.00% |
| `monthly_recharge_inr` | `int64` | 0 | 0.00% |
| `hours_watched_per_week` | `float64` | 0 | 0.00% |
| `hd_hours_per_week` | `float64` | 0 | 0.00% |
| `sports_hours_per_week` | `float64` | 0 | 0.00% |
| `channels_watched` | `int64` | 0 | 0.00% |
| `support_calls_90d` | `int64` | 0 | 0.00% |
| `closure_request_logged` | `str` | 0 | 0.00% |
| `next_cycle_recharge_inr` | `float64` | 516 | 21.37% |
| `churned` | `int64` | 0 | 0.00% |

**`data/raw/recharges.csv` — shape `(13055, 6)`**

| Column | Dtype | Missing Count | Missing % |
| --- | --- | ---: | ---: |
| `recharge_id` | `str` | 0 | 0.00% |
| `subscriber_id` | `str` | 0 | 0.00% |
| `recharge_date` | `str` | 0 | 0.00% |
| `amount_inr` | `str` | 0 | 0.00% |
| `status` | `str` | 0 | 0.00% |
| `channel` | `str` | 0 | 0.00% |

**Audit Summary Figures**

- **Subscribers:** 2,415 rows | 15 exact duplicate rows | 2,400 distinct `subscriber_id` | 99 blank `age` | 6 `age` values outside 10–100 | 116 blank `payment_mode` | 22 distinct raw `city` spellings | 6 distinct raw `auto_renew` spellings | 516 blank `next_cycle_recharge_inr`
- **Recharges:** 13,055 rows | 60 exact duplicate rows | 12,995 distinct `recharge_id` | 366 non-numeric `amount_inr` values | 6 distinct raw `status` spellings | 10 orphan rows (`subscriber_id` not in `subscribers.csv`)

### 2. Cleaning Rules & Results

| Table | Rule | Values / Rows Changed |
| --- | --- | ---: |
| `subscribers` | Remove exact duplicate rows (`2,400` remain) | 15 rows removed |
| `subscribers` | Trim, lowercase, map city aliases (`Bangalore`→`Bengaluru`, `Bombay`→`Mumbai`, `Madras`→`Chennai`, `Calcutta`→`Kolkata`, `New Delhi`→`Delhi`, `Hyd`→`Hyderabad`), title-case | 892 values changed |
| `subscribers` | Trim, lowercase, map `auto_renew` (`yes`/`y`→`Yes`, `no`/`n`→`No`) | 695 values changed |
| `subscribers` | Convert impossible `age` values outside `10–100` to missing (`Int64`) | 6 values set to missing |
| `recharges` | Remove exact duplicate rows | 60 rows removed |
| `recharges` | Remove orphan rows whose `subscriber_id` is absent from `subscribers` (`12,985` remain) | 10 rows removed |
| `recharges` | Trim and lowercase `status` (`success` / `failed` / `pending`) | 5,099 values changed |
| `recharges` | Parse `amount_inr` to numeric; rebuild non-numeric values (e.g. `INR 498`) from subscriber's `monthly_recharge_inr` | 364 amounts rebuilt |
| `recharges` | Parse `recharge_date` as date (`YYYY-MM-DD`) | 12,985 dates parsed |

**No Imputation Statement:** Missing values (`104` `age`, `114` `payment_mode`, and blank `next_cycle_recharge_inr`) were intentionally left unfilled in Part A. Imputation belongs inside the Part B modelling pipeline **after** the train/test split so that no test row can leak statistics into training.

**Cleaned Summary Counts**

- **Subscribers (`2,400` rows):**
  - Cities: `Mumbai` 524, `Delhi` 436, `Chennai` 391, `Bengaluru` 386, `Hyderabad` 262, `Pune` 245, `Kolkata` 156
  - `auto_renew`: `No` 1,355, `Yes` 1,045
  - Remaining missing: `age` 104, `payment_mode` 114
  - Churned: 514 (`21.42%`)
- **Recharges (`12,985` rows):**
  - `status`: `success` 11,442, `failed` 1,422, `pending` 121
  - Total successful recharge amount: **INR 6,457,573**

### 3. SQLite & Query Results (`sql/queries.sql` on `data/tataplay.db`)

**Q1 — Revenue by Plan (successful recharges)**

| `plan_name` | `revenue` (INR) | `avg_amount` (INR) | `subscribers` |
| --- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

*Pandas cross-check confirmation (`Premium` row):* `revenue = 1471199.0`, `avg = 860.35`, `subs = 339` (all 6 rows match SQL Q1 exactly).

**Q2 — Subscribers Who Never Successfully Recharged**

- **Result:** **76** subscribers total, of whom **68** have `tenure_months = 0` (sample first 5: `TP01847` (`0`), `TP01369` (`0`), `TP00878` (`1`), `TP00430` (`0`), `TP00073` (`0`)).
- **Why `INNER JOIN` fails here:** An `INNER JOIN` keeps only subscribers that have at least one matching successful recharge, so the 76 subscribers with none disappear silently without raising an error or producing a `NULL` row. The query result would look complete while hiding mostly brand-new accounts (68 have tenure 0) that never paid.

**Q3 — Subscriber Spend Ranking Within Each City**

*Count of subscribers with `RANK() = 1` vs `ROW_NUMBER() = 1` per city:*

| `city` | Subscribers with `RANK() = 1` | Subscribers with `ROW_NUMBER() = 1` |
| --- | ---: | ---: |
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

*Kolkata first four rows:*

| `subscriber_id` | `city` | `total` | `rnk` (`RANK`) | `drnk` (`DENSE_RANK`) | `rn` (`ROW_NUMBER`) |
| --- | --- | ---: | ---: | ---: | ---: |
| TP00074 | Kolkata | 6,876 | 1 | 1 | 1 |
| TP00917 | Kolkata | 6,876 | 1 | 1 | 2 |
| TP00143 | Kolkata | 6,582 | 3 | 2 | 3 |
| TP01355 | Kolkata | 6,582 | 3 | 2 | 4 |

- **Function choice:** I would use `ROW_NUMBER()` for the top spender per city because it guarantees exactly one row per city, whereas `RANK()` and `DENSE_RANK()` assign rank `1` to all tied subscribers and return multiple "top" spenders in cities like Bengaluru and Chennai.

**Q4 — Running Total for `TP00010` (5 rows)**

| `recharge_id` | `recharge_date` | `amount_inr` | `running_total` |
| --- | --- | ---: | ---: |
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

## Part B

Selected model: random forest. It has the lower validation cost (INR 53,100 vs 56,400). Your justification must use validation cost, not test cost. On the test set, logistic regression was cheaper (INR 51,000 vs 54,900), but you must not switch to it for that reason. That would be choosing on the test set. State that openly.

Accuracy vs explainability: Logistic regression is nearly as good (validation cost is only 6% higher) and its coefficients are easy to explain to the retention desk. The random forest wins on the validation cost, the stated selection rule, so it is the pick. Say that you accept it is harder to explain and rely on feature importances to compensate.

More consistent model: Logistic regression (std 0.035 vs 0.061). A model that varies less across folds is more likely to perform the same on new data.

Business readings:
support_calls_90d (+1.075 coefficient, RF importance 0.196): more calls to the support desk means higher churn risk.
tenure_months (−0.511): longer-tenured subscribers are less likely to leave.
n_failed_6m (+0.211): more failed recharges means higher risk.

Top five RF features: support_calls_90d 0.196, recency_days 0.091, tenure_months 0.082, n_success_6m 0.079, hd_hours_per_week 0.067.

Leakage sentence (two sentences): The 0.983 / 0.961 model uses closure_request_logged, which is recorded while a subscriber is leaving, and next_cycle_recharge_inr, which is blank for churners and known only after the next cycle. At prediction time neither exists, so the model would be reading the answer rather than predicting it.

## Part C

*To be completed.*

## Part D

*To be completed.*

## Limitations and Next Steps

*To be completed after Parts B–D.*