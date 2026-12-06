# Tata Play Subscriber Retention & Support Copilot

## Overview

This project is an end-to-end Subscriber Retention & Support Copilot built on synthetic Tata Play data — fictional subscribers, recharges, support tickets and policy files, with all amounts in INR. Everything lives in one repository, split into four connected parts:

- **Part A:** I audit and clean the raw exports, load them into SQLite, and answer four SQL questions.
- **Part B:** Churn prediction — done carefully to avoid leakage, tuned with cross-validation, with an alert threshold picked by cost, and one honest evaluation on the test set at the very end.
- **Part C:** K-means segments, a Ridge/Lasso spend model, and a revenue-at-risk priority list.
- **Part D:** The copilot itself — a reliable chat client, prompt-engineered ticket classification, validated extraction, a retrieval-augmented policy assistant, and retention briefs, all running on the offline `mock_llm.py` we were given.

`generate_data.py` and `mock_llm.py` are the two supplied files, committed unmodified.

## Reproduce

I used Python 3.11/3.12 with `pandas==3.1.1`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `pydantic==2.14.4`, `langchain-core==1.8.4`, `chromadb==1.5.9`, `sentence-transformers==6.3.0`.

Run everything from the repository root, in this order:

1. `python -m venv .venv`
2. `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (Mac/Linux)
3. `pip install -r requirements.txt`
4. `python generate_data.py` — the last line should read `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`
5. `python src/part_a.py`
6. `python src/part_b.py`
7. `python src/part_c.py`
8. `python part_d_task1.py`
9. `python part_d_task2.py`
10. `python part_d_task3.py`
11. `python part_d_task4.py`
12. `python copilot.py`

Step 4 produces `data/raw/` and `data/policies/`. The first run of `part_d_task4.py` downloads the embedding model (about 90 MB, one time only).

**Live endpoint (optional).** `llm_client.py` uses the offline mock by default. Setting `LLM_MODE=live` makes the same function call a real endpoint with `requests.post` instead; the key is read from the `OPENROUTER_API_KEY` environment variable, and the URL can be overridden with `LLM_URL`. No key is stored in code, and `.env` is git-ignored. I never made a live call anywhere in this project.

## Part A

### 1. Raw data audit

**`subscribers.csv`: shape (2415, 17)**

| Column | Dtype | Missing | Missing % |
| --- | --- | ---: | ---: |
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

**`recharges.csv`: shape (13055, 6)**

| Column | Dtype | Missing | Missing % |
| --- | --- | ---: | ---: |
| recharge_id | str | 0 | 0.00 |
| subscriber_id | str | 0 | 0.00 |
| recharge_date | str | 0 | 0.00 |
| amount_inr | str | 0 | 0.00 |
| status | str | 0 | 0.00 |
| channel | str | 0 | 0.00 |

**What the audit turned up**

- Subscribers: 2,415 rows, of which 15 were exact duplicates — 2,400 distinct `subscriber_id`s underneath. 99 ages were blank and another 6 sat outside the 10–100 range. 116 payment modes were missing. `city` was spelled 22 different ways and `auto_renew` 6 different ways, and 516 next-cycle recharge amounts were blank.
- Recharges: 13,055 rows, 60 exact duplicates, 12,995 distinct `recharge_id`s. 366 amounts weren't plain numbers. `status` had 6 spellings. And 10 rows pointed at subscribers that don't exist in `subscribers.csv` at all.

### 2. Cleaning rules and how much each changed

| Table | Rule | Changed |
| --- | --- | ---: |
| subscribers | Remove exact duplicate rows (2,400 remain) | 15 rows |
| subscribers | Trim, ignore case, map Bangalore to Bengaluru, Bombay to Mumbai, Madras to Chennai, Calcutta to Kolkata, New Delhi to Delhi, Hyd to Hyderabad (seven cities remain) | 892 values |
| subscribers | Map `auto_renew` spellings to Yes / No | 695 values |
| subscribers | Turn `age` outside 10 to 100 into missing | 6 values |
| recharges | Remove exact duplicate rows | 60 rows |
| recharges | Remove rows whose subscriber does not exist (12,985 remain) | 10 rows |
| recharges | Lower-case `status` | 5,099 values |
| recharges | Convert `amount_inr` to numbers; rebuild text such as `INR 498` from the subscriber's `monthly_recharge_inr` | 364 amounts |
| recharges | Parse `recharge_date` as a date | 12,985 dates |
| plans | Copied unchanged | 0 |

**I deliberately did not impute anything in Part A.** No missing value was filled — the 104 missing `age`, 114 missing `payment_mode` and the blank `next_cycle_recharge_inr` all stay missing. Imputation belongs inside the Part B pipeline, after the split, so that no test row can quietly influence it.

**Cleaned counts**

- Subscribers (2,400): Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156; auto_renew No 1,355 / Yes 1,045; missing age 104, missing payment_mode 114; 514 churned (21.42%).
- Recharges (12,985): success 11,442, failed 1,422, pending 121; total successful recharge amount INR 6,457,573.

Clean tables: `data/clean/subscribers.csv`, `data/clean/recharges.csv`, `data/clean/plans.csv`. Database: `data/tataplay.db` (tables `subscribers`, `recharges`, `plans`). Queries: `sql/queries.sql`, run from `src/part_a.py`.

### 3. Query results (successful recharges only)

**Q1: revenue by plan**

| plan_name | revenue (INR) | avg_amount (INR) | subscribers |
| --- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

I double-checked the Premium row in pandas with a `groupby`: revenue 1,471,199, mean 860.35, 339 distinct subscribers. All six rows match the SQL.

**Q2: subscribers who never successfully recharged.** There are 76 of them, and 68 have `tenure_months = 0` — mostly brand-new accounts. The `status = 'success'` condition has to sit in the `ON` clause of the LEFT JOIN; if you put it in `WHERE`, the join quietly turns back into an inner join. An INNER JOIN only keeps subscribers with at least one matching successful recharge, so those 76 simply disappear — no error, no NULL row, nothing to tip you off. The result would look perfectly complete while hiding exactly the accounts you'd want to know about.

**Q3: ranking within a city**

| city | RANK() = 1 | ROW_NUMBER() = 1 |
| --- | ---: | ---: |
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

Kolkata, first four rows:

| subscriber_id | total | RANK | DENSE_RANK | ROW_NUMBER |
| --- | ---: | ---: | ---: | ---: |
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "top spender per city" I'd use `ROW_NUMBER()`, because it returns exactly one row per city. `RANK()` and `DENSE_RANK()` hand every tied subscriber rank 1, so you'd end up listing several "top" spenders — 10 of them in Bengaluru, for instance.

**Q4: running total for TP00010 (5 rows, ends at 2,490)**

| recharge_id | recharge_date | amount_inr | running_total |
| --- | --- | ---: | ---: |
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

## Part B

Code: `src/part_b.py` (uses the shared `features.py`). Outputs: `outputs/churn_model.joblib`, `outputs/test_scores.csv`, `outputs/threshold.json`.

### 1. Framing

| Question | Answer |
| --- | --- |
| Decision the prediction drives | Which subscribers get a retention offer before April 2026 |
| Who acts and what changes | The retention desk calls or offers deals to flagged subscribers instead of treating everyone alike |
| Target column | `churned` |
| Target type | Category (binary: 1 = cancelled in April 2026, 0 = stayed) |
| Cost of a wrong prediction | Missed churner: INR 1,200 (lost revenue). Needless offer: INR 300 |

Class balance: 514 of 2,400 churned (21.42%).

### 2. Modelling table, split and leakage

Recharge features are computed as of 2026-03-31: `n_success_6m`, `n_failed_6m` (0 when a subscriber has no recharge rows) and `recency_days` (missing for the 76 subscribers with no successful recharge). That's 12 numeric and 4 categorical features, as specified.

**Split** (`train_test_split`, `random_state=42`, stratified): 20% test first, then 25% of what's left as validation.

| Set | Rows | Churners |
| --- | ---: | ---: |
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

The training set fits the preprocessing and the models, the validation set picks the models, hyperparameters and the alert threshold, and the test set is touched once, at the very end, for the final estimate.

**Leakage.** `closure_request_logged` (recorded while a subscriber is on their way out) and `next_cycle_recharge_inr` (known only after the next cycle, and blank for churners) don't exist at prediction time, so I kept them out of every model. To convince myself this mattered, I ran a quick experiment (RandomForest, 100 trees, validation set):

| Features | Accuracy | Churn F1 |
| --- | ---: | ---: |
| With the two leaky columns | 0.983 | 0.961 |
| Without | 0.823 | 0.514 |

That 0.983 / 0.961 model is just reading the answer — those columns are produced by the churn itself. In production, where they aren't available yet, it would collapse back to the honest score or worse.

### 3. Preprocessing (fit on training rows only)

One `ColumnTransformer`: numeric = median imputer then `StandardScaler`; categorical = most-frequent imputer then `OneHotEncoder(handle_unknown="ignore")`. Every model sits inside a `Pipeline` that contains it.

- Output columns: 31.
- Median age learned by the imputer: 38.0.
- Scaler mean of `tenure_months`: 22.65 on the training rows versus 22.46 on the full data. They differ because the scaler only ever sees the 1,440 training rows, while the full-data mean also includes validation and test rows.
- Missing values after the transform: 0 (I checked this in code).

### 4. Baseline, simple models and overfitting (validation set)

| Model | Accuracy | Precision | Recall | Churn F1 | Train accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority class ("stays") | 0.785 | 0 | 0 | 0 | |
| Logistic regression | 0.833 | 0.646 | 0.495 | 0.560 | |
| Decision tree (unrestricted) | | | | 0.459 | 1.000 |
| Random forest (default) | | | | 0.514 | 1.000 |

**Decision-tree depth sweep**

| max_depth | Train accuracy | Validation F1 |
| ---: | ---: | ---: |
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Validation F1 peaks at depth 6 (0.545). The widening gap tells the story: training accuracy keeps climbing while validation F1 falls — the tree is memorising training rows. A greedy tree just keeps splitting on whatever gives the best local gain until its leaves are pure, so it ends up fitting noise that doesn't generalise.

### 5. Cross-validated tuning (5-fold stratified, `scoring="f1"`, training rows only)

| Model | Combinations | Fits | Best parameters | Mean CV F1 | Std |
| --- | ---: | ---: | --- | ---: | ---: |
| Logistic regression | 5 | 25 | C = 100 | 0.507 | 0.035 |
| Random forest | 45 | 225 | max_depth 8, max_features 5, n_estimators 100 | 0.439 | 0.061 |

Mean CV F1 for logistic regression by C: 0.01 gives 0.415, 0.1 gives 0.500, 1 gives 0.503, 10 gives 0.505, 100 gives 0.507 — every C of 0.1 or above lands within 0.01 of the best, so the choice barely matters. Logistic regression is also the steadier model (std 0.035 versus 0.061). That steadiness matters more than it looks: a model whose score barely moves between folds is more likely to behave the same way on new data.

### 6. Alert threshold by cost, then one test evaluation

Cost of a threshold = 1,200 × missed churners + 300 × needless offers. I swept thresholds from 0.10 to 0.90 in steps of 0.05 on the **validation** set:

| Model | Cheapest threshold | Validation cost (INR) |
| --- | ---: | ---: |
| Random forest | 0.30 | 53,100 |
| Logistic regression | 0.20 | 56,400 |

Only after that did I apply each model, with its own validation-chosen threshold, to the test set:

| Model | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) | % of no-action |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random forest @ 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 | 44% |
| Logistic regression @ 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 | 41% |

For reference, on the same test set: doing nothing costs INR 123,600 (1,200 × 103 churners), and offering everybody costs INR 113,100.

**I selected the random forest — on validation cost (INR 53,100 vs 56,400), not on the test result.** As it happens, logistic regression came out cheaper on the test set (INR 51,000 vs 54,900), but switching after seeing that would mean choosing on the test set, so I didn't. The validation gap is small (about 6%), and logistic regression is easier to explain to the retention desk through its coefficients, so this is a genuine trade-off. I accept the forest's lower explainability and offer its feature importances as a partial substitute. On the test set, the selected model clears all three bars: cost INR 54,900 (44% of no-action, bar 60%), recall 0.718 (bar 0.55), F1 0.607 (bar 0.50).

### 7. Explain, persist and score

**Top five random-forest features** (`feature_importances_`): `support_calls_90d` 0.196, `recency_days` 0.091, `tenure_months` 0.082, `n_success_6m` 0.079, `hd_hours_per_week` 0.067.

**Logistic-regression coefficients (standardised features)**

| Feature | Coefficient | Business reading |
| --- | ---: | --- |
| support_calls_90d | +1.075 | More calls to the support desk means higher churn risk |
| tenure_months | -0.511 | Longer-tenured subscribers are less likely to leave |
| n_failed_6m | +0.211 | More failed recharges means higher risk |

- The selected pipeline was saved with `joblib.dump` to `outputs/churn_model.joblib`, reloaded with `joblib.load`, and it reproduces the original test probabilities exactly (and the same labels at the threshold).
- `outputs/test_scores.csv` has 480 rows with columns `subscriber_id`, `churn_probability`, `churned`.
- **Order of use, and why nothing leaked.** (1) Split into train / validation / test. (2) Fit the imputers, scaler and encoder on the training rows only. (3) Fit models and run both grid searches with cross-validation inside the training rows. (4) Choose the threshold and the model on the validation set. (5) Evaluate once on the test set. No imputer, scaler, encoder or threshold search ever saw a test row.

## Part C

Code: `src/part_c.py`. Outputs: `outputs/segments.csv` (2,400 rows), `outputs/retention_priority.csv` (15 rows).

### 1. K-means (3 standardised columns: tenure, weekly hours, monthly recharge; all 2,400 subscribers)

| K | Inertia | Silhouette |
| ---: | ---: | ---: |
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

Inertia is the sum of squared distances to the nearest centroid, so adding clusters can only shrink it — K=8 will always beat K=2 on that metric, which makes it useless for choosing K. K=2 wins on silhouette because two big, well-separated groups score well on separation, even though they merge groups the business would treat very differently. So neither number picks K on its own.

**I settled on K = 4.** The elbow flattens from about K=4 onward, the silhouettes for K=3, 4 and 5 are essentially tied (0.346, 0.340, 0.343), and K=4 gives me a Premium group, an At-Risk group and two ordinary groups — each with a distinct action attached. K=7 has a slightly higher silhouette (0.364), but it's outside the allowed choices {3, 4, 5} and would be harder to act on anyway.

### 2. Segment profile (K=4)

Churn was used only to describe the segments, never to build them. The cluster numbers are just labels and carry no order.

| Cluster | Name | Size | Mean tenure | Mean weekly hours | Mean monthly recharge (INR) | Churn rate | Recommended action |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | Light Value Viewers | 593 | 23.58 | 7.08 | 301.33 | 22% | Low-cost engagement: regional content and plan-fit advice |
| 1 | Engaged Regulars | 543 | 34.16 | 22.24 | 559.73 | 13% | Cross-sell add-on packs and encourage auto-renew |
| 2 | **Premium** (highest recharge) | 480 | 34.20 | 33.64 | 942.32 | 11% | Protect with loyalty perks and priority support; offer HD or sports upgrades |
| 3 | **At-Risk** (highest churn) | 784 | 6.32 | 14.85 | 513.51 | 33% | Proactive retention outreach; auto-renew setup and early offers |

**A new subscriber, worked out by hand** (tenure 4 months, 15 hours per week, monthly recharge INR 520): scaled with the fitted scaler, then Euclidean distance to each centroid:

| Segment | Distance |
| --- | ---: |
| Light Value Viewers | 1.708 |
| Engaged Regulars | 2.094 |
| Premium | 3.117 |
| At-Risk | 0.153 |

The nearest centroid is At-Risk, and `kmeans.predict` agrees.

### 3. Collinearity and the spend model

Correlation pairs above 0.9 in absolute value: hours to HD 0.979, hours to sports 0.947, hours to channels 0.938, HD to sports 0.927, HD to channels 0.921. Sports to channels (0.891) just misses the line.

**Spend model** (subscribers with `churned = 0`; target `next_cycle_recharge_inr`; 1,508 train / 378 test; StandardScaler then model; alpha by `GridSearchCV(cv=5, scoring="r2")` over the ten given values):

| Model | Best alpha | CV R2 | Test R2 | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| LinearRegression | none | 0.9941 | 0.9930 | 20.2 | 24.7 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.2 | 24.7 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.1 | 24.6 |

All three score the same, so regularisation doesn't help accuracy here — its value is stability and feature selection, which is what the next two checks show.

**Lasso zeros.** Lasso sets exactly three coefficients to zero: `tenure_months`, `hours_watched_per_week` and `channels_watched`. That's the L1 penalty doing its job: zeroing a coefficient is rewarded, and when features are near-duplicates (r above 0.9) the others carry almost the same information. Dropping a redundant one costs almost nothing in accuracy but lowers the penalty — so that's the one that goes.

**Stability experiment.** Five random 80% subsamples of the training rows (`random_state` 0 to 4); coefficient of `hours_watched_per_week` on standardised data:

| Model | Five coefficients | Std (ddof=0, used) | Std (ddof=1) |
| --- | --- | ---: | ---: |
| StandardScaler + LinearRegression | -5.73, -1.71, -4.84, -7.74, -4.73 | 1.95 | 2.17 |
| StandardScaler + Ridge(alpha=30) | 13.26, 15.55, 13.58, 13.02, 13.79 | 0.90 | 1.00 |

The plain linear coefficient doesn't just wobble — it swings wildly between subsamples, while Ridge's barely moves. The lesson: with correlated features, don't trust or read individual coefficients one by one, even when the predictions stay accurate.

### 4. Revenue at risk (480 test subscribers)

`revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`, where the prediction comes from the best Ridge pipeline for every test subscriber. Top 15 (`outputs/retention_priority.csv`):

| subscriber_id | churn_probability | predicted_next_recharge_inr | revenue_at_risk_inr | segment_name | churned |
| --- | ---: | ---: | ---: | --- | ---: |
| TP00798 | 0.8176 | 973.55 | 795.99 | Premium | 1 |
| TP02346 | 0.7270 | 1012.06 | 735.79 | Premium | 1 |
| TP02228 | 0.5828 | 1194.10 | 695.89 | Premium | 1 |
| TP00923 | 0.5319 | 1298.76 | 690.81 | Premium | 1 |
| TP00986 | 0.7046 | 908.66 | 640.20 | At-Risk | 1 |
| TP00453 | 0.5758 | 1037.07 | 597.15 | At-Risk | 1 |
| TP00061 | 0.6887 | 866.39 | 596.67 | At-Risk | 1 |
| TP01620 | 0.6533 | 893.39 | 583.63 | At-Risk | 1 |
| TP00188 | 0.6572 | 784.09 | 515.33 | Engaged Regulars | 1 |
| TP02317 | 0.4429 | 1116.04 | 494.27 | Premium | 1 |
| TP01548 | 0.3662 | 1320.75 | 483.72 | Premium | 0 |
| TP01015 | 0.4021 | 1195.13 | 480.61 | Premium | 0 |
| TP00834 | 0.6513 | 726.82 | 473.37 | At-Risk | 1 |
| TP00447 | 0.4435 | 1059.25 | 469.76 | At-Risk | 0 |
| TP02113 | 0.7454 | 621.59 | 463.34 | Engaged Regulars | 1 |

The revenue at risk across these 15 sums to INR 8,716.53, and 12 of the 15 actually churned (base rate 21%, bar: at least 9). One honest caveat: this list is built from test-set subscribers whose outcome is already known, so it illustrates the method — it isn't a forward-looking evaluation.

## Part D: Support Copilot

Every language-model call goes through the supplied offline `mock_llm.py` — no key, no network. Files: `llm_client.py`, `structured.py`, `rag.py`, `features.py`, `copilot.py`, and the task scripts `part_d_task1.py` to `part_d_task4.py`. `features.py` holds the feature-building function shared by Part B and `copilot.py`.

### Task 1: Reliable chat client (`llm_client.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)` builds the `Authorization: Bearer ...` and `Content-Type` headers and the payload (model `openai/gpt-4o-mini`), and calls `mock_llm.post(mock_llm.URL, ...)`. It returns the text only on status 200. It retries on 429 only, at most 3 times, waiting `BASE_DELAY * 2**n` seconds before retry n (`BASE_DELAY = 0.05`). On 400, 401 and 404 it raises `LLMError` without retrying, and it logs a warning when `finish_reason` is `length`. Every function has a docstring. Live mode (`LLM_MODE=live`) is described in the Reproduce section.

| Demonstration (mock reset before each) | Result |
| --- | --- |
| (a) No Authorization header | 401 |
| (a) Wrong URL | 404 |
| (a) Through `call_llm`: empty key, wrong URL, empty messages | `LLMError` for 401, 404 and 400, each after 1 post (no retry) |
| (b) `max_tokens=3` | text "I am", `finish_reason` = `length` |
| (c) "What is my name?" alone | "I do not know your name." |
| (c) Earlier turn "My name is Asha." plus an assistant reply, then the question | "Your name is Asha." |
| (d) 30 simple calls after a reset | 3 rate-limited responses recovered, 33 calls to `post` in total |

The model has no memory of its own — it only knows what's in the `messages` list of the current request.

### Task 2: Prompt design and few-shot classification

The chain is `ChatPromptTemplate.from_messages(...) | run_llm | StrOutputParser()`. I ran all 146 readable tickets (dropping the four `...` tickets), with `mock_llm.reset()` before each run.

| Prompt | Valid labels | Correct | Accuracy | Rate limits recovered |
| --- | --- | --- | --- | --- |
| Weak | ‹0 / 146› | ‹n/a› | ‹n/a› | ‹18› |
| Strong zero-shot | ‹146 / 146› | ‹123› | ‹84.25%› | ‹18› |
| Few-shot (13 examples) | ‹146 / 146› | ‹142› | ‹97.26%› | ‹18› |

Output file: `outputs/ticket_classification.csv`.

**The four tickets few-shot still gets wrong:**

| Ticket | True | Predicted |
| --- | --- | --- |
| ‹id› | ‹label› | ‹label› |
| ‹id› | ‹label› | ‹label› |
| ‹id› | ‹label› | ‹label› |
| ‹id› | ‹label› | ‹label› |

What they have in common: each one mentions two intents — say, a cancellation request that also complains about the picture — and the mock's keyword scoring lets the second topic win. The fix would be to add few-shot examples of mixed tickets labelled by the main intent, plus a rule like "label the first thing the customer asks for".

**On chain-of-thought:** it earns its extra token cost when a task needs several reasoning steps — arithmetic, conflicting rules, that kind of thing. Here the task is a one-step label lookup that the few-shot examples already solve, so it would just add cost for nothing.

### Task 3: Validated structured extraction (`TicketRecord`)

`TicketRecord` has `subscriber_id` (optional string), `category` (billing, signal, plan_change, cancellation, other), `urgency` (integer, 1 to 5) and `wants_refund` (boolean).

| Hand-made input | What Pydantic did |
| --- | --- |
| urgency `"3"` (string) | Accepted and converted to the integer 3 |
| urgency = 9 | `ValidationError`, field `urgency`, error type ‹less_than_equal› |
| category = `"refund"` | `ValidationError`, field `category`, error type ‹literal_error› |

The chain is the prompt (a system message starting with `TICKET EXTRACTOR` plus `parser.get_format_instructions()` inserted with `partial`; the human message is the ticket text only), then `run_llm`, then `PydanticOutputParser`. I processed all 150 tickets in file order after `mock_llm.reset()`. When a parse fails, the bad reply is appended as an assistant message, followed by a user message starting `VALIDATION ERROR:` with the error text, for up to 2 retries. A ticket that still fails is recorded as `manual_review` and the run carries on.

| Outcome | Count |
| --- | ---: |
| Valid on the first attempt | ‹118› |
| Valid after one retry | ‹28› |
| `manual_review` | ‹4› |

Breaking down the ‹32› first-attempt failures: ‹16› weren't valid JSON at all (‹12› chatty prose, ‹4› unreadable tickets) and ‹16› were valid JSON that broke the schema (‹6› with urgency 7, ‹10› with a category outside the list). Rate-limited responses recovered: ‹23›. Among the ‹146› valid records, ‹31› have `wants_refund` true and ‹75› have a null `subscriber_id`. Output: `outputs/ticket_extractions.jsonl`.

**In production**, the `manual_review` tickets would go to a human queue with the raw text and the last validation error attached. They'd never be guessed at, and never silently dropped.

### Task 4: Retrieval-augmented policy assistant

**Embedder used:** ‹copy the line printed by part_d_task4.py: SentenceTransformerEmbeddingFunction(all-MiniLM-L6-v2) or ONNXMiniLM_L6_V2›. The in-memory Chroma collection uses cosine distance, and similarity is reported as 1 minus distance.

**(a) Chunks** (`chunk_text`, size 400, overlap 60): ‹13› in total — cancellation ‹2›, plan change ‹3›, recharge and refund ‹3›, retention offers ‹3›, technical support ‹2›.

**(c) Retrieval on the 16 questions of `policy_eval.csv`:**

| Measure | Result |
| --- | --- |
| Correct file in top 3 (12 answerable) | ‹12 / 12› |
| Correct file at top 1 | ‹12 / 12› |
| Top-1 similarity, 12 answerable | ‹0.334 to 0.637› (mean ‹0.51›) |
| Top-1 similarity, 4 unanswerable | ‹0.069, -0.047, 0.295, 0.304› |
| Keyword baseline, top-1 correct | ‹9 / 12› |

Meaning-based search wins here because the questions paraphrase the policy text — "top-up" for "recharge", "keeps breaking up" for "pixelation" — which embeddings catch and shared-word counts miss. The unanswerable question that comes closest to being mistaken for an answerable one is ‹name it from your table: the 0.304 or 0.295 question›, because it shares everyday billing and app vocabulary with real policy text.

**(d) Threshold and grounding.** The lowest answerable top-1 similarity is ‹0.334› and the highest unanswerable is ‹0.304›, so I took the midpoint: ‹0.32›. I want to be upfront that the margin is thin — the window between the two ranges is only about 0.03 wide, and the threshold was calibrated on the same 16 questions. A different embedding build could flip a borderline question, and if one flips, I'd report it rather than hide it. `answer(question)` returns exactly `I don't have enough information to answer that.` without calling the model when the best similarity falls below the threshold; otherwise it sends a `POLICY ASSISTANT` system message ("answer using only the context") and the `CONTEXT: ... QUESTION: ...` user message.

| Check | Result |
| --- | --- |
| Grounded answers containing the expected fact | ‹12 / 12› |
| Unanswerable questions given the exact fallback sentence | ‹4 / 4› |
| Ungrounded prompt (`POLICY ASSISTANT. Answer the question.`, no threshold) | ‹every question got the same confident invented answer› |

Output: `outputs/rag_eval.csv`.

**(e) Chunk size matters (12 answerable questions):**

| Setting | Chunks | Expected fact in top-3 chunks | Grounded answers with the fact |
| --- | ---: | ---: | ---: |
| 400 / 60 | ‹13› | ‹12 / 12› | ‹12 / 12› |
| 200 / 30 | ‹25› | ‹11 / 12› | ‹8 / 12› |

Smaller chunks lost information, and the reason is mechanical: a 200-character chunk often cuts a policy sentence in two, so the key fact and its context land in different chunks. The model then sees only a fragment, and the sentence it needs may never be retrieved at all.

### Task 5: Retention Copilot (`copilot.py`)

For each of the 15 subscribers in `outputs/retention_priority.csv`, `build_brief` reads `tenure_months` and the failed-recharge count from the SQLite database with SQL, then builds the full feature row with `build_features` from `features.py` — the same function Part B uses (missing values converted from `None` to `NaN` before scoring). It takes `churn_probability` from the file and re-scores the subscriber with `outputs/churn_model.joblib`; the assertion that the two agree to 4 decimals ‹passed for all 15›. `risk_band` is High at probability 0.40 or above, Medium at 0.20 or above, otherwise Low. It reads the segment from `outputs/segments.csv`, retrieves the top 3 policy chunks, and sends a `RETENTION BRIEF` system message and a `FACTS: ... POLICY CONTEXT: ...` user message (integers cast with `int(...)`). The reply is validated with the Pydantic model `RetentionBrief` using the same parse-and-retry loop as Task 3, plus consistency checks (same `subscriber_id`, same `risk_band`, and `policy_source` is a real policy file). Output: `outputs/retention_briefs.jsonl`.

| Result | Count |
| --- | --- |
| Valid briefs | ‹15 / 15› |
| Per risk band | ‹High 14, Medium 1: copy from your output› |
| Per recommended action | ‹paste the "per action" line from your output› |
| Briefs whose source is `retention_offers_policy.txt` | ‹15 / 15› |

These counts follow straight from my own Part C probabilities: only TP01548 (0.366) sits below the 0.40 cut-off, and TP01015 (0.402) is right on it — so a different library build could flip that one.

**Rule verified from the policy text:**

| Facts | Offer given | Verified |
| --- | --- | --- |
| High, 3 or more failed recharges | Auto-renew setup call and 7 day grace extension | ‹all rows True› |
| High, fewer than 3 failed, tenure 12 months or more | Loyalty discount of 15 percent on the next three recharges | ‹all rows True› |
| High, fewer than 3 failed, tenure under 12 months | Free add-on pack for 2 months | ‹all rows True› |
| Medium or Low | No retention offer applies | ‹all rows True› |

## Limitations and Next Steps

Being honest about what this project can and can't tell us:

1. **Synthetic data, one time window.** Everything is fictional and covers October 2025 to March 2026, with churn measured in April 2026 only. I can't assess seasonality or drift, and the results may not carry over to real subscribers.
2. **A deterministic mock instead of a real language model.** `mock_llm.py` follows fixed rules (keyword scoring, planted formatting errors). A real model makes different mistakes, so the classification accuracy, retry counts and grounding results would all change.
3. **The priority list isn't forward-looking.** It's built from test-set subscribers whose outcome is already known, so it shows the method, not a prediction.
4. **The retrieval threshold has a thin margin.** The gap between answerable and unanswerable similarities is only about 0.03 wide, and the threshold was calibrated on the same 16 questions it was tested on.
5. **One validation split carries a lot of weight.** The churn alert threshold and the model choice rest on a single 480-row validation set, and the cost curve is nearly flat — small data changes could move the chosen threshold.
6. **Small evaluation sets.** The policy evaluation has 16 questions and the ticket set 150 tickets, so every accuracy figure here carries wide uncertainty.

**If I continued this project, I would:**

- Evaluate the churn model and priority list on a later time window with genuinely unknown outcomes.
- Collect more policy questions and keep a held-out set just for calibrating the retrieval threshold.
- Switch to a real model with `LLM_MODE=live` and re-measure classification, extraction and grounding.
- Add a human review queue for `manual_review` tickets, with the raw text and last validation error attached.
- Re-tune the alert threshold as retention offers change the real cost of a needless offer.
