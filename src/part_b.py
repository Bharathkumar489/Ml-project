import os, json, joblib
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

os.makedirs("outputs", exist_ok=True)
subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv", parse_dates=["recharge_date"])
SNAP = pd.Timestamp("2026-03-31")

#recharge features as of 2026-03-31
succ = rech[rech.status == "success"]
fail = rech[rech.status == "failed"]
feat = pd.DataFrame({"subscriber_id": subs.subscriber_id})
feat["n_success_6m"] = feat.subscriber_id.map(succ.groupby("subscriber_id").size()).fillna(0).astype(int)
feat["n_failed_6m"] = feat.subscriber_id.map(fail.groupby("subscriber_id").size()).fillna(0).astype(int)
last = succ.groupby("subscriber_id").recharge_date.max()
feat["recency_days"] = feat.subscriber_id.map((SNAP - last).dt.days)
df = subs.merge(feat, on="subscriber_id")

NUM = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
       "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
       "n_success_6m", "n_failed_6m", "recency_days"]
CAT = ["city", "plan_id", "payment_mode", "auto_renew"]
FEAT = NUM + CAT
LEAK_NUM, LEAK_CAT = ["next_cycle_recharge_inr"], ["closure_request_logged"]

y = df["churned"]
X = df.drop(columns=["churned"])
print(f"class balance: {y.sum()} of {len(y)} ({y.mean()*100:.2f}%)")
print("recency_days missing:", df.recency_days.isna().sum())

#3-way split
X_trv, X_te, y_trv, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_tr, X_va, y_tr, y_va = train_test_split(X_trv, y_trv, test_size=0.25, stratify=y_trv, random_state=42)
print("rows train/val/test:", len(X_tr), len(X_va), len(X_te))
print("churners train/val/test:", y_tr.sum(), y_va.sum(), y_te.sum())

def make_pre(num=NUM, cat=CAT):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)],
        sparse_threshold=0)

def m(yt, yp):
    return dict(acc=accuracy_score(yt, yp), prec=precision_score(yt, yp, zero_division=0),
                rec=recall_score(yt, yp, zero_division=0), f1=f1_score(yt, yp, zero_division=0))

print("\nLEAKAGE EXPERIMENT (validation set)")
for use_leak in (True, False):
    num = NUM + (LEAK_NUM if use_leak else [])
    cat = CAT + (LEAK_CAT if use_leak else [])
    p = Pipeline([("pre", make_pre(num, cat)),
                  ("rf", RandomForestClassifier(n_estimators=100, random_state=42))])
    p.fit(X_tr[num + cat], y_tr)
    pr = p.predict(X_va[num + cat])
    print(f"with leakage={use_leak}: accuracy {accuracy_score(y_va, pr):.3f}  churn F1 {f1_score(y_va, pr):.3f}")

print("\nPREPROCESSING (fit on train only)")
pre = make_pre().fit(X_tr[FEAT])
Xt = pre.transform(X_tr[FEAT])
print("output columns:", Xt.shape[1])
print("learned median age:", pre.named_transformers_["num"].named_steps["imp"].statistics_[NUM.index("age")])
print("scaler mean tenure (train):", round(pre.named_transformers_["num"].named_steps["sc"].mean_[NUM.index("tenure_months")], 2),
      "| full-data mean tenure:", round(df.tenure_months.mean(), 2))
print("missing values after transform:", int(np.isnan(Xt).sum()))

print("\nBASELINE AND SIMPLE MODELS (validation)")
zeros = np.zeros(len(y_va), dtype=int)
print("majority baseline:", {k: round(v, 3) for k, v in m(y_va, zeros).items()})

lr = Pipeline([("pre", make_pre()), ("clf", LogisticRegression(max_iter=1000))]).fit(X_tr[FEAT], y_tr)
print("logistic regression:", {k: round(v, 3) for k, v in m(y_va, lr.predict(X_va[FEAT])).items()})

for name, clf in [("decision tree (unrestricted)", DecisionTreeClassifier(random_state=42)),
                  ("random forest (default)", RandomForestClassifier(n_estimators=100, random_state=42))]:
    p = Pipeline([("pre", make_pre()), ("clf", clf)]).fit(X_tr[FEAT], y_tr)
    print(f"{name}: train acc {p.score(X_tr[FEAT], y_tr):.3f} | val F1 {f1_score(y_va, p.predict(X_va[FEAT])):.3f}")

rows = []
for d in range(1, 11):
    p = Pipeline([("pre", make_pre()), ("clf", DecisionTreeClassifier(max_depth=d, random_state=42))]).fit(X_tr[FEAT], y_tr)
    rows.append({"max_depth": d, "train_acc": round(p.score(X_tr[FEAT], y_tr), 3),
                 "val_f1": round(f1_score(y_va, p.predict(X_va[FEAT])), 3)})
print("\ndepth sweep:\n", pd.DataFrame(rows).to_string(index=False))

print("\n=== GRID SEARCH (5-fold CV on training rows) ===")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
lr_pipe = Pipeline([("pre", make_pre()), ("clf", LogisticRegression(max_iter=1000))])
rf_pipe = Pipeline([("pre", make_pre()), ("clf", RandomForestClassifier(random_state=42))])
gs_lr = GridSearchCV(lr_pipe, {"clf__C": [0.01, 0.1, 1, 10, 100]}, scoring="f1", cv=cv, n_jobs=-1)
gs_rf = GridSearchCV(rf_pipe, {"clf__n_estimators": [50, 100, 150], "clf__max_depth": [3, 4, 5, 6, 8],
                               "clf__max_features": [3, 4, 5]}, scoring="f1", cv=cv, n_jobs=-1)
for name, gs in [("logistic regression", gs_lr), ("random forest", gs_rf)]:
    gs.fit(X_tr[FEAT], y_tr)
    n = len(gs.cv_results_["params"])
    i = gs.best_index_
    print(f"{name}: {n} combinations, {n*5} fits | best {gs.best_params_} | "
          f"CV F1 {gs.cv_results_['mean_test_score'][i]:.3f} (std {gs.cv_results_['std_test_score'][i]:.3f})")
print("LR mean F1 per C:", dict(zip([0.01, 0.1, 1, 10, 100], gs_lr.cv_results_["mean_test_score"].round(3))))

print("\n=== THRESHOLD BY COST (validation), then ONE test evaluation ===")
def cost_of(yt, pred):
    yt = np.asarray(yt)
    return 1200 * int(((pred == 0) & (yt == 1)).sum()) + 300 * int(((pred == 1) & (yt == 0)).sum())

thresholds = np.round(np.arange(0.10, 0.9001, 0.05), 2)
models = {"random forest": gs_rf.best_estimator_, "logistic regression": gs_lr.best_estimator_}
res = {}
for name, mdl in models.items():
    pv = mdl.predict_proba(X_va[FEAT])[:, 1]
    costs = [cost_of(y_va, (pv >= t).astype(int)) for t in thresholds]
    best_t = float(thresholds[int(np.argmin(costs))])
    res[name] = {"thr": best_t, "val_cost": min(costs)}
    print(f"{name}: cheapest validation threshold {best_t:.2f}, cost INR {min(costs):,}")
    print("   cost curve:", dict(zip(thresholds.tolist(), costs)))

sel = min(res, key=lambda k: res[k]["val_cost"])          # chosen on VALIDATION cost only
print("selected model (validation cost):", sel)

no_action = 1200 * int(y_te.sum()); offer_all = 300 * int((y_te == 0).sum())
print(f"no action INR {no_action:,} | offer everybody INR {offer_all:,}")
for name, mdl in models.items():
    pt = mdl.predict_proba(X_te[FEAT])[:, 1]
    pred = (pt >= res[name]["thr"]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    mm = m(y_te, pred); c = cost_of(y_te, pred)
    print(f"TEST {name} @ {res[name]['thr']:.2f}: TN {tn} FP {fp} FN {fn} TP {tp} | prec {mm['prec']:.3f} "
          f"rec {mm['rec']:.3f} F1 {mm['f1']:.3f} | cost INR {c:,} ({c/no_action*100:.0f}% of no-action)")
    res[name].update(test=mm, test_cost=c)
s = res[sel]
print("bars for selected model -> cost <= 74,160:", s["test_cost"] <= 74160,
      "| recall >= 0.55:", s["test"]["rec"] >= 0.55, "| F1 >= 0.50:", s["test"]["f1"] >= 0.50)

print("\n=== EXPLAIN, PERSIST, SCORE ===")
rf_best = gs_rf.best_estimator_
names = rf_best.named_steps["pre"].get_feature_names_out()
imp = pd.Series(rf_best.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False)
print("top 5 RF importances:\n", imp.head(5).round(3).to_string())
lr_best = gs_lr.best_estimator_
coef = pd.Series(lr_best.named_steps["clf"].coef_[0], index=lr_best.named_steps["pre"].get_feature_names_out())
print("LR coefficients:\n", coef[["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]].round(3).to_string())

chosen = models[sel]; thr = res[sel]["thr"]
joblib.dump(chosen, "outputs/churn_model.joblib")
json.dump({"model": sel, "threshold": thr}, open("outputs/threshold.json", "w"))
loaded = joblib.load("outputs/churn_model.joblib")
p_orig = chosen.predict_proba(X_te[FEAT])[:, 1]
p_load = loaded.predict_proba(X_te[FEAT])[:, 1]
print("reloaded model reproduces test probabilities exactly:", np.array_equal(p_orig, p_load),
      "| same labels at threshold:", np.array_equal(p_orig >= thr, p_load >= thr))

out = pd.DataFrame({"subscriber_id": X_te["subscriber_id"].values,
                    "churn_probability": p_orig, "churned": y_te.values})
out.to_csv("outputs/test_scores.csv", index=False)
print("test_scores.csv rows:", len(out), "| columns:", list(out.columns))
