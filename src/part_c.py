import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso

os.makedirs("outputs", exist_ok=True)
subs = pd.read_csv("data/clean/subscribers.csv")

# pick k
cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler = StandardScaler().fit(subs[cols])
Z = scaler.transform(subs[cols])

for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    print(k, round(km.inertia_, 1), round(silhouette_score(Z, km.labels_), 3))

# k=4 looked best
kmeans = KMeans(n_clusters=4, n_init=10, random_state=42).fit(Z)
subs["segment_id"] = kmeans.labels_

profile = subs.groupby("segment_id").agg(
    size=("subscriber_id", "size"),
    tenure=("tenure_months", "mean"),
    hours=("hours_watched_per_week", "mean"),
    recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean"),
).round(2)
print(profile)

premium = int(profile.recharge.idxmax())
atrisk = int(profile.churn_rate.idxmax())
names = {premium: "Premium", atrisk: "At-Risk"}

rest = profile.drop(index=[premium, atrisk]).sort_values("hours", ascending=False)
for i, sid in enumerate(rest.index):
    names[int(sid)] = ["Engaged Regulars", "Light Value Viewers"][i] if i < 2 else f"Mid Segment {sid}"

actions = {
    "Premium": "loyalty perks + priority support, offer HD/sports upgrades",
    "At-Risk": "reach out before they leave: auto-renew setup, early offers",
    "Engaged Regulars": "cross-sell add-on packs, nudge toward auto-renew",
    "Light Value Viewers": "cheap wins: regional content, right-size their plan",
}
profile["segment_name"] = [names[int(i)] for i in profile.index]
profile["action"] = [actions.get(n, "review and monitor") for n in profile.segment_name]
print(profile)

subs["segment_name"] = subs.segment_id.map(names)

# quick check with a made-up subscriber
new = pd.DataFrame([[4, 15, 520]], columns=cols)
new_z = scaler.transform(new)
dists = np.sqrt(((kmeans.cluster_centers_ - new_z) ** 2).sum(axis=1))
by_hand = int(np.argmin(dists))
by_pred = int(kmeans.predict(new_z)[0])
print("by hand:", by_hand, names[by_hand], "| predict:", by_pred, "| agree:", by_hand == by_pred)

subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)

view_cols = ["hours_watched_per_week", "hd_hours_per_week",
             "sports_hours_per_week", "channels_watched"]
corr = subs[view_cols].corr()
print(corr.round(3))
for i in range(len(view_cols)):
    for j in range(i + 1, len(view_cols)):
        if abs(corr.iloc[i, j]) > 0.9:
            print(f"  |r| > 0.9: {view_cols[i]} vs {view_cols[j]} = {corr.iloc[i, j]:.3f}")

# spend model, stayers only
spend_cols = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week",
              "hd_hours_per_week", "sports_hours_per_week", "channels_watched",
              "support_calls_90d"]
stayers = subs[subs.churned == 0]
X, y = stayers[spend_cols], stayers["next_cycle_recharge_inr"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("train/test rows:", len(X_train), len(X_test))

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def pipe(model):
    return Pipeline([("sc", StandardScaler()), ("m", model)])


models, cv_r2, best_alpha = {}, {}, {}

lin = pipe(LinearRegression())
cv_r2["LinearRegression"] = cross_val_score(lin, X_train, y_train, cv=5, scoring="r2").mean()
lin.fit(X_train, y_train)
models["LinearRegression"] = lin

for name, m in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
    gs = GridSearchCV(pipe(m), {"m__alpha": alphas}, cv=5, scoring="r2").fit(X_train, y_train)
    models[name] = gs.best_estimator_
    cv_r2[name] = gs.best_score_
    best_alpha[name] = gs.best_params_["m__alpha"]

for name, p in models.items():
    pred = p.predict(X_test)
    print(f"{name}: alpha={best_alpha.get(name, '-')} | cv r2={cv_r2[name]:.4f} | "
          f"test r2={r2_score(y_test, pred):.4f} | mae={mean_absolute_error(y_test, pred):.1f} | "
          f"rmse={np.sqrt(mean_squared_error(y_test, pred)):.1f}")

print("\ncoefficients:")
print(pd.DataFrame({n: p.named_steps["m"].coef_ for n, p in models.items()},
                   index=spend_cols).round(3))
print("lasso zeroed:", [f for f, c in zip(spend_cols, models["Lasso"].named_steps["m"].coef_) if c == 0.0])

# is the hours coef stable?
i = spend_cols.index("hours_watched_per_week")
lin_c, ridge_c = [], []
for seed in range(5):
    sub = X_train.sample(frac=0.8, random_state=seed)
    ys = y_train.loc[sub.index]
    lin_c.append(pipe(LinearRegression()).fit(sub, ys).named_steps["m"].coef_[i])
    ridge_c.append(pipe(Ridge(alpha=30)).fit(sub, ys).named_steps["m"].coef_[i])

print("linear:", np.round(lin_c, 3))
print("ridge :", np.round(ridge_c, 3))
print(f"std ddof=0: linear {np.std(lin_c):.2f} | ridge {np.std(ridge_c):.2f}")
print(f"std ddof=1: linear {np.std(lin_c, ddof=1):.2f} | ridge {np.std(ridge_c, ddof=1):.2f}")

# revenue at risk
scores = pd.read_csv("outputs/test_scores.csv")
test = scores.merge(subs[["subscriber_id", "segment_name"] + spend_cols],
                    on="subscriber_id", how="left")
print("\ntest rows:", len(test))

test["predicted_next_recharge_inr"] = models["Ridge"].predict(test[spend_cols]).round(2)
test["revenue_at_risk_inr"] = (test.churn_probability * test.predicted_next_recharge_inr).round(2)

top15 = test.sort_values("revenue_at_risk_inr", ascending=False).head(15)
top15 = top15[["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
               "revenue_at_risk_inr", "segment_name", "churned"]]
top15.to_csv("outputs/retention_priority.csv", index=False)
print(top15.to_string(index=False))

print(f"top-15 revenue at risk: INR {top15.revenue_at_risk_inr.sum():,.2f}")
print(f"churned among them: {int(top15.churned.sum())} (bar was >= 9: {int(top15.churned.sum()) >= 9})")