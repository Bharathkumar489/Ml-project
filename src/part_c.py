import os
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso

os.makedirs("outputs", exist_ok=True)
subs = pd.read_csv("data/clean/subscribers.csv")

print("=== K-MEANS: inertia and silhouette, K = 2..8 ===")
CL = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
sc = StandardScaler().fit(subs[CL])
Z = sc.transform(subs[CL])
rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    rows.append({"K": k, "inertia": round(km.inertia_, 1),
                 "silhouette": round(silhouette_score(Z, km.labels_), 3)})
print(pd.DataFrame(rows).to_string(index=False))

K_FINAL = 4      # chosen from {3, 4, 5}; change only if you can justify another K
print(f"\n=== PROFILE FOR K = {K_FINAL} ===")
kmeans = KMeans(n_clusters=K_FINAL, n_init=10, random_state=42).fit(Z)
subs["segment_id"] = kmeans.labels_
prof = subs.groupby("segment_id").agg(size=("subscriber_id", "size"),
                                      mean_tenure=("tenure_months", "mean"),
                                      mean_hours=("hours_watched_per_week", "mean"),
                                      mean_recharge=("monthly_recharge_inr", "mean"),
                                      churn_rate=("churned", "mean")).round(2)
premium_id = int(prof.mean_recharge.idxmax())
atrisk_id = int(prof.churn_rate.idxmax())
names = {premium_id: "Premium", atrisk_id: "At-Risk"}
rest = prof.drop(index=[premium_id, atrisk_id]).sort_values("mean_hours", ascending=False)
labels_rest = ["Engaged Regulars", "Light Value Viewers"]
for i, sid in enumerate(rest.index):
    names[int(sid)] = labels_rest[i] if i < len(labels_rest) else f"Mid Segment {sid}"
actions = {"Premium": "Protect with loyalty perks and priority support; offer HD or sports upgrades.",
           "At-Risk": "Proactive retention outreach; auto-renew setup and early offers.",
           "Engaged Regulars": "Cross-sell add-on packs and encourage auto-renew.",
           "Light Value Viewers": "Low-cost engagement: regional content and plan-fit advice."}
prof["segment_name"] = [names[int(i)] for i in prof.index]
prof["action"] = [actions.get(n, "Review and monitor.") for n in prof.segment_name]
print(prof.to_string())
subs["segment_name"] = subs.segment_id.map(names)

print("\n=== NEW SUBSCRIBER BY HAND (tenure 4, 15 h/week, INR 520) ===")
new = pd.DataFrame([[4, 15, 520]], columns=CL)
zn = sc.transform(new)
cent = kmeans.cluster_centers_
dist = np.sqrt(((cent - zn) ** 2).sum(axis=1))
for i, d in enumerate(dist):
    print(f"  segment {i} ({names[i]}): distance {d:.3f}")
hand = int(np.argmin(dist))
print("nearest by hand:", hand, names[hand], "| kmeans.predict:", int(kmeans.predict(zn)[0]),
      "| agree:", hand == int(kmeans.predict(zn)[0]))

subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
print("segments.csv rows:", len(subs))

print("\n=== COLLINEARITY ===")
VIEW = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr = subs[VIEW].corr()
print(corr.round(3).to_string())
for i in range(len(VIEW)):
    for j in range(i + 1, len(VIEW)):
        if abs(corr.iloc[i, j]) > 0.9:
            print(f"  |r| > 0.9: {VIEW[i]} - {VIEW[j]} = {corr.iloc[i, j]:.3f}")

print("\n=== SPEND MODEL (churned = 0 only) ===")
F7 = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
      "sports_hours_per_week", "channels_watched", "support_calls_90d"]
stay = subs[subs.churned == 0]
X, y = stay[F7], stay["next_cycle_recharge_inr"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("train/test rows:", len(X_train), len(X_test))

ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
def pipe(model): return Pipeline([("sc", StandardScaler()), ("m", model)])
fits = {"LinearRegression": pipe(LinearRegression())}
cvr2 = {"LinearRegression": cross_val_score(fits["LinearRegression"], X_train, y_train, cv=5, scoring="r2").mean()}
fits["LinearRegression"].fit(X_train, y_train)
best_alpha = {}
for name, model in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
    gs = GridSearchCV(pipe(model), {"m__alpha": ALPHAS}, cv=5, scoring="r2").fit(X_train, y_train)
    fits[name] = gs.best_estimator_
    cvr2[name] = gs.best_score_
    best_alpha[name] = gs.best_params_["m__alpha"]
for name, p in fits.items():
    pr = p.predict(X_test)
    print(f"{name}: best alpha {best_alpha.get(name, '-')} | CV R2 {cvr2[name]:.4f} | test R2 {r2_score(y_test, pr):.4f} "
          f"| MAE {mean_absolute_error(y_test, pr):.1f} | RMSE {np.sqrt(mean_squared_error(y_test, pr)):.1f}")

print("\ncoefficients (standardised features):")
coefs = pd.DataFrame({n: p.named_steps["m"].coef_ for n, p in fits.items()}, index=F7).round(3)
print(coefs.to_string())
lasso_coef = fits["Lasso"].named_steps["m"].coef_
print("Lasso coefficients exactly zero:", [f for f, c in zip(F7, lasso_coef) if c == 0.0])

print("\n=== STABILITY: coefficient of hours_watched_per_week over 5 subsamples ===")
idx = F7.index("hours_watched_per_week")
lin_c, rid_c = [], []
for k in range(5):
    sub = X_train.sample(frac=0.8, random_state=k)
    ys = y_train.loc[sub.index]
    lin_c.append(pipe(LinearRegression()).fit(sub, ys).named_steps["m"].coef_[idx])
    rid_c.append(pipe(Ridge(alpha=30)).fit(sub, ys).named_steps["m"].coef_[idx])
print("linear coefs:", np.round(lin_c, 3))
print("ridge  coefs:", np.round(rid_c, 3))
print(f"std ddof=0 -> linear {np.std(lin_c):.2f} | ridge {np.std(rid_c):.2f}")
print(f"std ddof=1 -> linear {np.std(lin_c, ddof=1):.2f} | ridge {np.std(rid_c, ddof=1):.2f}")

print("\n=== REVENUE AT RISK (480 test subscribers) ===")
ts = pd.read_csv("outputs/test_scores.csv")
t = ts.merge(subs[["subscriber_id", "segment_name"] + F7], on="subscriber_id", how="left")
print("test rows:", len(t))
t["predicted_next_recharge_inr"] = fits["Ridge"].predict(t[F7]).round(2)
t["revenue_at_risk_inr"] = (t.churn_probability * t.predicted_next_recharge_inr).round(2)
top = t.sort_values("revenue_at_risk_inr", ascending=False).head(15)
top = top[["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
           "revenue_at_risk_inr", "segment_name", "churned"]]
top.to_csv("outputs/retention_priority.csv", index=False)
print(top.to_string(index=False))
print(f"sum of revenue at risk (top 15): INR {top.revenue_at_risk_inr.sum():,.2f}")
print(f"of the 15, churned: {int(top.churned.sum())} | bar (>= 9): {int(top.churned.sum()) >= 9}")
