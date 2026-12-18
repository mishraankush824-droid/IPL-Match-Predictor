import joblib, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss
from features import load_matches, build_dataset, FEATURES

df = load_matches()
data, builder = build_dataset(df)
print(f"Matches: {len(data)} (2008-2024)")

def mirror(d):                                                            # swap team1/team2 so the model has no side bias
    m = d.copy()
    for c in FEATURES: m[c] = -m[c]
    m["y"] = 1 - m["y"]
    return pd.concat([d, m], ignore_index=True)

def make(name):
    if name == "Logistic Regression": return LogisticRegression(C=1.0, max_iter=1000)
    return RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=15, random_state=42)

# Walk-forward test: for each season 2016-2024, train only on earlier seasons, predict that season.
hits = {k: [] for k in ["Always pick team1", "Pick higher Elo team", "Pick toss winner", "Logistic Regression", "Random Forest"]}
for season in range(2016, 2025):
    tr, te = data[data.season < season], data[data.season == season]
    hits["Always pick team1"] += list(te.y == 1)
    hits["Pick higher Elo team"] += list((te.elo_diff > 0).astype(int) == te.y)
    hits["Pick toss winner"] += list((te.toss_team1 > 0).astype(int) == te.y)
    for name in ["Logistic Regression", "Random Forest"]:
        m = make(name).fit(mirror(tr)[FEATURES], mirror(tr).y)
        hits[name] += list(m.predict(te[FEATURES]) == te.y)
res = [(k, float(np.mean(v))) for k, v in hits.items()]
n_test = len(hits["Random Forest"])
print(f"Walk-forward test on {n_test} matches (seasons 2016-2024):")
for k, a in res: print(f"  {k:22s} accuracy = {a:.3f}")
best_name = max(res[3:], key=lambda r: r[1])[0]

# final model: refit on ALL matches so predictions use the latest knowledge
final = make(best_name); full = mirror(data)
final.fit(full[FEATURES], full.y)
joblib.dump({"model": final, "builder": builder, "name": best_name,
             "teams": sorted(set(df.team1) | set(df.team2)), "recent_teams": sorted(set(df[df.match_date.dt.year >= 2023].team1) | set(df[df.match_date.dt.year >= 2023].team2))}, "model.joblib")

fig, ax = plt.subplots(figsize=(7, 4))
labels, accs = zip(*res); ax.barh(labels, [a*100 for a in accs], color=["#999"]*3 + ["#2b59ff"]*2)
ax.axvline(50, color="r", ls="--"); ax.set_xlabel("Accuracy, walk-forward 2016-2024 (%)"); ax.set_xlim(40, 65)
fig.tight_layout(); fig.savefig("results.png", dpi=120)
top = sorted(builder.elo.items(), key=lambda x: -x[1])[:5]
print("Top Elo ratings after 2024:", [(t, round(r)) for t, r in top])
