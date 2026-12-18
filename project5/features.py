"""Builds pre-match features from IPL history, in date order, so the model never sees the future."""
from collections import deque
import pandas as pd

RENAME = {"Delhi Daredevils": "Delhi Capitals", "Kings XI Punjab": "Punjab Kings",
          "Royal Challengers Bangalore": "Royal Challengers Bengaluru", "Rising Pune Supergiants": "Rising Pune Supergiant"}
FEATURES = ["elo_diff", "form_diff", "h2h_rate", "toss_team1", "toss_team1_bat", "home_diff"]
HOME = {"Chennai Super Kings": {"Chennai"}, "Mumbai Indians": {"Mumbai"}, "Kolkata Knight Riders": {"Kolkata"},
        "Royal Challengers Bengaluru": {"Bangalore", "Bengaluru"}, "Delhi Capitals": {"Delhi"},
        "Punjab Kings": {"Chandigarh", "Mohali", "Dharamsala"}, "Rajasthan Royals": {"Jaipur"},
        "Sunrisers Hyderabad": {"Hyderabad"}, "Gujarat Titans": {"Ahmedabad"}, "Lucknow Super Giants": {"Lucknow"}}

def load_matches(path="data/Match_Info.csv"):
    df = pd.read_csv(path)
    df = df[df["winner"].notna() & (df["winner"] != "NA")].copy()          # drop no-result matches
    for c in ["team1", "team2", "toss_winner", "winner"]:
        df[c] = df[c].replace(RENAME)
    df["match_date"] = pd.to_datetime(df["match_date"])
    return df.sort_values("match_date").reset_index(drop=True)

class FeatureBuilder:
    """Keeps Elo rating, last-5 form and head-to-head record for every team."""
    def __init__(self, k=20, start=1500):
        self.k, self.start, self.season = k, start, None
        self.elo, self.form, self.h2h = {}, {}, {}                          # plain dicts so the object can be saved
        self.team_seen = set()

    def _e(self, t): return self.elo.setdefault(t, self.start)
    def _f(self, t): return self.form.setdefault(t, deque(maxlen=5))
    def _h(self, a, b): return self.h2h.setdefault((a, b), [0, 0])         # [a wins, meetings]

    def row(self, t1, t2, toss_winner=None, toss_decision=None, city=None):
        f1 = sum(self._f(t1)) / len(self._f(t1)) if self._f(t1) else 0.5
        f2 = sum(self._f(t2)) / len(self._f(t2)) if self._f(t2) else 0.5
        wins, n = self._h(t1, t2)
        toss1 = 1 if toss_winner == t1 else (-1 if toss_winner == t2 else 0)
        bat = 1 if toss_decision == "bat" else -1
        return {"elo_diff": self._e(t1) - self._e(t2), "form_diff": f1 - f2,
                "h2h_rate": (wins + 1) / (n + 2) - 0.5,                     # smoothed, 0 = even
                "toss_team1": toss1, "toss_team1_bat": toss1 * bat,
                "home_diff": int(city in HOME.get(t1, ())) - int(city in HOME.get(t2, ()))}

    def new_season(self, keep=0.6):
        for t in self.elo: self.elo[t] = self.start + keep * (self.elo[t] - self.start)

    def update(self, t1, t2, winner):
        s1 = 1 if winner == t1 else 0
        exp1 = 1 / (1 + 10 ** ((self._e(t2) - self._e(t1)) / 400))
        self.elo[t1] = self._e(t1) + self.k * (s1 - exp1); self.elo[t2] = self._e(t2) - self.k * (s1 - exp1)
        self._f(t1).append(s1); self._f(t2).append(1 - s1)
        self._h(t1, t2)[0] += s1; self._h(t1, t2)[1] += 1
        self._h(t2, t1)[0] += 1 - s1; self._h(t2, t1)[1] += 1

def build_dataset(df):
    fb, rows = FeatureBuilder(), []
    for m in df.itertuples():
        if fb.season is not None and m.match_date.year != fb.season: fb.new_season()
        fb.season = m.match_date.year
        r = fb.row(m.team1, m.team2, m.toss_winner, m.toss_decision, m.city)
        r.update({"date": m.match_date, "season": m.match_date.year, "team1": m.team1, "team2": m.team2,
                  "toss_decision": m.toss_decision, "y": int(m.winner == m.team1)})
        rows.append(r); fb.update(m.team1, m.team2, m.winner)
    return pd.DataFrame(rows), fb
