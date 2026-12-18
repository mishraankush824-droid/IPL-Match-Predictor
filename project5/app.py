import os, joblib, pandas as pd, streamlit as st
from features import FEATURES, HOME

st.set_page_config(page_title="IPL Match Predictor", page_icon="🏏", layout="centered")

COLORS = {"Chennai Super Kings": "#F9CD05", "Mumbai Indians": "#004BA0", "Kolkata Knight Riders": "#3A225D",
          "Royal Challengers Bengaluru": "#C8102E", "Delhi Capitals": "#1F6FD0", "Punjab Kings": "#E0312F",
          "Rajasthan Royals": "#EA1A85", "Sunrisers Hyderabad": "#F26522", "Gujarat Titans": "#1C2C5B",
          "Lucknow Super Giants": "#00A3E0"}
def color(t): return COLORS.get(t, "#666666")
def ink(hex_color):                                   # dark text on light colours, white text on dark ones
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#111" if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else "#fff"

st.markdown("""
<style>
.block-container {max-width: 760px; padding-top: 1.5rem;}
.hero {background: linear-gradient(120deg, #0b1f4d 0%, #2b59ff 60%, #ff7a3d 100%); color: #fff; border-radius: 18px;
       padding: 28px 26px; margin-bottom: 18px;}
.hero h1 {margin: 0; font-size: 2rem; color: #fff;}
.hero p {margin: 6px 0 0; opacity: .92; font-size: 1rem;}
.team {border-radius: 14px; padding: 16px 12px; text-align: center; font-weight: 700; font-size: 1.05rem; margin-bottom: 6px;}
.vs {text-align: center; font-weight: 800; opacity: .6; padding-top: 38px;}
.result {border: 1.5px solid rgba(128,128,128,.35); border-radius: 16px; padding: 20px; margin-top: 14px;}
.pct {font-size: 2.6rem; font-weight: 800; line-height: 1;}
.split {display: flex; height: 22px; border-radius: 11px; overflow: hidden; margin: 14px 0 8px;}
.badge {display: inline-block; padding: 4px 12px; border-radius: 20px; font-weight: 700; font-size: .85rem;}
.note {opacity: .75; font-size: .9rem;}
div.stButton > button {width: 100%; border-radius: 12px; font-weight: 700; padding: .7rem 0;}
</style>
<div class="hero"><h1>🏏 IPL Match Predictor</h1>
<p>Machine learning on 1,076 real IPL matches (2008 to 2024). Pick two teams and see who the model favours.</p></div>
""", unsafe_allow_html=True)

bundle = joblib.load("model.joblib")
teams = bundle["recent_teams"]
tab1, tab2, tab3 = st.tabs(["🎯 Predict", "📊 Model accuracy", "ℹ️ How it works"])

with tab1:
    c1, mid, c2 = st.columns([5, 1, 5])
    t1 = c1.selectbox("Team 1", teams, index=teams.index("Chennai Super Kings") if "Chennai Super Kings" in teams else 0)
    others = [t for t in teams if t != t1]
    t2 = c2.selectbox("Team 2", others, index=others.index("Mumbai Indians") if "Mumbai Indians" in others else 0)
    for col, t in ((c1, t1), (c2, t2)):
        col.markdown(f'<div class="team" style="background:{color(t)};color:{ink(color(t))}">{t}</div>', unsafe_allow_html=True)
    mid.markdown('<div class="vs">VS</div>', unsafe_allow_html=True)

    d1, d2 = st.columns(2)
    cities = ["Neutral / other"] + sorted({c for s in HOME.values() for c in s})
    city = d1.selectbox("City of the match", cities)
    toss = d2.selectbox("Toss winner", ["Not decided yet", t1, t2])
    decision = st.radio("Toss decision", ["bat", "field"], horizontal=True)

    if st.button("Predict winner", type="primary"):
        r = bundle["builder"].row(t1, t2, None if toss == "Not decided yet" else toss, decision,
                                  None if city.startswith("Neutral") else city)
        p1 = bundle["model"].predict_proba(pd.DataFrame([r])[FEATURES])[0][1]
        p2 = bundle["model"].predict_proba(pd.DataFrame([{k: -v for k, v in r.items()}])[FEATURES])[0][1]
        p1 = (p1 + (1 - p2)) / 2                      # average both orderings so Team 1 / Team 2 order doesn't matter
        fav, favp = (t1, p1) if p1 >= 0.5 else (t2, 1 - p1)
        e1, e2 = bundle["builder"].elo.get(t1, 1500), bundle["builder"].elo.get(t2, 1500)
        close = abs(p1 - 0.5) < 0.05
        verdict = "Too close to call" if close else f"Model favours {fav}"
        st.markdown(f"""
<div class="result">
  <span class="badge" style="background:{color(fav) if not close else '#888'};color:{ink(color(fav)) if not close else '#fff'}">{verdict}</span>
  <div style="display:flex;justify-content:space-between;margin-top:14px">
    <div><div class="pct" style="color:{color(t1)}">{p1:.0%}</div><div>{t1}</div></div>
    <div style="text-align:right"><div class="pct" style="color:{color(t2)}">{1 - p1:.0%}</div><div>{t2}</div></div>
  </div>
  <div class="split"><div style="width:{p1 * 100:.1f}%;background:{color(t1)}"></div><div style="width:{(1 - p1) * 100:.1f}%;background:{color(t2)}"></div></div>
  <div class="note">Elo rating: {t1} {e1:.0f} &nbsp;|&nbsp; {t2} {e2:.0f}</div>
</div>""", unsafe_allow_html=True)
        st.caption("This model is only about 53% accurate, so treat it as a learning project, not betting advice.")

with tab2:
    st.subheader("How accurate is this model?")
    st.write("Tested season by season (train on earlier seasons, predict the next one) on 568 matches from 2016 to 2024. "
             "Blue bars are the models, grey bars are simple guesses, and the red line is a coin flip (50%).")
    if os.path.exists("results.png"):
        st.image("results.png", width="stretch")
    else:
        st.info("Run `python train.py` to create the accuracy chart (results.png).")
    st.info("Both models beat the simple guesses by only a small margin. IPL matches are very hard to predict before they start.")

with tab3:
    st.subheader("How it works")
    st.markdown("""
The model sees only what is known **before** the match starts:
- **Elo rating:** every team starts at 1500, and the rating rises after a win and falls after a loss.
- **Recent form:** wins in the last 5 matches.
- **Head-to-head:** how the two teams did against each other before.
- **Toss and home advantage:** who won the toss, and whether the match is in a team's home city.

Features are built in date order, so the model never sees the future. It was trained with Logistic Regression and Random Forest, and compared with simple baselines.
""")