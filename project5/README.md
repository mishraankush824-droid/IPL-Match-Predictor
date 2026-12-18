# IPL Match Predictor

Predicts the winner of an IPL match before it starts, using 17 seasons of real match history, and shows an honest evaluation of how well it works.

## Data
`data/Match_Info.csv`: 1,076 IPL matches with a result (2008-2024), from the open-source repo
[ritesh-ojha/IPL-DATASET](https://github.com/ritesh-ojha/IPL-DATASET) (MIT licence). No-result matches were removed.

## Features (all known before the match starts)
| Feature | Meaning |
|---|---|
| `elo_diff` | Elo rating difference. Every team starts at 1500; ratings move after each match and are pulled 40% back toward 1500 each new season (teams change at every auction) |
| `form_diff` | Win rate in the last 5 matches, Team 1 minus Team 2 |
| `h2h_rate` | Smoothed head-to-head win rate between the two teams |
| `toss_team1`, `toss_team1_bat` | Who won the toss, and whether they chose to bat |
| `home_diff` | Is the match in a team's home city |

Features are built in date order, so a match is never predicted using information from its own future (no data leakage).

## Method
- Walk-forward test: for each season from 2016 to 2024, train on all earlier seasons and predict that season (568 matches in total).
- Training data is mirrored (Team 1 and Team 2 swapped) so the model has no bias toward either side.
- Models: Logistic Regression and Random Forest, compared with three simple baselines.

## Results (568 matches, 2016-2024)
| Method | Accuracy |
|---|---|
| Always pick Team 1 | 47.7% |
| Pick the higher Elo team | 50.0% |
| Pick the toss winner | 51.8% |
| Logistic Regression | 53.2% |
| Random Forest | 53.5% |

![Results](results.png)

**Honest conclusion:** the models beat the baselines by only a small margin (about 53%). Pre-match IPL results are very close to a coin flip, because T20 cricket has high randomness and this data has no player-level information. Because the test set is 568 matches, a gap of 2-3 points is within noise. I report this on purpose instead of hiding it.

## Run it
```
pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```
Run `train.py` first: it rebuilds `model.joblib` for your own library versions.

## Next steps
Add player-level features (batting and bowling strength of the playing XI from the `team1_players` / `team2_players` columns), venue statistics, and the 2025 season.
