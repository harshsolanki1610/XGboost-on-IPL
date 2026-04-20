# IPL Player Performance Predictor

End-to-end XGBoost project on 260,000+ IPL deliveries predicting batting performance as both regression (runs scored) and classification (impact performer). Features rolling form averages, SHAP explainability, and dual model evaluation.

---

## What this project does

Most IPL ML projects you see on Kaggle predict match winners. This one is different — it predicts individual player performance, and it does it twice. Once as a regression problem asking how many runs will this player score, and once as a classification problem asking will this player be a match impact performer.

Same dataset. Same features. Two completely different questions.

---

## Dataset

IPL Complete Dataset 2008–2024 from Kaggle — 260,920 ball by ball deliveries across 1,158 matches. Two files used — deliveries.csv for ball level data and matches.csv for match level context like venue and teams.

---

## Feature Engineering

This is where most of the work happened. The raw data is ball by ball, so the first step was aggregating it into one row per player per match. From there the following features were built:

- Rolling average runs over last 5 matches — captures current form, not career stats
- Rolling average strike rate over last 5 matches — captures scoring tempo
- Venue — some grounds consistently produce higher scores
- Opposition bowling team — strength of the attack faced
- Season — captures evolution of T20 batting over the years
- Player identity — some players are just consistently better than others

The rolling features use a shift of 1 to avoid data leakage — the model only sees what was known before the match, not during it.

---

## Models

| Task | Target | Model |
|---|---|---|
| Regression | Runs scored in the match | XGBRegressor |
| Classification | Impact performer — 30+ runs | XGBClassifier |

The classification threshold of 30 runs was chosen as a meaningful T20 benchmark — a score that genuinely impacts a match result.

---

## Results

| Model | Metric | Score |
|---|---|---|
| XGBRegressor | RMSE | 20.01 |
| XGBRegressor | MAE | 15.31 |
| XGBRegressor | R² | 0.09 |
| XGBClassifier | Accuracy | 0.58 |
| XGBClassifier | F1 Score | 0.45 |
| XGBClassifier | ROC-AUC | 0.62 |

The R² is low and that is expected. Cricket is genuinely unpredictable — a batsman can get out first ball or score a hundred regardless of form or venue. The goal of this project was never to perfectly predict scores. It was to understand which factors influence batting performance and by how much.

---

## What SHAP revealed

Both models agree on feature importance order — recent form dominates everything else.

1. avg_runs_last5 — by far the most important feature in both models
2. avg_sr_last5 — second most important in both
3. batter — player identity matters, some players are consistently better
4. season, venue, bowling_team — least important

The consistency between regression and classification SHAP plots is the most interesting finding — it suggests that recent form is a genuine signal regardless of how you frame the prediction problem.

---

## Tech Stack

Python, XGBoost, pandas, scikit-learn, SHAP, seaborn, matplotlib, Google Colab

---

## Future Scope

- Add player metadata like batting style and bowling style
- Include pitch type and weather conditions
- Rebuild with live 2025 data from Cricsheet
- Deploy as a Streamlit app so you can predict before each match
