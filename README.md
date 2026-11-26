# Team news and football forecasts

Does the news before a football match make forecasts better? This project reads the Guardian's weekly
Premier League "predicted line-ups" articles with a small local LLM, turns them into lists of missing
players, scores each team's absences by how much those players have been playing (the **Absence
Impact Score**), and tests what that adds to a statistics model and to the bookmakers' odds.

Everything is evaluated walk-forward by season (a model never sees the season it predicts), with strict
rules that keep information from after kickoff out of every feature.

![Pipeline](assets/pipeline.png)

## What it finds

| Question | Answer |
|---|---|
| Can a small local LLM read the team news? | Yes: F1 **0.985** against 313 labelled names (prompt v1: 0.580). On this templated text a rule-based parser is perfect too. |
| Is the LLM needed? | Only for less structured text: on the same news rewritten without field labels, the rules find **no** absences while the 3B LLM still finds about **90%** of them (name-only recall 0.89 to 0.91), but often gets their status wrong (status F1 0.49 to 0.56). The 7B model (qwen2.5:7b) reaches F1 **0.88** (0.98 on names alone) and no longer lists substitutes as missing, at about 3× the time per block. See `results/extraction_robustness.csv`. |
| Does the betting market react to the absences? | Yes: the Absence Impact Score gap correlates **r = 0.19** (95% CI 0.12 to 0.26) with how the odds move from the pre-match to the closing price; positive in every season (r = 0.05 in 2022-23, 0.15 to 0.27 since). Raw absence counts: r = 0.10. |
| Does team news improve forecasts of the results? | Not detectably: adding it to the statistics model or to the bookmakers' odds changes the ranked probability score (RPS) by less than 0.001 on 864 test matches. |
| How good is the statistics model? | RPS 0.2037 on 1,495 walk-forward test matches, 0.006 behind the bookmakers' pre-match odds (0.1973). |
| Does the best-known published approach do better? | No: pi-ratings with gradient-boosted trees, the approach of the 2017 Soccer Prediction Challenge winner, scores RPS **0.2109** on the same matches (0.0072 worse; 95% CI 0.0043 to 0.0101). With one league's data the trees overfit. See `results/published_benchmarks.csv`. |
| Is the team news worth anything in betting terms? | The market agrees with it: backing the side with fewer absences at the pre-match price gains **+1.8%** closing-line value (95% CI 0.9% to 2.6%) when the gap is at least one regular starter, twice as much as plain absence counts. It is still too little to beat the bookmakers' 4.6% margin. See `results/news_clv.csv` and `results/betting_backtest.csv`. |

Main result files: `results/news_market_signal.csv`, `results/news_eval_summary.csv`,
`results/ablation_table.csv`, `results/extraction_eval.csv`, `results/walk_forward_summary.csv`,
`results/published_benchmarks.csv`, `results/news_clv.csv`.

## The web app

![The web app](assets/app_view.png)

For every match with team news from 2023-24 to 2025-26 the app shows the forecast with and without
the team news next to the bookmakers' odds, the missing players on a pitch (shirt size = share of
recent minutes), what drives the forecast (exact SHAP values) and a three-sentence match brief written
by the local LLM from those facts only. Before a brief is shown it is checked against the facts: every
name and number, the favourite, which percentage belongs to which team, and who is missing or doubtful;
if a draft fails, the app shows a template brief and says why. Every past forecast shown is out-of-sample.

The **Upcoming round** tab downloads this season's results and player data, fetches the latest
Guardian team news and forecasts each fixture with the final model (`models/final_model.json`).

## Quick start (Windows)

1. Install Python 3.11+ and the packages: `pip install -r requirements.txt`
2. Install [Ollama](https://ollama.com) and the model: `ollama pull qwen2.5:3b`
   (optional: `ollama pull qwen2.5:7b`, which the app then uses for the match briefs)
3. Get a free [Guardian Open Platform](https://open-platform.theguardian.com/access/) key and put it in a
   file called `.env` in the project folder: `GUARDIAN_API_KEY=your-key`
4. Run the one-click scripts in this order:

| Script | What it does | Main outputs |
|---|---|---|
| `run_pipeline.bat` | Statistics features, course benchmark models, leakage check, playing-style vectors, walk-forward evaluation | `results/walk_forward_*.csv`, `results/leakage_check.csv` |
| `collect_data.bat` | Downloads team news and FPL player data, links news to fixtures, Absence Impact Scores | `data/processed/team_news_*.csv` |
| `run_llm.bat` | Extracts absences with the local LLM (resumable) | `data/processed/team_news_llm.csv` |
| `run_news_eval.bat` | Tests 1 and 2, extraction accuracy, SHAP values, calibration, final model | `results/news_*.csv`, `models/final_model.json`, `assets/*.png` |
| `run_app.bat` | Starts the web app at http://127.0.0.1:8000 (API docs at `/docs`) | |
| `update_upcoming.bat` | Prepares the upcoming round for the app | `data/live/upcoming.json` |
| `run_published_benchmarks.bat` | The published approach (pi-ratings with gradient-boosted trees) on the same matches; the team news in betting terms (closing-line value, backtests) | `results/published_*.csv`, `results/news_clv.csv`, `results/betting_backtest.csv` |
| `run_tests.bat` | Runs the automated tests (synthetic data, no downloads, under a minute) | |

Optional: `run_extraction_experiments.bat` runs the extraction experiments (free-text robustness,
qwen2.5:3b vs 7b, agreement between two sets of labels) and writes `results/extraction_robustness.csv`.
It also creates an empty second label sheet; `results/label_agreement.csv` is written only once that
sheet has been filled in independently. The model-size comparison needs `ollama pull qwen2.5:7b` (about
15 s per block on a 4 GB laptop GPU). The scripts write their logs to `logs/`.
`write_briefs.bat` writes and checks the LLM match briefs for 30 matches and the latest round, so the
app shows them at once (`results/brief_checks.csv`).

On Linux or macOS, run the `python src/...` commands listed inside each `.bat` file, in the same order.
All settings, including the random seed, are in `config.yaml`.

Replay a past weekend through the live pipeline and check it against the evaluation (no downloads):
`python src/live.py --as-of 2026-02-21 --check`

## Tests

`run_tests.bat` (or `python -m unittest discover -s tests -v`) runs 117 automated tests in under a
minute. They use small synthetic leagues and hand-made team-news text, so they need no downloads,
no API key and no Ollama, and they never change `data/`, `results/` or `models/`. They check:

- **Scoring rules:** RPS, log-loss, Brier and calibration error against values worked out by hand.
- **No leakage on unseen data:** form, Elo, Dixon–Coles and rolling-style features of a match do not
  change when its own result and everything after it are scrambled (with a canary that must fail).
- **Team news:** the rule parser on the Guardian template and its quirks, UK kickoff times to UTC, the
  LLM hallucination guard, name matching to FPL players, and the Absence Impact Score window.
- **Models:** the team-news shift returns the base forecast when it has no features, recovers a known
  effect from simulated matches, and the exported final model agrees with scikit-learn and its SHAP
  values add up exactly.
- **Published approach:** pi-ratings against a hand-worked update, with no information from after
  kickoff and promoted teams taking over the ratings of the teams they replace; closing-line value and
  flat-stake returns on numbers worked out by hand.

## How the evaluation stays honest

- **Walk-forward by season:** each season from 2022-23 is predicted by a model trained only on earlier
  seasons; hyperparameters are chosen on the last training season.
- **Leakage test:** `src/check_leakage.py` changes everything that happens after a match and checks that
  none of its features move; deliberate "canary" leaks confirm the test catches them.
- **Team-news timing:** an article counts only if it was first published *and* last modified before
  kickoff (264 of 2,390 team blocks fail this and are dropped).
- **Benchmarks:** bookmaker odds (margin removed), Elo and a Dixon–Coles goals model.
- **Paired bootstrap intervals** (2,000 resamples) for every comparison.

## Course benchmarks (fixed split)

`run_pipeline.bat` also trains the model families from the course on one chronological split: training
before 1 July 2023, validation 2023-24, and 750 test matches from 1 July 2024. Results are in
`results/classical_models.csv`, `boosting_models.csv`, `cnn_autoencoder.csv` and `lstm_stacking.csv`,
summarised in `assets/master_paradigm_comparison.png`.

- **Reference points:** always predicting a home win is right 41.7% of the time on the test matches, and a
  plain logistic regression 46.8%. The course models range from 39.3% (RBF SVM, below the always-home
  baseline) to 47.3% (autoencoder + classifier). With 750 matches a 95% interval for an accuracy near 47%
  is about ±3.6 points, so most of these differences are noise.
- **Ensembles:** XGBoost uses the tabular features, while the 1D-CNN and Bi-LSTM use match sequences. Their
  forecasts are joined by date and teams before they are combined. The stacking meta-model is fitted on the
  validation season, so its validation score is computed out-of-fold. On the test matches, the plain
  average of the three models (RPS 0.2198) scores slightly better than the stacked model (0.2218).
- **Known leak:** these models use static tactical profiles averaged over every match before 1 July 2023.
  For *training* matches, the profiles include the match's own result (`src/check_leakage.py` flags this),
  so training accuracies and the feature-importance charts overstate the tactical features. Validation and
  test matches are not affected. The walk-forward evaluation above does not use these features.

## Project layout

| Area | Files |
|---|---|
| Statistics features and evaluation | `src/match_table.py`, `src/feature_utils.py`, `src/tactical_profiler.py`, `src/ratings.py`, `src/metrics.py`, `src/evaluate_walk_forward.py`, `src/check_leakage.py`, `src/style_vectors.py` |
| Team news | `src/collect_news.py`, `src/match_news.py` (rule parser), `src/llm_extract.py` (LLM), `src/extraction_eval.py`, `src/robustness_eval.py` |
| Player importance | `src/collect_players.py`, `src/absence_impact.py` |
| News tests and explanations | `src/evaluate_news.py`, `src/explain_model.py`, `src/published_benchmarks.py` |
| App | `api/app.py`, `src/app_service.py`, `src/match_brief.py`, `src/live.py`, `web/` |
| Course benchmarks (fixed split; kept for reference) | `src/train_classical_models.py`, `src/train_boosting_models.py`, `src/train_cnn_autoencoder.py`, `src/train_lstm_stacking.py`, `src/dataset_temporal.py`, `src/feature_engineering_tactical.py` |
| Tests | `tests/` (run with `run_tests.bat`) |
| Settings and labels | `config.yaml`, `data/labels/team_news_label_sheet.csv` |

## Limitations

- One league, one news source and about 1,050 matches with team news, so small effects are hard to detect.
- The exact time of football-data.co.uk's pre-match price is not recorded, so the closing-line value shows that
  the news anticipates the market's later move, not that a bettor could always have taken that price.
- The Guardian's team news follows a fixed template, where rules are perfect. On free text the 3B LLM mixes up statuses and lists substitutes as missing; qwen2.5:7b fixes most of that but still gets about one status in ten wrong, and models larger than 7B are untested.
- The gold-standard labels were drafted with an AI assistant and agree with the rule-based parser on all 313 names, but they were not relabelled independently, so no inter-annotator agreement is reported.
- Predicted line-ups miss late fitness tests and rotation; the doubtful weight (0.5) and the 10-match window were not tuned.

## Data sources and licences

Results and odds from [football-data.co.uk](https://www.football-data.co.uk); team news from the
[Guardian Open Platform](https://open-platform.theguardian.com) (article text is kept locally and not
redistributed); player data from [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League).
Kits in the app are simple illustrations in club colours, not official designs.

## Use of AI tools

This project was developed with help from an AI assistant (Claude, by Anthropic) for code, analysis and
writing; the report describes how. The local LLM inside the method (qwen2.5:3b) is a separate component.

## Author

**K.VISHAL**

## License

MIT
