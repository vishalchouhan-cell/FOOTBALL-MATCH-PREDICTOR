"""The best-known published approach on the same data, and the team news in betting-market terms.

1. Published approach
   pi-ratings (Constantinou and Fenton, 2013) fed to gradient-boosted trees, the approach of the winning
   entry in the 2017 Soccer Prediction Challenge (Hubacek, Sourek and Zelezny, 2019). It is evaluated
   with exactly the walk-forward protocol and the 1,495 test matches of evaluate_walk_forward.py:
     Gradient-boosted trees [pi-ratings]       the published approach
     Logistic regression [pi-ratings]
     Logistic regression [form+ratings+pi]     this project's model plus pi-ratings
     Gradient-boosted trees [form+ratings+pi]
   On the matches with team news, the news shift of evaluate_news.py (Absence Impact Score, LLM
   prompt v2) is then added on top of these bases, to see whether the news helps a stronger model.
   The trees are scikit-learn's HistGradientBoostingClassifier: the same model family as the XGBoost
   used by Hubacek et al., deterministic, and available wherever scikit-learn is.

2. Team news in money terms
   football-data.co.uk's average pre-match prices are collected a day or two before kickoff, close to
   when the Guardian's predicted line-ups appear; the closing prices are taken at kickoff. Backing the
   side with fewer absences at the pre-match price, does the price then move our way? This
   closing-line value (CLV) is the usual test of betting skill: it measures the market's own later
   verdict, so it is far less noisy than results. Flat 1-unit returns at the average and at the best
   available pre-match price are reported too, and the same for the project's forecasts.

Run:     python src/published_benchmarks.py        (about a minute; no downloads, no Ollama)
Outputs: results/published_benchmarks.csv, results/published_benchmark_predictions.csv,
         results/published_news_shift.csv, results/news_clv.csv, results/betting_backtest.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import evaluate_news as EN
import evaluate_walk_forward as W
import metrics as M
from config import CFG, RESULTS_DIR, SEED, set_seed
from match_table import DC_COLS, ELO_COLS, FORM_COLS, MATCH_TABLE, load_matches

warnings.filterwarnings("ignore", category=UserWarning)

OUT = ["home", "draw", "away"]
N_BOOT = CFG["evaluation"]["bootstrap_samples"]
WF_PRED = os.path.join(RESULTS_DIR, "walk_forward_predictions.csv")
OURS = "Logistic regression [form+ratings]"          # the project's statistics model
REFERENCE = "Bookmaker (pre-match)"

# pi-ratings with the standard parameters (also the defaults of the piratings R package)
PI_LAMBDA, PI_GAMMA, PI_B, PI_C = 0.035, 0.7, 10.0, 3.0
PI_COLS = ["pi_home_home", "pi_home_away", "pi_away_home", "pi_away_away", "pi_expected_gd"]
RATING_COLS = FORM_COLS + ELO_COLS + DC_COLS[:3]

LR_MAKE, LR_GRID = W.MODELS["Logistic regression"]


def gbt(params):
    depth, n_trees = params
    return HistGradientBoostingClassifier(max_depth=depth, learning_rate=0.05, max_iter=n_trees,
                                          l2_regularization=1.0, min_samples_leaf=20, random_state=SEED)


GBT_GRID = [(depth, n) for depth in (1, 2, 3) for n in (20, 50, 100, 200)]   # tree depth x number of trees


MODELS = {
    "Gradient-boosted trees [pi-ratings]": (gbt, GBT_GRID, PI_COLS),
    "Logistic regression [pi-ratings]": (LR_MAKE, LR_GRID, PI_COLS),
    "Logistic regression [form+ratings+pi]": (LR_MAKE, LR_GRID, RATING_COLS + PI_COLS),
    "Gradient-boosted trees [form+ratings+pi]": (gbt, GBT_GRID, RATING_COLS + PI_COLS),
}
PUBLISHED = "Gradient-boosted trees [pi-ratings]"
COMBINED = "Logistic regression [form+ratings+pi]"


# ---------------------------------------------------------------------------
# pi-ratings
# ---------------------------------------------------------------------------

def pi_expected_gd(rating, b=PI_B, c=PI_C):
    """Goal difference a rating stands for: sign(r) * (b^(|r|/c) - 1)."""
    return np.sign(rating) * (b ** (np.abs(rating) / c) - 1.0)


def pi_update(r_home, r_away, home_goals, away_goals, lam=PI_LAMBDA, gamma=PI_GAMMA, c=PI_C):
    """One match. r_home / r_away are [home rating, away rating] lists of the two teams, changed in
    place. Returns the expected goal difference (home minus away) used before the match."""
    expected = pi_expected_gd(r_home[0]) - pi_expected_gd(r_away[1])
    observed = home_goals - away_goals
    psi = c * np.log10(1.0 + abs(observed - expected))
    psi_home = psi if observed > expected else -psi
    psi_away = psi if observed < expected else -psi
    new = r_home[0] + psi_home * lam            # home team: home rating, then away rating follows
    r_home[1] += (new - r_home[0]) * gamma
    r_home[0] = new
    new = r_away[1] + psi_away * lam            # away team: away rating, then home rating follows
    r_away[0] += (new - r_away[1]) * gamma
    r_away[1] = new
    return expected


def pi_ratings(matches):
    """Pre-match pi-ratings for every match (each row uses earlier matches only).

    Every team has a home and an away rating, in goal-difference units, starting at 0. A team that
    joins the league starts at the average ratings of the teams that left it after the previous
    season, as promoted teams usually take the place of relegated ones."""
    teams = matches.groupby("Season").apply(lambda g: set(g["HomeTeam"]) | set(g["AwayTeam"]))
    ratings = {}
    rows = np.zeros((len(matches), len(PI_COLS)))
    season = None
    for i, row in enumerate(matches.itertuples(index=False)):
        if row.Season != season:
            prev, season = season, row.Season
            joiners = teams[season] - (teams[prev] if prev is not None else set())
            leavers = [t for t in (teams[prev] - teams[season] if prev is not None else []) if t in ratings]
            start = (np.mean([ratings[t] for t in leavers], axis=0).tolist() if leavers else [0.0, 0.0])
            for t in joiners:
                ratings[t] = list(start)
        rh, ra = ratings[row.HomeTeam], ratings[row.AwayTeam]
        before = [rh[0], rh[1], ra[0], ra[1]]
        expected = pi_update(rh, ra, row.FTHG, row.FTAG)
        rows[i] = before + [expected]
    return pd.DataFrame(rows, index=matches.index, columns=PI_COLS)


# ---------------------------------------------------------------------------
# 1. the published approach, walk-forward on the project's test matches
# ---------------------------------------------------------------------------

def published_walk_forward(table, wf):
    seasons = sorted(table["Season"].unique())
    test_seasons = seasons[CFG["evaluation"]["min_train_seasons"]:]
    preds, chosen = [], []
    for S in test_seasons:
        test = table[(table["Season"] == S) & table.index.isin(wf.index)]
        train = table[table["Season"] < S]
        val_season = train["Season"].max()
        fold = pd.DataFrame({"Season": S, "target": test["target"]}, index=test.index)
        for name, (make, grid, cols) in MODELS.items():
            tr = train.dropna(subset=cols)
            inner, val = tr[tr["Season"] < val_season], tr[tr["Season"] == val_season]
            model, best = W.fit_select(make, grid, inner[cols], inner["target"], val[cols], val["target"],
                                       tr[cols], tr["target"])
            p = model.predict_proba(test[cols])
            for j, o in enumerate(OUT):
                fold[f"{name}|{o}"] = p[:, j]
            chosen.append({"test_season": S, "model": name, "chosen_hyperparameter": str(best),
                           "train_matches": len(tr)})
        preds.append(fold)
        print(f"  test season {S}-{str(S + 1)[-2:]}: {len(test)} matches")
    return pd.concat(preds), pd.DataFrame(chosen)


def summarise(pred, names):
    y = pred["target"].to_numpy().astype(int)
    ref = M.rps_per_match(y, W.probs(pred, REFERENCE))
    ours = M.rps_per_match(y, W.probs(pred, OURS))
    rows = []
    for name in names:
        p = W.probs(pred, name)
        rps = M.rps_per_match(y, p)
        s = M.summarise(y, p)
        s["rps_ci_low"], s["rps_ci_high"] = M.bootstrap_ci(rps, N_BOOT, SEED)
        s["gap_to_bookmaker"] = float((rps - ref).mean())
        s["gap_ci_low"], s["gap_ci_high"] = M.bootstrap_ci(rps - ref, N_BOOT, SEED)
        s["change_vs_project_model"] = float((rps - ours).mean())
        s["change_ci_low"], s["change_ci_high"] = M.bootstrap_ci(rps - ours, N_BOOT, SEED)
        rows.append({"predictor": name, **s})
    return pd.DataFrame(rows).sort_values("rps").reset_index(drop=True)


def news_on_top(base_pred):
    """The news shift of evaluate_news.py (AIS, LLM prompt v2) on top of the new bases."""
    d, feature_sets, _ = EN.load()
    d = d.join(base_pred.drop(columns=["Season", "target"]), how="inner")
    seasons = sorted(d["Season"].unique())
    rows = []
    for base in (PUBLISHED, COMBINED, OURS):
        cols = [f"{base}|{o}" for o in OUT]
        p = np.clip(d[cols].to_numpy(dtype=float), 1e-6, 1)
        logp = np.log(p / p.sum(axis=1, keepdims=True))
        X = EN.score_matrix(d, "ais_llm", feature_sets)
        y = d["target"].to_numpy().astype(int)
        s_all = d["Season"].to_numpy()
        base_p, news_p, keep = [], [], []
        for S in seasons[1:]:
            tr, te = s_all < S, s_all == S
            model = EN.fit_tuned(logp[tr], X[tr], y[tr], s_all[tr])
            news_p.append(model.predict_proba(logp[te], X[te]))
            base_p.append(np.exp(logp[te]))
            keep.append(np.where(te)[0])
        idx = np.concatenate(keep)
        yt = y[idx]
        r0 = M.rps_per_match(yt, np.vstack(base_p))
        r1 = M.rps_per_match(yt, np.vstack(news_p))
        lo, hi = M.bootstrap_ci(r1 - r0, N_BOOT, SEED)
        rows.append({"base": base, "n": len(idx), "rps_base": float(r0.mean()), "rps_with_news": float(r1.mean()),
                     "rps_change": float((r1 - r0).mean()), "ci_low": lo, "ci_high": hi,
                     "verdict": "helps" if hi < 0 else ("hurts" if lo > 0 else "no clear effect")})
    return pd.DataFrame(rows), d, feature_sets


# ---------------------------------------------------------------------------
# 2. money terms: closing-line value of the team news, and betting backtests
# ---------------------------------------------------------------------------

def flat_bets(won, odds):
    """Profit per 1-unit bet, bootstrap interval of the mean."""
    profit = np.where(won, odds - 1.0, -1.0)
    lo, hi = M.bootstrap_ci(profit, N_BOOT, SEED)
    return float(profit.mean()), lo, hi


def closing_line_value(q_open, q_close):
    """How much more likely the market made our side between our price and kickoff: q_close/q_open - 1
    (margin-free probabilities). Positive = the price shortened after the bet, i.e. the market agreed."""
    return q_close / q_open - 1.0


def news_clv(d, odds, feature_sets):
    """Back the side with fewer absences when the gap reaches a threshold."""
    d = d.join(odds, how="inner")
    q_open = d[[f"market_open_{o}" for o in OUT]].to_numpy()
    q_close = d[[f"market_close_{o}" for o in OUT]].to_numpy()
    avg = d[["AvgH", "AvgD", "AvgA"]].to_numpy()
    best = d[["MaxH", "MaxD", "MaxA"]].to_numpy()
    y = d["target"].to_numpy().astype(int)
    rows = []

    def add(label, variant, threshold, side, mask):
        idx = np.where(mask)[0]
        s = side[idx]
        clv = closing_line_value(q_open[idx, s], q_close[idx, s])
        c_lo, c_hi = M.bootstrap_ci(clv, N_BOOT, SEED)
        won = y[idx] == s
        r_avg, a_lo, a_hi = flat_bets(won, avg[idx, s])
        r_best, b_lo, b_hi = flat_bets(won, best[idx, s])
        rows.append({"strategy": label, "news_score": variant, "threshold": threshold, "bets": len(idx),
                     "clv": float(clv.mean()), "clv_ci_low": c_lo, "clv_ci_high": c_hi,
                     "share_price_shortened": float((clv > 0).mean()), "won": float(won.mean()),
                     "roi_avg_odds": r_avg, "roi_avg_ci_low": a_lo, "roi_avg_ci_high": a_hi,
                     "roi_best_odds": r_best, "roi_best_ci_low": b_lo, "roi_best_ci_high": b_hi})

    add("Reference: back the home side in every match", "none", 0.0, np.zeros(len(d), int), np.ones(len(d), bool))
    for variant in ("counts", "ais_rules", "ais_llm", "ais_llmv1"):
        gap = EN.score_matrix(d, variant, feature_sets)[:, 0]     # away minus home: > 0 favours home
        side = np.where(gap > 0, 0, 2)
        for t in (0.5, 1.0, 1.5):
            add("Back the side with fewer absences", variant, t, side, np.abs(gap) >= t)
    return pd.DataFrame(rows)


def backtest(pred, odds):
    """Flat 1-unit bets on the 1,495 test matches."""
    d = pred.join(odds, how="inner")
    y = d["target"].to_numpy().astype(int)
    avg = d[["AvgH", "AvgD", "AvgA"]].to_numpy()
    best = d[["MaxH", "MaxD", "MaxA"]].to_numpy()
    rows = []

    def add(label, prices, pick, mask=None):
        idx = np.arange(len(d)) if mask is None else np.where(mask)[0]
        r, lo, hi = flat_bets(y[idx] == pick[idx], prices[idx, pick[idx]])
        rows.append({"strategy": label, "bets": len(idx), "won": float((y[idx] == pick[idx]).mean()),
                     "roi": r, "roi_ci_low": lo, "roi_ci_high": hi})

    market = W.probs(d, REFERENCE)
    add("Back the bookmakers' favourite, average odds", avg, market.argmax(1))
    for name, label in ((OURS, "the project's model"), (PUBLISHED, "the published approach")):
        p = W.probs(d, name)
        add(f"Back {label}'s pick, average odds", avg, p.argmax(1))
        for prices, where in ((avg, "average odds"), (best, "best odds")):
            ev = p * prices - 1
            add(f"Value bets with {label}, {where}", prices, ev.argmax(1), ev.max(1) > 0)
    close = W.probs(d, "Bookmaker (closing)")
    for prices, where in ((avg, "average pre-match odds"), (best, "best pre-match odds")):
        ev = close * prices - 1
        add(f"Benchmark: value bets with closing-odds probabilities, {where}", prices, ev.argmax(1), ev.max(1) > 0)
    return pd.DataFrame(rows)


def main():
    set_seed()
    table = pd.read_csv(MATCH_TABLE, index_col="match_id")
    matches = load_matches()
    assert len(matches) == len(table) and (matches["HomeTeam"].values == table["HomeTeam"].values).all(), \
        "match_table.csv is out of date: run src/evaluate_walk_forward.py first"
    table = table.join(pi_ratings(matches))
    wf = pd.read_csv(WF_PRED, index_col=0)

    print("Published approach, walk-forward:")
    new_pred, chosen = published_walk_forward(table, wf)
    pred = wf.join(new_pred.drop(columns=["Season", "target"]), how="inner")
    names = [REFERENCE, "Bookmaker (closing)", OURS, "Dixon-Coles", "Elo"] + list(MODELS)
    summary = summarise(pred, names)

    print("Team news on top of the new bases:")
    shift, d, feature_sets = news_on_top(new_pred)

    odds = matches[["AvgH", "AvgD", "AvgA", "MaxH", "MaxD", "MaxA"]]
    clv = news_clv(d, odds, feature_sets)
    bets = backtest(pred, odds)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary.to_csv(os.path.join(RESULTS_DIR, "published_benchmarks.csv"), index=False)
    new_pred.join(chosen.pivot(index="test_season", columns="model", values="chosen_hyperparameter"), on="Season") \
        .to_csv(os.path.join(RESULTS_DIR, "published_benchmark_predictions.csv"))
    shift.to_csv(os.path.join(RESULTS_DIR, "published_news_shift.csv"), index=False)
    clv.to_csv(os.path.join(RESULTS_DIR, "news_clv.csv"), index=False)
    bets.to_csv(os.path.join(RESULTS_DIR, "betting_backtest.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\nRPS on the walk-forward test matches (lower is better):")
    print(summary[["predictor", "n", "rps", "rps_ci_low", "rps_ci_high", "accuracy", "gap_to_bookmaker",
                   "change_vs_project_model", "change_ci_low", "change_ci_high"]].round(4).to_string(index=False))
    print("\nTeam news (AIS, LLM v2) on top of each base:")
    print(shift.round(5).to_string(index=False))
    print("\nClosing-line value of backing the side with fewer absences:")
    print(clv[["news_score", "threshold", "bets", "clv", "clv_ci_low", "clv_ci_high", "share_price_shortened",
               "roi_avg_odds", "roi_best_odds"]].round(4).to_string(index=False))
    print("\nFlat-stake backtest:")
    print(bets.round(4).to_string(index=False))
    print(f"\nSaved results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
