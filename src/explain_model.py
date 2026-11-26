"""Explaining the final model, checking its calibration, and exporting it for the app.

Final model = the statistics model (logistic regression on form + Elo + Dixon-Coles, as in
evaluate_walk_forward.py) plus the team-news adjustment from evaluate_news.py (Absence Impact
Score from the LLM v2 extraction; the rule-based score if LLM scores are missing).

SHAP values. For a linear model they are exact and need no sampling: the SHAP value of
feature j on a class's log-odds is  coef_j * (x_j - mean of x_j in the training data).
They are reported on the HOME-vs-AWAY log-odds (home-win logit minus away-win logit), so a
positive value pushes the forecast towards a home win and the values plus the baseline add up
exactly to log(P(home) / P(away)). Correlated features (the four Elo columns, the three
Dixon-Coles probabilities) share credit between them, so they are also summed into groups.
The team-news adjustment adds one more additive term on the same scale.

All explanations and calibration curves are out-of-sample: each test season is explained with
the model trained on earlier seasons only (the same walk-forward folds as the evaluation).

Run:     python src/explain_model.py
Outputs: models/final_model.json   portable model for the API (no pickle: coefficients + scaling)
         results/shap_features.csv, shap_groups.csv, shap_example.csv, calibration_final.csv,
         shap_values.csv (per test match, for the web app)
         assets/shap_global.png, shap_example.png, calibration_final.png
"""
import json
import os
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import evaluate_news as E
import metrics as M
from config import ASSETS_DIR, MODELS_DIR, PROCESSED_DIR, RESULTS_DIR, set_seed
from evaluate_walk_forward import EVAL_CFG, FEATURE_SETS, MODELS, fit_select, market_labels
from match_table import DC_COLS, FORM_COLS, MATCH_TABLE

warnings.filterwarnings("ignore", category=UserWarning)

OUT = ["home", "draw", "away"]
FEATURES = FEATURE_SETS["form+ratings"]
STATS = E.STATS_MODEL
FINAL_MODEL_PATH = os.path.join(MODELS_DIR, "final_model.json")
NEWS_GROUP = "Team news (absences)"
GROUP_ORDER = ["Elo ratings", "Dixon-Coles model", "Home team form", "Away team form", NEWS_GROUP]

READABLE = {
    "elo_home": "Home Elo rating", "elo_away": "Away Elo rating", "elo_diff": "Elo difference",
    "elo_home_win_exp": "Elo home-win expectation", "dc_home": "Dixon-Coles P(home)",
    "dc_draw": "Dixon-Coles P(draw)", "dc_away": "Dixon-Coles P(away)",
}


def readable(col):
    if col in READABLE:
        return READABLE[col]
    side, rest = col.split("_", 1)
    return f"{side.capitalize()}: {rest.replace('_', ' ')}"


def group_of(col):
    if col.startswith("elo_"):
        return "Elo ratings"
    if col.startswith("dc_"):
        return "Dixon-Coles model"
    return "Home team form" if col.startswith("home_") else "Away team form"


# ---------------------------------------------------------------------------
# the model in portable form
# ---------------------------------------------------------------------------

class FinalModel:
    """Statistics model + team-news shift, stored as plain numbers (models/final_model.json)."""

    def __init__(self, spec):
        self.spec = spec
        self.features = spec["features"]
        self.mean = np.array(spec["scaler_mean"])
        self.scale = np.array(spec["scaler_scale"])
        self.coef = np.array(spec["coef"])            # 3 x features, rows = home, draw, away
        self.intercept = np.array(spec["intercept"])
        self.news = spec.get("news")

    @classmethod
    def from_sklearn(cls, model, features, extra=None):
        sc, lr = model[0], model[-1]
        order = [list(lr.classes_).index(k) for k in (0, 1, 2)]
        spec = {"features": list(features), "scaler_mean": sc.mean_.tolist(), "scaler_scale": sc.scale_.tolist(),
                "coef": lr.coef_[order].tolist(), "intercept": lr.intercept_[order].tolist(),
                "groups": {f: group_of(f) for f in features}}
        spec.update(extra or {})
        return cls(spec)

    @classmethod
    def load(cls, path=FINAL_MODEL_PATH):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def save(self, path=FINAL_MODEL_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.spec, f, indent=1)

    def _z(self, X):
        X = np.asarray(X, dtype=float).reshape(-1, len(self.features))
        return (X - self.mean) / self.scale

    def news_shift(self, ais_gap):
        """s in  logit(home) += s, logit(away) -= s;  ais_gap = away minus home Absence Impact Score."""
        if not self.news or ais_gap is None:
            return 0.0
        return float(self.news["effect_per_unit"] * ais_gap)

    def predict(self, X, ais_gap=None):
        L = self._z(X) @ self.coef.T + self.intercept
        L = L + np.outer(np.atleast_1d(self.news_shift(ais_gap)), E.SHIFT)
        L -= L.max(axis=1, keepdims=True)
        p = np.exp(L)
        return p / p.sum(axis=1, keepdims=True)

    def explain(self, x, ais_gap=None, top=3):
        """Home-vs-away log-odds contributions for one match: baseline + feature SHAP values + news term."""
        w = self.coef[0] - self.coef[2]
        contrib = (self._z(x)[0] * w)
        out = pd.DataFrame({"feature": self.features, "contribution": contrib})
        out["group"] = out["feature"].map(group_of)
        groups = out.groupby("group")["contribution"].sum()
        news = 2 * self.news_shift(ais_gap)
        if news:
            groups[NEWS_GROUP] = news
        drivers = groups.reindex(groups.abs().sort_values(ascending=False).index)[:top]
        return {"baseline": float(self.intercept[0] - self.intercept[2]), "groups": groups.to_dict(),
                "top_drivers": [{"driver": g, "logodds": round(float(v), 3),
                                 "favours": "home" if v > 0 else "away"} for g, v in drivers.items()],
                "features": out.sort_values("contribution", key=abs, ascending=False)}


def linear_shap(model, X):
    """Exact SHAP values (home-vs-away log-odds) of a StandardScaler + LogisticRegression pipeline."""
    m = FinalModel.from_sklearn(model, X.columns)
    z = m._z(X.to_numpy())
    w = m.coef[0] - m.coef[2]
    return pd.DataFrame(z * w, index=X.index, columns=X.columns), float(m.intercept[0] - m.intercept[2])


# ---------------------------------------------------------------------------
# out-of-sample explanations (walk-forward folds)
# ---------------------------------------------------------------------------

def load_table():
    return pd.read_csv(MATCH_TABLE, index_col="match_id", parse_dates=["Date"])


def fit_stats_model(train):
    """Same procedure as evaluate_walk_forward.py: C chosen on the last training season."""
    make, grid = MODELS["Logistic regression"]
    tr = train.dropna(subset=FEATURES)
    val_season = tr["Season"].max()
    inner, val = tr[tr["Season"] < val_season], tr[tr["Season"] == val_season]
    return fit_select(make, grid, inner[FEATURES], inner["target"], val[FEATURES], val["target"],
                      tr[FEATURES], tr["target"])


def walk_forward_shap(table):
    seasons = sorted(table["Season"].unique())
    market_cols = [f"{lab}_{o}" for lab in market_labels() for o in OUT]
    eval_mask = table[FORM_COLS + DC_COLS[:3] + market_cols].notna().all(axis=1)
    shap, base, probs = [], {}, []
    for S in seasons[EVAL_CFG["min_train_seasons"]:]:
        test = table[(table["Season"] == S) & eval_mask]
        model, C = fit_stats_model(table[table["Season"] < S])
        s, b = linear_shap(model, test[FEATURES])
        shap.append(s)
        base.update({i: b for i in test.index})
        probs.append(pd.DataFrame(model.predict_proba(test[FEATURES]), index=test.index, columns=OUT))
        print(f"  test season {S}-{str(S + 1)[-2:]}: {len(test)} matches explained (C = {C})")
    shap, probs = pd.concat(shap), pd.concat(probs)
    base = pd.Series(base).reindex(shap.index)
    # exactness check: baseline + SHAP values = log(P(home) / P(away))
    gap = (base + shap.sum(axis=1) - np.log(probs["home"] / probs["away"])).abs().max()
    assert gap < 1e-6, f"SHAP values do not add up (max error {gap})"
    return shap, base, probs


def news_term(pred, variant):
    """Team-news contribution on the home-vs-away log-odds, from the walk-forward predictions."""
    adj = np.log(pred[f"stats:{variant}|home"] / pred[f"stats:{variant}|away"])
    raw = np.log(pred["stats:none|home"] / pred["stats:none|away"])
    return adj - raw


# ---------------------------------------------------------------------------
# charts
# ---------------------------------------------------------------------------
INK, INK_2, MUTED, GRID = E.INK, E.INK_2, E.MUTED, E.GRID
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"


def plot_global(groups, feats, n, path):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    for ax in axes:
        E._style(ax)
    g = groups.set_index("group").reindex(GROUP_ORDER).dropna()
    y = np.arange(len(g))[::-1]
    axes[0].barh(y, g["mean_abs_logodds"], color=[GREEN if i == NEWS_GROUP else BLUE for i in g.index], height=0.6)
    axes[0].set_yticks(y, g.index, fontsize=10, color=INK)
    for yi, v in zip(y, g["mean_abs_logodds"]):
        axes[0].annotate(f"{v:.3f}", (v, yi), xytext=(4, 0), textcoords="offset points", va="center",
                         fontsize=9, color=INK_2)
    axes[0].set_title("Feature groups", loc="left", fontsize=11, color=INK, fontweight="bold")
    f = feats.head(12)
    y = np.arange(len(f))[::-1]
    axes[1].barh(y, f["mean_abs_logodds"], color=BLUE, height=0.6)
    axes[1].set_yticks(y, [readable(c) for c in f["feature"]], fontsize=9.5, color=INK)
    axes[1].set_title("Top 12 single features", loc="left", fontsize=11, color=INK, fontweight="bold")
    for ax in axes:
        ax.set_xlabel("Mean |SHAP value| on home-vs-away log-odds", color=INK_2, fontsize=9)
    fig.suptitle(f"What drives the forecasts? Out-of-sample SHAP values, {n} test matches with team news "
                 "(2023-24 to 2025-26)\nCorrelated features share credit, so the groups (left) are the fairer summary",
                 x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_example(ex, path):
    """Waterfall of the home-vs-away log-odds for one match."""
    steps = ex["steps"]
    fig, ax = plt.subplots(figsize=(9.5, 0.62 * (len(steps) + 2) + 1.6))
    E._style(ax)
    labels, starts, widths, colors = [], [], [], []
    run = ex["baseline"]
    labels.append("Baseline (average match)")
    starts.append(0)
    widths.append(run)
    colors.append(MUTED)
    for name, v in steps:
        labels.append(name)
        starts.append(run)
        widths.append(v)
        colors.append(GREEN if name == NEWS_GROUP else (BLUE if v > 0 else ORANGE))
        run += v
    labels.append("Forecast")
    starts.append(0)
    widths.append(run)
    colors.append(INK)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, widths, left=starts, color=colors, height=0.6)
    for yi, s0, w in zip(y, starts, widths):
        ax.annotate(f"{w:+.2f}", (max(s0, s0 + w), yi), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_yticks(y, labels, fontsize=10, color=INK)
    ax.set_xlabel("Home-vs-away log-odds  (right = towards a home win, left = towards an away win)",
                  color=INK_2, fontsize=9)
    p0, p1 = ex["p_without_news"], ex["p_with_news"]
    ax.set_title(f"{ex['home']} v {ex['away']}, {ex['date']} (result {ex['result']})", loc="left",
                 fontsize=12, color=INK, fontweight="bold", pad=34)
    ax.text(0, 1.02, f"Without news: home {p0[0]:.0%}, draw {p0[1]:.0%}, away {p0[2]:.0%}   ->   "
            f"with news: home {p1[0]:.0%}, draw {p1[1]:.0%}, away {p1[2]:.0%}\n{ex['news_text']}",
            transform=ax.transAxes, fontsize=8.5, color=INK_2, va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(pred, series, path):
    y = pred["target"].to_numpy().astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for k, (ax, outcome) in enumerate(zip(axes, ["Home win", "Draw", "Away win"])):
        E._style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="Perfect calibration")
        for label, name, c in series:
            curve = M.reliability_curve(y, E.probs(pred, name), k)
            ax.plot(curve[:, 0], curve[:, 1], "-o", color=c, linewidth=2, markersize=6,
                    markeredgecolor="white", markeredgewidth=1.2, label=label)
        ax.set_xlim(0, 0.55 if k == 1 else 1.0)
        ax.set_ylim(0, 1.0)
        ax.set_title(outcome, loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.set_xlabel("Forecast probability", color=INK_2)
    axes[0].set_ylabel("Observed frequency", color=INK_2)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle(f"Calibration of the final models on {len(y)} test matches with team news "
                 "(bins with at least 15 matches)", x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------

def key_absentees(detail, min_share=0.5):
    """'Saka (injured, 95% mins); ...' -> ['Saka'] for players with >= min_share of recent minutes."""
    out = []
    for name, status, share, _pos in re.findall(r"([^;()]+?) \((\w+), (\d+)% mins(?:, (\w+))?\)", str(detail)):
        if int(share) >= 100 * min_share:
            out.append(f"{name.strip()}" + (" (doubtful)" if status == "doubtful" else ""))
    return out


def main():
    set_seed()
    for d in (RESULTS_DIR, ASSETS_DIR, MODELS_DIR):
        os.makedirs(d, exist_ok=True)
    table = load_table()

    print("Out-of-sample SHAP values for the statistics model:")
    shap, base, probs = walk_forward_shap(table)
    wf = pd.read_csv(E.WF_PRED, index_col=0)
    ref = wf.loc[probs.index, [f"{STATS}|{o}" for o in OUT]].to_numpy()
    print(f"  max difference to the evaluation's predictions: {np.abs(probs.to_numpy() - ref).max():.2e}")

    # team news: the walk-forward second stage from evaluate_news.py
    d, feature_sets, _ = E.load()
    variant = "ais_llm" if "ais_llm" in feature_sets else "ais_rules"
    pred = pd.read_csv(os.path.join(RESULTS_DIR, "news_eval_predictions.csv"), index_col=0)
    news = news_term(pred, variant)
    covered = pred.index

    # global importance on the matches with team news (both sources comparable there)
    contrib = shap.loc[covered]
    by_group = contrib.T.groupby(contrib.columns.map(group_of)).sum().T
    by_group[NEWS_GROUP] = news
    gap = pd.Series(E.score_matrix(d.loc[covered], variant, feature_sets)[:, 0], index=covered)
    big = gap.abs() >= 1.5
    groups = pd.DataFrame({"group": by_group.columns,
                           "mean_abs_logodds": by_group.abs().mean().to_numpy(),
                           "mean_abs_logodds_big_gap": by_group[big].abs().mean().to_numpy()})
    groups["share_pct"] = 100 * groups["mean_abs_logodds"] / groups["mean_abs_logodds"].sum()
    groups = groups.set_index("group").reindex(GROUP_ORDER).reset_index()
    feats = pd.DataFrame({"feature": shap.columns, "group": shap.columns.map(group_of),
                          "mean_abs_logodds": shap.loc[covered].abs().mean().to_numpy(),
                          "mean_abs_logodds_all_tests": shap.abs().mean().to_numpy()}
                         ).sort_values("mean_abs_logodds", ascending=False)

    # one worked example: the 2025-26 match where the news moved the forecast most
    latest = pred[pred["Season"] == pred["Season"].max()].index
    mid = news.loc[latest].abs().idxmax()
    row = table.loc[mid]
    gsum = by_group.loc[mid].drop(NEWS_GROUP)
    steps = [(g, float(gsum[g])) for g in gsum.abs().sort_values(ascending=False).index] + \
            [(NEWS_GROUP, float(news.loc[mid]))]
    tn = pd.read_csv(E.NEWS_FEATS)
    tn = tn[tn["match_id"] == mid].set_index("side")
    out_txt = []
    for side, team in (("home", row["HomeTeam"]), ("away", row["AwayTeam"])):
        players = key_absentees(tn.loc[side, "absent_detail"]) if side in tn.index else []
        out_txt.append(f"{team} missing: {', '.join(players) if players else 'no regular starters'}")
    prefix = {"ais_llm": "llm_", "ais_rules": ""}[variant]
    ais = {s: float(tn.loc[s, f"{prefix}ais_minutes"]) for s in ("home", "away")}
    ex = {"match_id": int(mid), "home": row["HomeTeam"], "away": row["AwayTeam"],
          "date": pd.Timestamp(row["Date"]).strftime("%d %b %Y"),
          "result": f"{int(row['FTHG'])}-{int(row['FTAG'])}", "baseline": float(base.loc[mid]), "steps": steps,
          "p_without_news": E.probs(pred.loc[[mid]], "stats:none")[0],
          "p_with_news": E.probs(pred.loc[[mid]], f"stats:{variant}")[0],
          "news_text": f"{'; '.join(out_txt)} (Absence Impact Score home {ais['home']:.2f}, away {ais['away']:.2f})"}
    example = pd.DataFrame([{"step": "Baseline (average match)", "logodds": ex["baseline"]}]
                           + [{"step": s, "logodds": v} for s, v in steps]
                           + [{"step": "Forecast", "logodds": ex["baseline"] + sum(v for _, v in steps)}])
    example.insert(0, "match", f"{ex['home']} v {ex['away']} {ex['date']}")

    # calibration of the final candidates on the same matches
    series = [("Bookmaker pre-match", "market:none", BLUE), ("Statistics model", "stats:none", ORANGE),
              ("Statistics + team news", f"stats:{variant}", GREEN)]
    y = pred["target"].to_numpy().astype(int)
    calib = []
    for label, name, _ in series:
        p = E.probs(pred, name)
        s = M.summarise(y, p)
        calib.append({"model": label, "n": len(y), "ece": M.classwise_ece(y, p), "rps": s["rps"],
                      "log_loss": s["log_loss"],
                      **{f"mean_forecast_{o}": p[:, j].mean() for j, o in enumerate(OUT)},
                      **{f"observed_{o}": (y == j).mean() for j, o in enumerate(OUT)}})
    calib = pd.DataFrame(calib)

    # export the final model: statistics model on all seasons + news coefficient on all covered matches
    final_lr, C = fit_stats_model(table)
    Ld, _ = E.base_inputs(d, "stats")
    shift = E.fit_tuned(Ld, E.score_matrix(d, variant, feature_sets), d["target"].to_numpy().astype(int),
                        d["Season"].to_numpy())
    trained = table.dropna(subset=FEATURES)
    final = FinalModel.from_sklearn(final_lr, FEATURES, extra={
        "name": "Statistics model + team news", "C": C, "trained_on_matches": len(trained),
        "seasons": [int(trained["Season"].min()), int(trained["Season"].max())],
        "news": {"variant": variant, "effect_per_unit": float(shift.effect_per_unit[0]),
                 "ridge_lambda": shift.lam, "meaning": "home-vs-away shift per unit of (away minus home) "
                 "Absence Impact Score; logit(home) += s, logit(away) -= s"}})
    final.save()
    check = final.predict(trained[FEATURES].tail(5).to_numpy())
    assert np.allclose(check, final_lr.predict_proba(trained[FEATURES].tail(5)), atol=1e-9)

    # per-match out-of-sample values for the web app (every test match; team news where covered)
    per_match = pd.concat([pd.DataFrame({"Season": table.loc[shap.index, "Season"], "baseline": base}),
                           shap.T.groupby(shap.columns.map(group_of)).sum().T[GROUP_ORDER[:-1]],
                           news.rename(NEWS_GROUP).reindex(shap.index),
                           shap.add_prefix("f:")], axis=1)
    per_match.index.name = "match_id"
    per_match.round(5).to_csv(os.path.join(RESULTS_DIR, "shap_values.csv"))

    for name, df, digits in (("shap_features", feats, 4), ("shap_groups", groups, 4),
                             ("shap_example", example, 4), ("calibration_final", calib, 4)):
        df.round(digits).to_csv(os.path.join(RESULTS_DIR, f"{name}.csv"), index=False)
    plot_global(groups, feats, len(covered), os.path.join(ASSETS_DIR, "shap_global.png"))
    plot_example(ex, os.path.join(ASSETS_DIR, "shap_example.png"))
    plot_calibration(pred, series, os.path.join(ASSETS_DIR, "calibration_final.png"))

    pd.set_option("display.width", 200)
    print(f"\nWhat drives the forecasts ({len(covered)} test matches with team news; "
          f"'big gap' = {int(big.sum())} matches with an absence gap of 1.5+ starters):")
    print(groups.round(3).to_string(index=False))
    print("\nTop single features:")
    print(feats.head(10).round(3).to_string(index=False))
    print(f"\nWorked example: {ex['home']} v {ex['away']}, {ex['date']} ({ex['result']})")
    print(example.round(3).to_string(index=False))
    print("  " + ex["news_text"])
    print("\nCalibration on the same matches:")
    print(calib.round(4).to_string(index=False))
    print(f"\nFinal model: C = {C}, trained on {len(trained)} matches; team-news effect "
          f"{final.news['effect_per_unit']:+.3f} log-odds per starter (ridge {shift.lam}). Saved {FINAL_MODEL_PATH}")


if __name__ == "__main__":
    main()
