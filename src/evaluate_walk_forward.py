"""Walk-forward (season-by-season) evaluation of every predictor.

For each test season S (from the third season in the data onwards):
  - models are trained on all seasons before S only;
  - hyperparameters are chosen on the last of those seasons (validation), then the
    model is refitted on all earlier seasons;
  - every predictor is scored on the same matches of season S.

Predictors
  - Bookmaker, pre-match and closing odds (margin removed)  -> the bar to beat
  - Dixon-Coles goals model, Elo rating (+ logistic link)   -> strength baselines
  - Class frequencies                                       -> zero-skill floor
  - Logistic regression, random forest, gradient boosting, XGBoost (if installed),
    each on three feature sets: the 16 form features; form + Elo + Dixon-Coles;
    and form + ratings + dynamic style (style_vectors.py).
The static tactical PCA features are NOT used: check_leakage.py shows they leak
for matches before the training cut-off date. The dynamic style map that replaces
them is refitted in every fold on that fold's training seasons only.
The style ablation (results/style_ablation.csv) answers: does playing style add
anything once strength is known?

Metrics: RPS (primary), log-loss, Brier, accuracy, calibration error (ECE), with
bootstrap 95% intervals and paired bootstrap intervals for the gap to the bookmaker.

Run:  python src/evaluate_walk_forward.py
Outputs: data/processed/match_table.csv, results/walk_forward_*.csv, assets/walk_forward_*.png
"""
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import metrics as M
from config import ASSETS_DIR, CFG, RESULTS_DIR, SEED, set_seed
from match_table import DC_COLS, ELO_COLS, FORM_COLS, MATCH_TABLE, build_match_table
from style_vectors import MATCH_STYLE_COLS, StyleModel, style_match_features, team_rows

try:
    from xgboost import XGBClassifier
except ImportError:  # XGBoost is optional here
    XGBClassifier = None

warnings.filterwarnings("ignore", category=UserWarning)

EVAL_CFG = CFG["evaluation"]
OUT = ["home", "draw", "away"]
REFERENCE = "Bookmaker (pre-match)"

FEATURE_SETS = {
    "form": FORM_COLS,
    "form+ratings": FORM_COLS + ELO_COLS + DC_COLS[:3],
    "form+ratings+style": FORM_COLS + ELO_COLS + DC_COLS[:3] + MATCH_STYLE_COLS,
}

MODELS = {
    "Logistic regression": (
        lambda c: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000)),
        [0.001, 0.003, 0.01, 0.03, 0.1, 1.0]),
    "Random forest": (
        lambda d: RandomForestClassifier(n_estimators=300, max_depth=d, min_samples_leaf=5,
                                         random_state=SEED, n_jobs=-1),
        [2, 3, 4, 6, 8]),
    "Gradient boosting": (
        lambda d: GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=d,
                                             subsample=0.8, random_state=SEED),
        [1, 2, 3]),
}
if XGBClassifier is not None:
    MODELS["XGBoost"] = (
        lambda d: XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=d, subsample=0.8,
                                colsample_bytree=0.8, eval_metric="mlogloss", random_state=SEED),
        [1, 2, 3])


def load_table():
    """Always rebuild the match table so it reflects the current config.yaml (takes ~15 s)."""
    table = build_match_table()
    table.to_csv(MATCH_TABLE)
    return table


def market_labels():
    return {label: f"Bookmaker ({'pre-match' if label.endswith('open') else 'closing'})"
            for label in EVAL_CFG["market_odds"].values()}


def fit_select(make, grid, X_tr, y_tr, X_val, y_val, X_all, y_all):
    """Pick the hyperparameter with the best validation log-loss, then refit on all training data."""
    scores = []
    for g in grid:
        model = make(g).fit(X_tr, y_tr)
        scores.append(M.log_loss_per_match(y_val, model.predict_proba(X_val)).mean())
    best = grid[int(np.argmin(scores))]
    return make(best).fit(X_all, y_all), best


def walk_forward(table):
    seasons = sorted(table["Season"].unique())
    test_seasons = seasons[EVAL_CFG["min_train_seasons"]:]
    mk = market_labels()
    market_cols = [f"{lab}_{o}" for lab in mk for o in OUT]
    eval_mask = table[FORM_COLS + DC_COLS[:3] + market_cols].notna().all(axis=1)

    preds, chosen, style_info = [], [], []
    for S in test_seasons:
        test = table[(table["Season"] == S) & eval_mask]
        train = table[table["Season"] < S]
        val_season = train["Season"].max()
        fold = pd.DataFrame({"Season": S, "target": test["target"]}, index=test.index)

        def put(name, p):
            for j, o in enumerate(OUT):
                fold[f"{name}|{o}"] = p[:, j]

        # bookmaker and Dixon-Coles: probabilities straight from the data
        for lab, name in mk.items():
            put(name, test[[f"{lab}_{o}" for o in OUT]].to_numpy())
        put("Dixon-Coles", test[DC_COLS[:3]].to_numpy())

        # zero-skill floor: training-season outcome frequencies
        freq = np.bincount(train["target"].astype(int), minlength=3) / len(train)
        put("Class frequencies", np.tile(freq, (len(test), 1)))

        # Elo: rating difference -> probabilities through a logistic link fitted on training seasons
        tr = train.dropna(subset=FORM_COLS)
        elo_link = LogisticRegression(max_iter=1000).fit(tr[["elo_diff"]], tr["target"])
        put("Elo", elo_link.predict_proba(test[["elo_diff"]]))

        # dynamic style map: strength adjustment + PCA + K-Means fitted on training seasons only
        style_model = StyleModel().fit(team_rows(train))
        sf = style_match_features(pd.concat([train, test]), style_model)
        train, test = train.join(sf), test.join(sf)
        style_info.append({"test_season": S, "archetypes_k": style_model.k,
                           "silhouette": round(style_model.silhouette, 3),
                           "pc1_variance": round(style_model.pca.explained_variance_ratio_[0], 3),
                           "pc2_variance": round(style_model.pca.explained_variance_ratio_[1], 3),
                           "pc1_meaning": style_model.axis_names()[0],
                           "pc2_meaning": style_model.axis_names()[1]})

        # machine-learning models
        for fs_name, cols in FEATURE_SETS.items():
            tr = train.dropna(subset=cols)
            inner, val = tr[tr["Season"] < val_season], tr[tr["Season"] == val_season]
            for model_name, (make, grid) in MODELS.items():
                model, best = fit_select(make, grid,
                                         inner[cols], inner["target"], val[cols], val["target"],
                                         tr[cols], tr["target"])
                name = f"{model_name} [{fs_name}]"
                put(name, model.predict_proba(test[cols]))
                chosen.append({"test_season": S, "model": name, "chosen_hyperparameter": best,
                               "train_matches": len(tr)})
        preds.append(fold)
        print(f"  test season {S}-{str(S + 1)[-2:]}: {len(test)} matches, trained on seasons {seasons[0]}-{S - 1}")
    return pd.concat(preds), pd.DataFrame(chosen), pd.DataFrame(style_info)


def style_ablation(pred):
    """Paired bootstrap of the RPS change from adding style features to form + ratings."""
    y = pred["target"].to_numpy().astype(int)
    rows = []
    for model_name in MODELS:
        base, with_style = f"{model_name} [form+ratings]", f"{model_name} [form+ratings+style]"
        diff = M.rps_per_match(y, probs(pred, with_style)) - M.rps_per_match(y, probs(pred, base))
        lo, hi = M.bootstrap_ci(diff, EVAL_CFG["bootstrap_samples"], SEED)
        verdict = "helps" if hi < 0 else ("hurts" if lo > 0 else "no clear effect")
        rows.append({"model": model_name, "rps_without_style": M.rps_per_match(y, probs(pred, base)).mean(),
                     "rps_with_style": M.rps_per_match(y, probs(pred, with_style)).mean(),
                     "rps_change": diff.mean(), "ci_low": lo, "ci_high": hi, "verdict": verdict})
    return pd.DataFrame(rows)


def predictor_names(pred):
    return list(dict.fromkeys(c.split("|")[0] for c in pred.columns if "|" in c))


def probs(pred, name):
    return pred[[f"{name}|{o}" for o in OUT]].to_numpy()


def summarise(pred):
    y = pred["target"].to_numpy().astype(int)
    n_boot = EVAL_CFG["bootstrap_samples"]
    ref_rps = M.rps_per_match(y, probs(pred, REFERENCE))
    rows = []
    for name in predictor_names(pred):
        p = probs(pred, name)
        s = M.summarise(y, p)
        rps = M.rps_per_match(y, p)
        s["rps_ci_low"], s["rps_ci_high"] = M.bootstrap_ci(rps, n_boot, SEED)
        gap = rps - ref_rps
        s["rps_gap_to_bookmaker"] = float(gap.mean())
        s["gap_ci_low"], s["gap_ci_high"] = M.bootstrap_ci(gap, n_boot, SEED)
        rows.append({"predictor": name, **s})
    out = pd.DataFrame(rows).sort_values("rps").reset_index(drop=True)
    return out


def by_season(pred):
    rows = []
    for S, g in pred.groupby("Season"):
        y = g["target"].to_numpy().astype(int)
        for name in predictor_names(pred):
            s = M.summarise(y, probs(g, name))
            rows.append({"test_season": f"{S}-{str(S + 1)[-2:]}", "predictor": name,
                         **{k: s[k] for k in ("n", "rps", "log_loss", "accuracy")}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Charts (static PNGs for the report)
# ---------------------------------------------------------------------------
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
FAMILY_COLOR = {"Bookmaker": "#2a78d6", "Rating model": "#eb6834", "Machine learning": "#1baf7a",
                "Baseline": MUTED}


def family(name):
    if name.startswith("Bookmaker"):
        return "Bookmaker"
    if name in ("Dixon-Coles", "Elo"):
        return "Rating model"
    if name == "Class frequencies":
        return "Baseline"
    return "Machine learning"


def _style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_gap_to_bookmaker(summary, path):
    s = summary[summary["predictor"] != REFERENCE].sort_values("rps_gap_to_bookmaker", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(s) + 1.8))
    _style(ax)
    yy = np.arange(len(s))
    for y_i, (_, r) in zip(yy, s.iterrows()):
        c = FAMILY_COLOR[family(r["predictor"])]
        ax.plot([r["gap_ci_low"], r["gap_ci_high"]], [y_i, y_i], color=c, linewidth=2, solid_capstyle="round")
        ax.plot(r["rps_gap_to_bookmaker"], y_i, "o", color=c, markersize=8,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.text(max(r["gap_ci_high"], 0) + 0.0012, y_i, f"RPS {r['rps']:.3f}", va="center",
                fontsize=9, color=INK_2)
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_yticks(yy, s["predictor"], fontsize=10, color=INK)
    ax.set_xlabel("RPS gap to bookmaker pre-match odds (positive = worse than the bookmaker)",
                  color=INK_2, fontsize=10)
    ax.set_xlim(min(-0.006, s["gap_ci_low"].min() - 0.002), s["gap_ci_high"].max() + 0.012)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=8, label=f)
               for f, c in FAMILY_COLOR.items()]
    ax.legend(handles=handles, frameon=False, loc="upper right", fontsize=9)
    n = int(summary["n"].iloc[0])
    others = s[s["predictor"].map(family) != "Bookmaker"]
    if (others["gap_ci_high"] < 0).any():
        headline = "Some models beat the bookmaker's pre-match odds"
    elif (others["gap_ci_low"] > 0).all():
        headline = "Every statistics-based model is clearly worse than the bookmaker"
    else:
        headline = "No statistics-based model beats the bookmaker's pre-match odds"
    ax.set_title(f"Walk-forward over {n} matches. Dot = mean gap; line = paired bootstrap 95% interval",
                 loc="left", fontsize=10, color=INK_2, pad=8)
    ax.annotate(headline, xy=(0, 1), xycoords="axes fraction", xytext=(0, 26),
                textcoords="offset points", ha="left", va="bottom",
                fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(pred, summary, path):
    y = pred["target"].to_numpy().astype(int)
    ml = summary[summary["predictor"].map(family) == "Machine learning"].iloc[0]["predictor"]
    series = [(REFERENCE, "#2a78d6"), ("Dixon-Coles", "#eb6834"), (ml, "#1baf7a")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for k, (ax, outcome) in enumerate(zip(axes, ["Home win", "Draw", "Away win"])):
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="Perfect calibration")
        for name, c in series:
            curve = M.reliability_curve(y, probs(pred, name), k)
            ax.plot(curve[:, 0], curve[:, 1], "-o", color=c, linewidth=2, markersize=6,
                    markeredgecolor="white", markeredgewidth=1.2, label=name)
        ax.set_xlim(0, 0.55 if k == 1 else 1.0)
        ax.set_ylim(0, 1.0)
        ax.set_title(outcome, loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.set_xlabel("Forecast probability", color=INK_2)
    axes[0].set_ylabel("Observed frequency", color=INK_2)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Calibration: forecast vs observed frequency (bins with at least 15 matches)",
                 x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    set_seed()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)
    if XGBClassifier is None:
        print("Note: xgboost is not installed, so XGBoost is skipped (pip install -r requirements.txt).")

    table = load_table()
    print("Walk-forward evaluation")
    pred, chosen, style_info = walk_forward(table)
    summary = summarise(pred)
    seasons = by_season(pred)

    pred.to_csv(os.path.join(RESULTS_DIR, "walk_forward_predictions.csv"))
    summary.round(4).to_csv(os.path.join(RESULTS_DIR, "walk_forward_summary.csv"), index=False)
    seasons.round(4).to_csv(os.path.join(RESULTS_DIR, "walk_forward_by_season.csv"), index=False)
    chosen.to_csv(os.path.join(RESULTS_DIR, "walk_forward_hyperparameters.csv"), index=False)
    style_info.to_csv(os.path.join(RESULTS_DIR, "style_map_per_fold.csv"), index=False)
    ablation = style_ablation(pred)
    ablation.round(4).to_csv(os.path.join(RESULTS_DIR, "style_ablation.csv"), index=False)
    plot_gap_to_bookmaker(summary, os.path.join(ASSETS_DIR, "walk_forward_gap_to_bookmaker.png"))
    plot_calibration(pred, summary, os.path.join(ASSETS_DIR, "walk_forward_calibration.png"))

    cols = ["predictor", "rps", "rps_ci_low", "rps_ci_high", "rps_gap_to_bookmaker",
            "gap_ci_low", "gap_ci_high", "log_loss", "brier", "accuracy", "ece"]
    print("\nPooled results (lower RPS / log-loss / Brier / ECE = better):")
    print(summary[cols].round(4).to_string(index=False))
    print("\nStyle ablation: RPS change from adding dynamic style to form + ratings "
          "(negative = style helps; paired bootstrap 95% CI):")
    print(ablation.round(4).to_string(index=False))
    print("\nStyle map per fold (fitted on training seasons only):")
    print(style_info.to_string(index=False))
    print(f"\nSaved results to {RESULTS_DIR} and charts to {ASSETS_DIR}")


if __name__ == "__main__":
    main()
