"""Dynamic playing-style vectors (replaces the static tactical profiles).

Static profiles (tactical_profiler.py) describe each team once, from all matches before
a cut-off date, so matches before that date see their own future (check_leakage.py
flags this) and a team's style can never change. Here instead:

1. Rolling metrics: before every match, each team's style is measured over its last
   `window` matches (config.yaml), using only matches already played.
2. Strength removed: good teams take more shots and concede fewer simply because they
   are good. Each metric is regressed on the team's pre-match Elo rating and only the
   residual ("what this team does beyond what its strength predicts") is kept.
3. Style map: the residuals are standardised and reduced with PCA; K-Means on the map
   gives style archetypes. Steps 2-3 are fitted on training seasons only inside the
   walk-forward evaluation, so the test season never influences them.
"""
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config import CFG, SEED

STYLE_CFG = CFG["style"]

# metric name -> plain-English label (used for axis names in charts)
STYLE_METRICS = {
    "shots_for": "shots taken",
    "shots_against": "shots conceded",
    "shot_accuracy": "shot accuracy",
    "corners_for": "corners won",
    "corners_against": "corners conceded",
    "fouls_committed": "fouls committed",
    "fouls_suffered": "fouls suffered",
    "cards": "cards",
}
# +1 = something the team does, -1 = something done to it (used only to orient PCA axes)
ORIENTATION = np.array([1, -1, 1, 1, -1, 1, -1, 1], dtype=float)
RAW_COLS = [f"{side}_style_{m}" for side in ("home", "away") for m in STYLE_METRICS]
MATCH_STYLE_COLS = ["home_style_pc1", "home_style_pc2", "away_style_pc1", "away_style_pc2",
                    "style_d_pc1", "style_d_pc2", "style_distance"]


def _team_view(row, is_home):
    """One team's in-match numbers, from that team's point of view."""
    us, them = ("H", "A") if is_home else ("A", "H")
    return {
        "shots_for": row[f"{us}S"], "shots_against": row[f"{them}S"],
        "sot_for": row[f"{us}ST"],
        "corners_for": row[f"{us}C"], "corners_against": row[f"{them}C"],
        "fouls_committed": row[f"{us}F"], "fouls_suffered": row[f"{them}F"],
        "cards": row[f"{us}Y"] + 3 * row[f"{us}R"],
    }


def _summarise(history):
    n = len(history)
    tot = {k: sum(h[k] for h in history) for k in history[0]}
    return {
        "shots_for": tot["shots_for"] / n,
        "shots_against": tot["shots_against"] / n,
        "shot_accuracy": tot["sot_for"] / max(tot["shots_for"], 1),
        "corners_for": tot["corners_for"] / n,
        "corners_against": tot["corners_against"] / n,
        "fouls_committed": tot["fouls_committed"] / n,
        "fouls_suffered": tot["fouls_suffered"] / n,
        "cards": tot["cards"] / n,
    }


def rolling_style(matches, window=None, min_matches=None):
    """Pre-match rolling style metrics for both teams of every match (NaN during warm-up)."""
    window = STYLE_CFG["window"] if window is None else window
    min_matches = STYLE_CFG["min_matches"] if min_matches is None else min_matches
    history = defaultdict(lambda: deque(maxlen=window))
    out = pd.DataFrame(np.nan, index=matches.index, columns=RAW_COLS)

    for idx, row in matches.iterrows():
        for side, team in (("home", row["HomeTeam"]), ("away", row["AwayTeam"])):
            if len(history[team]) >= min_matches:
                s = _summarise(history[team])
                out.loc[idx, [f"{side}_style_{m}" for m in STYLE_METRICS]] = [s[m] for m in STYLE_METRICS]
        history[row["HomeTeam"]].append(_team_view(row, True))
        history[row["AwayTeam"]].append(_team_view(row, False))
    return out


def team_rows(table):
    """Long format: one row per (match, team) with that team's style metrics and Elo."""
    parts = []
    for side in ("home", "away"):
        cols = {f"{side}_style_{m}": m for m in STYLE_METRICS}
        part = table[list(cols) + [f"elo_{side}"]].rename(columns={**cols, f"elo_{side}": "elo"})
        part = part.assign(match_id=table.index, side=side, Date=table["Date"],
                           Season=table["Season"],
                           Team=table["HomeTeam"] if side == "home" else table["AwayTeam"])
        parts.append(part)
    return pd.concat(parts, ignore_index=True).dropna(subset=list(STYLE_METRICS) + ["elo"])


class StyleModel:
    """Strength adjustment + standardisation + PCA + K-Means, fitted on given team rows."""

    def __init__(self, n_components=None, k_range=None):
        self.n_components = STYLE_CFG["n_components"] if n_components is None else n_components
        self.k_range = STYLE_CFG["k_range"] if k_range is None else k_range

    def _residuals(self, rows):
        X = rows[["elo"]].to_numpy()
        return rows[list(STYLE_METRICS)].to_numpy() - self.strength.predict(X)

    def fit(self, rows):
        self.strength = LinearRegression().fit(rows[["elo"]].to_numpy(), rows[list(STYLE_METRICS)].to_numpy())
        self.scaler = StandardScaler().fit(self._residuals(rows))
        z = self.scaler.transform(self._residuals(rows))
        self.pca = PCA(n_components=self.n_components, random_state=SEED).fit(z)
        # PCA signs are arbitrary; orient each axis so that "positive" means the team does
        # more itself (shots taken, corners won, fouls committed) rather than suffers more
        signs = np.sign(self.pca.components_ @ ORIENTATION)
        signs[signs == 0] = 1
        self.pca.components_ *= signs[:, None]
        pcs = self.pca.transform(z)
        best = None
        for k in range(self.k_range[0], self.k_range[1] + 1):
            km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(pcs)
            sample = np.random.default_rng(SEED).choice(len(pcs), size=min(3000, len(pcs)), replace=False)
            score = silhouette_score(pcs[sample], km.labels_[sample])
            if best is None or score > best[0]:
                best = (score, k, km)
        self.silhouette, self.k, self.kmeans = best
        return self

    def transform(self, rows):
        z = self.scaler.transform(self._residuals(rows))
        pcs = self.pca.transform(z)
        return pcs, self.kmeans.predict(pcs)

    def loadings(self):
        return pd.DataFrame(self.pca.components_.T, index=list(STYLE_METRICS),
                            columns=[f"PC{i + 1}" for i in range(self.n_components)])

    def axis_names(self):
        """Name each PC by its two largest loadings, e.g. '+ shots taken, - fouls committed'."""
        names = []
        for col in self.loadings():
            top = self.loadings()[col].abs().sort_values(ascending=False).index[:2]
            parts = [f"{'+' if self.loadings().loc[m, col] > 0 else '-'} {STYLE_METRICS[m]}" for m in top]
            names.append(f"{col}: " + ", ".join(parts))
        return names


def style_match_features(table, model):
    """Per-match style features from a fitted StyleModel (home/away map position, gap, distance)."""
    rows = team_rows(table)
    pcs, _ = model.transform(rows)
    rows = rows.assign(pc1=pcs[:, 0], pc2=pcs[:, 1])
    wide = rows.pivot(index="match_id", columns="side", values=["pc1", "pc2"])
    out = pd.DataFrame(index=wide.index)
    out["home_style_pc1"], out["home_style_pc2"] = wide[("pc1", "home")], wide[("pc2", "home")]
    out["away_style_pc1"], out["away_style_pc2"] = wide[("pc1", "away")], wide[("pc2", "away")]
    out["style_d_pc1"] = out["home_style_pc1"] - out["away_style_pc1"]
    out["style_d_pc2"] = out["home_style_pc2"] - out["away_style_pc2"]
    out["style_distance"] = np.hypot(out["style_d_pc1"], out["style_d_pc2"])
    return out.reindex(table.index)


# ---------------------------------------------------------------------------
# Descriptive analysis: style map of every team-season and the style-drift chart.
# This part is DESCRIPTIVE ONLY (fitted on all seasons); it is never used for
# prediction. Predictions use StyleModel refitted per fold in evaluate_walk_forward.py.
# Run:  python src/style_vectors.py
# ---------------------------------------------------------------------------

def archetype_names(model, rows, labels):
    """Name each archetype by its two most distinctive (strength-adjusted) metrics."""
    z = pd.DataFrame(model.scaler.transform(model._residuals(rows)), columns=list(STYLE_METRICS))
    names = {}
    for c in sorted(set(labels)):
        centre = z[labels == c].mean()
        top = centre.abs().sort_values(ascending=False).index[:2]
        names[c] = " / ".join(f"{'more' if centre[m] > 0 else 'fewer'} {STYLE_METRICS[m]}" for m in top)
    return names


def describe(table):
    rows = team_rows(table)
    model = StyleModel().fit(rows)
    pcs, labels = model.transform(rows)
    rows = rows.assign(pc1=pcs[:, 0], pc2=pcs[:, 1], archetype=labels)
    names = archetype_names(model, rows, labels)

    seasons = (rows.groupby(["Team", "Season"])
               .agg(pc1=("pc1", "mean"), pc2=("pc2", "mean"), matches=("pc1", "size"),
                    archetype=("archetype", lambda s: s.mode().iloc[0]))
               .reset_index())
    seasons["archetype_name"] = seasons["archetype"].map(names)

    # how often does a team's dominant archetype change from one season to the next?
    seasons = seasons.sort_values(["Team", "Season"])
    prev = seasons.groupby("Team")["archetype"].shift()
    consecutive = seasons.groupby("Team")["Season"].diff() == 1
    changed = (seasons["archetype"] != prev)[consecutive]

    # teams present in every season, ranked by how far their style moved
    n_seasons = seasons["Season"].nunique()
    full = seasons.groupby("Team").filter(lambda g: len(g) == n_seasons)
    path = full.groupby("Team").apply(
        lambda g: float(np.hypot(np.diff(g["pc1"]), np.diff(g["pc2"])).sum()), include_groups=False)
    drift = path.sort_values(ascending=False)
    return model, rows, seasons, names, changed, drift


def plot_style_drift(model, seasons, drift, n_teams, path):
    import matplotlib.pyplot as plt
    INK, INK_2, GRID, BG_DOT, LINE = "#0b0b0b", "#52514e", "#e4e3df", "#d3d2cd", "#2a78d6"
    teams = list(drift.index[:n_teams])
    xname, yname = model.axis_names()
    fig, axes = plt.subplots(1, len(teams), figsize=(3.6 * len(teams), 4.2), sharex=True, sharey=True)
    for ax, team in zip(np.atleast_1d(axes), teams):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK_2, length=0, labelsize=8)
        ax.axhline(0, color=GRID, linewidth=0.8, zorder=0)
        ax.axvline(0, color=GRID, linewidth=0.8, zorder=0)
        ax.scatter(seasons["pc1"], seasons["pc2"], s=10, color=BG_DOT, zorder=1)
        g = seasons[seasons["Team"] == team].sort_values("Season")
        ax.plot(g["pc1"], g["pc2"], "-", color=LINE, linewidth=2, zorder=2)
        ax.plot(g["pc1"].iloc[:-1], g["pc2"].iloc[:-1], "o", color=LINE, markersize=5,
                markeredgecolor="white", markeredgewidth=1, zorder=3)
        ax.plot(g["pc1"].iloc[-1], g["pc2"].iloc[-1], "o", color=LINE, markersize=9,
                markeredgecolor="white", markeredgewidth=1.5, zorder=4)
        for i in (0, len(g) - 1):
            s = int(g["Season"].iloc[i])
            ax.annotate(f"{str(s)[-2:]}/{str(s + 1)[-2:]}", (g["pc1"].iloc[i], g["pc2"].iloc[i]),
                        xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK_2)
        ax.set_title(team, loc="left", fontsize=11, color=INK, fontweight="bold")
    axes[0].set_ylabel(yname, color=INK_2, fontsize=9)
    fig.supxlabel(xname, color=INK_2, fontsize=9, y=0.02)
    fig.suptitle(f"Style drift: the {len(teams)} ever-present teams whose strength-adjusted style moved most "
                 f"(season averages; big dot = latest season)", x=0.01, ha="left",
                 fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    import os
    from config import ASSETS_DIR, RESULTS_DIR
    from match_table import load_matches, build_match_table

    table = build_match_table(load_matches())
    model, rows, seasons, names, changed, drift = describe(table)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    model.loadings().round(3).to_csv(os.path.join(RESULTS_DIR, "style_pca_loadings.csv"))
    seasons.round(3).to_csv(os.path.join(RESULTS_DIR, "style_team_seasons.csv"), index=False)
    plot_style_drift(model, seasons, drift, STYLE_CFG["drift_teams"],
                     os.path.join(ASSETS_DIR, "style_drift.png"))

    print("Style map (descriptive, all seasons):")
    print(f"  variance explained: PC1 {model.pca.explained_variance_ratio_[0]:.1%}, "
          f"PC2 {model.pca.explained_variance_ratio_[1]:.1%}")
    print("  axes:", " | ".join(model.axis_names()))
    print(f"  archetypes (k={model.k}, silhouette {model.silhouette:.2f}):")
    counts = pd.Series(rows["archetype"]).value_counts()
    for c, n in names.items():
        print(f"    {c}: {n}  ({counts.get(c, 0)} team-matches)")
    print(f"  dominant archetype changed in {changed.mean():.0%} of consecutive team-seasons "
          f"({int(changed.sum())} of {len(changed)})")
    print("  biggest style drift (ever-present teams):", ", ".join(
        f"{t} {d:.2f}" for t, d in drift.head(STYLE_CFG['drift_teams']).items()))
    print(f"Saved {os.path.join(ASSETS_DIR, 'style_drift.png')} and style_* CSVs in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
