"""Phase 4 - does pre-match team news improve match forecasts?

H1: does team news add information to a statistics-only model?
H2: does team news add information to the bookmaker's pre-match odds?

Design: news as a small, regularised adjustment of a fixed base forecast
------------------------------------------------------------------------
Team news exists only from 2022-23 (for ~70% of matches): too little data to retrain the
whole model, and even re-fitting a 3-way logistic regression on top of the base forecast
loses accuracy at this sample size. So the base forecast is kept FIXED (an offset) and the
news may only shift the balance between home and away win:

    log-odds(home) = log p_base(home) + s,   log-odds(draw) = log p_base(draw),
    log-odds(away) = log p_base(away) - s,   s = beta . x_news

x_news are home-minus-away differences of news features (scaled), beta has a ridge penalty
chosen on the last training season (default when only one training season exists). With
beta = 0 the model returns the base forecast exactly, so "no news" is the control and the
comparison isolates what the news adds.

Base forecasts (all out-of-sample):
    stats      logistic regression on form + Elo + Dixon-Coles (evaluate_walk_forward.py)
    market     pre-match average bookmaker odds, margin removed
    both       bookmaker odds, plus the statistics model's disagreement with them as a feature

News features (per match, away minus home, so positive values favour the home side)
    counts         number of players listed out, doubtful counting half
    ais_rules      Absence Impact Score (regular starters' worth of minutes missing), rule-based parser
    ais_llm        the same score from the LLM extraction (prompt v2)
    ais_llmv1      the same score from the first LLM prompt (shows what worse extraction costs)
    ais_rules_all  all three AIS parts (minutes, attack share, key players out) - reported for
                   completeness: the parts are strongly correlated and their joint fit is unstable
    tfidf          raw-text baseline: TF-IDF of away minus home team-news text, 20 SVD dimensions
    embed          sentence embeddings of the texts (only if sentence-transformers is installed)

Test 1 (outcomes): does the adjusted forecast score better (RPS, log-loss) on match results?
Test 2 (market signal): results are very noisy, so the news is also tested against a much less
noisy target - the betting market. Does the absence gap explain
    (a) where the pre-match odds disagree with the statistics model, and
    (b) how the odds move between the pre-match and the closing price (kickoff)?
If the news carries real information, the market should move in the direction it points.

Walk-forward: test seasons 2023-24, 2024-25, 2025-26; trained on the covered matches of all
EARLIER seasons from 2022-23 on. TF-IDF/SVD and scaling are fitted on training seasons only.
Scored with RPS (primary) and log-loss; paired bootstrap 95% intervals.

Run:     python src/evaluate_news.py
Outputs: results/news_eval_summary.csv, news_eval_folds.csv, news_eval_by_gap.csv,
         news_market_signal.csv, news_coefficients.csv, ablation_table.csv, news_eval_predictions.csv;
         assets/news_effect.png, news_effect_by_gap.png, news_market_signal.png, news_odds_move.png
"""
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

import metrics as M
from config import ASSETS_DIR, CFG, PROCESSED_DIR, RESULTS_DIR, SEED, set_seed
from match_table import MATCH_TABLE

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

OUT = ["home", "draw", "away"]
STATS_MODEL = "Logistic regression [form+ratings]"
WF_PRED = os.path.join(RESULTS_DIR, "walk_forward_predictions.csv")
NEWS_FEATS = os.path.join(PROCESSED_DIR, "team_news_features.csv")
BLOCKS = os.path.join(PROCESSED_DIR, "team_news_blocks.csv")
LAMBDAS = [1, 3, 10, 30, 100, 300, 1000]   # ridge strength, chosen on the last training season
DEFAULT_LAMBDA = 30                         # used when only one training season exists
DOUBTFUL_W = CFG["players"]["doubtful_weight"]
TFIDF_DIMS = 20
MIN_COVERAGE = 0.95       # a news variant is evaluated only if it exists for >= 95% of covered matches
N_BOOT = CFG["evaluation"]["bootstrap_samples"]

NEWS_LABELS = {
    "counts": "Absence counts (rules)",
    "ais_rules": "Absence Impact Score (rules)",
    "ais_llm": "Absence Impact Score (LLM, prompt v2)",
    "ais_llmv1": "Absence Impact Score (LLM, prompt v1)",
    "ais_rules_all": "AIS (rules), all three parts",
    "tfidf": "Raw text: TF-IDF",
    "embed": "Raw text: sentence embeddings",
}
BASE_LABELS = {"stats": "Statistics model (H1)", "market": "Bookmaker pre-match (H2)",
               "both": "Bookmaker + statistics model"}
PER_TEAM = {"counts": ["n_out", "n_doubtful"], "ais": ["ais_minutes", "ais_attack", "n_key_out"]}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def news_wide(feats):
    """One row per match with home/away values of each per-team news feature.
    Returns the table and {feature set: per-team column names}."""
    u = feats[feats["usable"]].copy()
    sets = {}
    for name, prefix in (("counts", ""), ("ais_rules", ""), ("ais_llm", "llm_"), ("ais_llmv1", "llmv1_")):
        if f"{prefix}ais_minutes" not in u.columns:
            continue
        u[f"{prefix}n_out"] = u[f"{prefix}n_injured"] + u[f"{prefix}n_suspended"] + u[f"{prefix}n_unavailable"]
        sets[name] = [f"{prefix}{c}" for c in PER_TEAM["counts" if name == "counts" else "ais"]]
    wide = None
    feature_sets = {}
    for name, cols in sets.items():
        w = u.pivot(index="match_id", columns="side", values=cols)
        w.columns = [f"{name}__{side}__{col}" for col, side in w.columns]
        feature_sets[name] = cols
        wide = w if wide is None else wide.join(w, how="outer")
    return wide, feature_sets


def team_cols(name, cols):
    return [f"{name}__{side}__{c}" for side in ("home", "away") for c in cols]


def news_matrix(df, name, cols):
    """Away-minus-home differences: positive values mean the AWAY side is missing more."""
    return np.column_stack([df[f"{name}__away__{c}"] - df[f"{name}__home__{c}"] for c in cols])


def texts_wide(blocks):
    b = blocks[blocks["usable"]]
    return b.pivot(index="match_id", columns="side", values="block_text").rename(columns=lambda s: f"text_{s}")


def load():
    table = pd.read_csv(MATCH_TABLE, index_col="match_id", parse_dates=["Date"])
    wf = pd.read_csv(WF_PRED, index_col=0)
    news, feature_sets = news_wide(pd.read_csv(NEWS_FEATS))
    texts = texts_wide(pd.read_csv(BLOCKS))
    d = table[["Season", "Date", "target"] + [f"market_{w}_{o}" for w in ("open", "close") for o in OUT]].join(
        wf[[f"{STATS_MODEL}|{o}" for o in OUT]], how="inner")
    d = d.join(texts, how="inner").dropna(subset=["text_home", "text_away"])   # both teams have usable news
    d = d.join(news, how="left")
    # keep only feature sets that exist for (almost) all covered matches, then drop incomplete rows
    keep = {k: v for k, v in feature_sets.items()
            if d[team_cols(k, v)].notna().all(axis=1).mean() >= MIN_COVERAGE}
    skipped = sorted(set(feature_sets) - set(keep))
    d = d.dropna(subset=[c for k, v in keep.items() for c in team_cols(k, v)])
    return d.sort_values("Date"), keep, skipped


def score_matrix(df, v, feature_sets):
    """The news features a variant uses, as away-minus-home differences."""
    if v == "counts":
        return news_matrix(df, "counts", ["n_out"]) + DOUBTFUL_W * news_matrix(df, "counts", ["n_doubtful"])
    if v.endswith("_all"):
        return news_matrix(df, v[:-4], feature_sets[v[:-4]])
    return news_matrix(df, v, feature_sets[v][:1])          # ais_minutes: the headline score


def log_probs(d, which):
    cols = {"stats": [f"{STATS_MODEL}|{o}" for o in OUT], "market": [f"market_open_{o}" for o in OUT],
            "close": [f"market_close_{o}" for o in OUT]}[which]
    p = np.clip(d[cols].to_numpy(dtype=float), 1e-6, 1)
    return np.log(p / p.sum(axis=1, keepdims=True))


def base_inputs(d, base):
    """(offset log-probabilities, always-on extra features) for a base forecast."""
    if base == "stats":
        return log_probs(d, "stats"), np.empty((len(d), 0))
    market = log_probs(d, "market")
    if base == "market":
        return market, np.empty((len(d), 0))
    stats = log_probs(d, "stats")
    # how much more the statistics model favours the home side than the bookmaker does
    disagreement = (stats[:, 0] - stats[:, 2]) - (market[:, 0] - market[:, 2])
    return market, disagreement[:, None]


# ---------------------------------------------------------------------------
# text features (fitted on training seasons only)
# ---------------------------------------------------------------------------

def tfidf_features(train, test):
    vec = TfidfVectorizer(min_df=3, ngram_range=(1, 2), sublinear_tf=True)
    vec.fit(pd.concat([train["text_home"], train["text_away"]]))
    diff_tr = vec.transform(train["text_away"]) - vec.transform(train["text_home"])
    diff_te = vec.transform(test["text_away"]) - vec.transform(test["text_home"])
    svd = TruncatedSVD(n_components=TFIDF_DIMS, random_state=SEED).fit(diff_tr)
    return svd.transform(diff_tr), svd.transform(diff_te)


_EMBED_CACHE = {}


def embed_features(train, test):
    from sentence_transformers import SentenceTransformer  # optional dependency
    if "model" not in _EMBED_CACHE:
        _EMBED_CACHE["model"] = SentenceTransformer("all-MiniLM-L6-v2")
    model = _EMBED_CACHE["model"]

    def diff(df):
        enc = lambda col: model.encode(list(df[col]), batch_size=32, show_progress_bar=False)
        return enc("text_away") - enc("text_home")
    tr, te = diff(train), diff(test)
    svd = TruncatedSVD(n_components=TFIDF_DIMS, random_state=SEED).fit(tr)
    return svd.transform(tr), svd.transform(te)


def embeddings_available():
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# the adjustment model
# ---------------------------------------------------------------------------
SHIFT = np.array([1.0, 0.0, -1.0])   # +s on home win, -s on away win, draw unchanged


class NewsShift:
    """p = softmax(log p_base + s * [1, 0, -1]),  s = beta . (x / scale),  ridge penalty lam/2 * |beta|^2.
    With no features (or beta = 0) it returns the base forecast unchanged."""

    def __init__(self, lam=DEFAULT_LAMBDA):
        self.lam = lam

    @staticmethod
    def _logq(logp, s):
        L = logp + s[:, None] * SHIFT
        L = L - L.max(axis=1, keepdims=True)
        return L - np.log(np.exp(L).sum(axis=1, keepdims=True))

    def fit(self, logp, X, y):
        self.scale = X.std(axis=0) if X.shape[1] else np.ones(0)
        self.scale[self.scale == 0] = 1.0
        Z, Y = X / self.scale, np.eye(3)[np.asarray(y, dtype=int)]

        def loss(b):
            logq = self._logq(logp, Z @ b)
            g = (np.exp(logq) - Y) @ SHIFT
            return -(Y * logq).sum() + 0.5 * self.lam * b @ b, Z.T @ g + self.lam * b
        self.beta = (minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
                     if Z.shape[1] else np.zeros(0))
        return self

    def predict_proba(self, logp, X):
        return np.exp(self._logq(logp, (X / self.scale) @ self.beta))

    @property
    def effect_per_unit(self):
        return self.beta / self.scale


def fit_tuned(logp, X, y, seasons):
    """Choose the ridge strength on the last training season (log-loss), then refit on all."""
    last = seasons.max()
    inner = seasons < last
    if inner.sum() == 0 or X.shape[1] == 0:
        return NewsShift(DEFAULT_LAMBDA).fit(logp, X, y)
    best = min(LAMBDAS, key=lambda lam: M.log_loss_per_match(
        y[~inner], NewsShift(lam).fit(logp[inner], X[inner], y[inner]).predict_proba(logp[~inner], X[~inner])).mean())
    return NewsShift(best).fit(logp, X, y)


def walk_forward(d, feature_sets, use_embed):
    seasons = sorted(d["Season"].unique())
    scores = list(feature_sets) + ["ais_rules_all"]
    variants = ["none"] + scores + ["tfidf"] + (["embed"] if use_embed else [])
    preds, fits = [], []
    for S in seasons[1:]:
        tr, te = d[d["Season"] < S], d[d["Season"] == S]
        ytr = tr["target"].to_numpy().astype(int)
        fold = pd.DataFrame({"Season": S, "target": te["target"]}, index=te.index)
        news = {"tfidf": tfidf_features(tr, te)}
        if use_embed:
            news["embed"] = embed_features(tr, te)
        for v in scores:
            news[v] = score_matrix(tr, v, feature_sets), score_matrix(te, v, feature_sets)
        for base in BASE_LABELS:
            Ltr, Etr = base_inputs(tr, base)
            Lte, Ete = base_inputs(te, base)
            for v in variants:
                Ftr, Fte = news.get(v, (np.empty((len(tr), 0)), np.empty((len(te), 0))))
                model = fit_tuned(Ltr, np.hstack([Etr, Ftr]), ytr, tr["Season"].to_numpy())
                p = model.predict_proba(Lte, np.hstack([Ete, Fte]))
                for j, o in enumerate(OUT):
                    fold[f"{base}:{v}|{o}"] = p[:, j]
                fits.append({"test_season": S, "base": base, "variant": v, "n_train": len(tr),
                             "lambda": model.lam, "n_features": len(model.beta),
                             "max_abs_effect_sd": float(np.abs(model.beta).max()) if len(model.beta) else 0.0})
        preds.append(fold)
        print(f"  test season {S}-{str(S + 1)[-2:]}: {len(te)} matches with team news, trained on {len(tr)}")
    return pd.concat(preds), variants, pd.DataFrame(fits)


def probs(pred, name):
    return pred[[f"{name}|{o}" for o in OUT]].to_numpy()


def summarise(pred, variants):
    """Every variant against the same base without news (paired, per match)."""
    y = pred["target"].to_numpy().astype(int)
    rows = []
    for base in BASE_LABELS:
        ref = probs(pred, f"{base}:none")
        ref_rps, ref_ll = M.rps_per_match(y, ref), M.log_loss_per_match(y, ref)
        for v in variants:
            p = probs(pred, f"{base}:{v}")
            rps, ll = M.rps_per_match(y, p), M.log_loss_per_match(y, p)
            gap, ll_gap = rps - ref_rps, ll - ref_ll
            lo, hi = M.bootstrap_ci(gap, N_BOOT, SEED)
            llo, lhi = M.bootstrap_ci(ll_gap, N_BOOT, SEED)
            rows.append({"base": base, "variant": v, "n": len(y), "rps": rps.mean(), "log_loss": ll.mean(),
                         "accuracy": float((p.argmax(1) == y).mean()),
                         "rps_change": gap.mean(), "rps_ci_low": lo, "rps_ci_high": hi,
                         "logloss_change": ll_gap.mean(), "ll_ci_low": llo, "ll_ci_high": lhi,
                         "verdict": "" if v == "none" else
                         ("helps" if hi < 0 else ("hurts" if lo > 0 else "no clear effect"))})
    return pd.DataFrame(rows)


def by_gap(pred, d, variant):
    """Where does team news help? Split matches by the size of the absence gap between the teams."""
    y = pred["target"].to_numpy().astype(int)
    prefix = {"ais_rules": "", "ais_llm": "llm_", "ais_llmv1": "llmv1_"}[variant]
    sub = d.loc[pred.index]
    gap = (sub[f"{variant}__away__{prefix}ais_minutes"] - sub[f"{variant}__home__{prefix}ais_minutes"]).abs()
    bins = [(0, 0.5, "< 0.5"), (0.5, 1.0, "0.5 - 1"), (1.0, 2.0, "1 - 2"), (2.0, 99, "2 or more")]
    rows = []
    for base in ("stats", "market"):
        diff = (M.rps_per_match(y, probs(pred, f"{base}:{variant}"))
                - M.rps_per_match(y, probs(pred, f"{base}:none")))
        for lo_, hi_, label in bins:
            m = ((gap >= lo_) & (gap < hi_)).to_numpy()
            if m.sum() < 20:
                continue
            lo, hi = M.bootstrap_ci(diff[m], N_BOOT, SEED)
            rows.append({"base": base, "variant": variant, "absence_gap_starters": label, "n": int(m.sum()),
                         "rps_change": diff[m].mean(), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def single_scores(feature_sets):
    return [v for v in ("counts", "ais_rules", "ais_llm", "ais_llmv1") if v in feature_sets]


def coefficients(d, feature_sets, n_boot=300):
    """Descriptive, fitted on all covered matches (almost no penalty): how much does one unit of
    each news score (away minus home) move the home-vs-away log-odds on top of each base forecast?"""
    rng = np.random.default_rng(SEED)
    y = d["target"].to_numpy().astype(int)
    rows = []
    for base in ("stats", "market"):
        L, _ = base_inputs(d, base)
        for v in single_scores(feature_sets):
            X = score_matrix(d, v, feature_sets)
            boots = np.array([NewsShift(1e-3).fit(L[i], X[i], y[i]).effect_per_unit[0] for i in
                              [np.arange(len(d))] + [rng.integers(0, len(d), len(d)) for _ in range(n_boot)]])
            rows.append({"base": base, "variant": v, "logodds_per_unit": boots[0],
                         "ci_low": np.quantile(boots[1:], 0.025), "ci_high": np.quantile(boots[1:], 0.975)})
    return pd.DataFrame(rows)


def market_signal(d, feature_sets, n_boot=N_BOOT):
    """Test 2: does the absence gap explain what the betting market does?
      lean = how much more the pre-match odds favour the home side than the statistics model does
      move = how much the odds shift towards the home side between the pre-match and closing price
    Both in home-vs-away log-odds. Reports correlation and slope (per unit of the score), 95% bootstrap CIs."""
    rng = np.random.default_rng(SEED)
    st, op, cl = log_probs(d, "stats"), log_probs(d, "market"), log_probs(d, "close")
    lean = (op[:, 0] - op[:, 2]) - (st[:, 0] - st[:, 2])
    move = (cl[:, 0] - cl[:, 2]) - (op[:, 0] - op[:, 2])
    seasons = d["Season"].to_numpy()
    idx = [rng.integers(0, len(d), len(d)) for _ in range(n_boot)]

    def stats_of(x, t):
        r = np.corrcoef(x, t)[0, 1]
        return r, r * t.std() / x.std()
    rows = []
    for target_name, t in (("lean", lean), ("move", move)):
        for v in single_scores(feature_sets):
            x = score_matrix(d, v, feature_sets)[:, 0]
            r, b = stats_of(x, t)
            boot = np.array([stats_of(x[i], t[i]) for i in idx])
            row = {"target": target_name, "variant": v, "n": len(x), "r": r,
                   "r_ci_low": np.quantile(boot[:, 0], 0.025), "r_ci_high": np.quantile(boot[:, 0], 0.975),
                   "slope_logodds_per_unit": b, "slope_ci_low": np.quantile(boot[:, 1], 0.025),
                   "slope_ci_high": np.quantile(boot[:, 1], 0.975)}
            for S in sorted(set(seasons)):
                m = seasons == S
                row[f"r_{S}"] = np.corrcoef(x[m], t[m])[0, 1]
            rows.append(row)
    return pd.DataFrame(rows)


def odds_move_by_gap(d, feature_sets, variant, n_boot=N_BOOT):
    """Average change in the bookmakers' home-win probability (percentage points) from the
    pre-match to the closing price, by the absence gap between the two teams."""
    rng = np.random.default_rng(SEED)
    x = score_matrix(d, variant, feature_sets)[:, 0]
    move = 100 * (d["market_close_home"].to_numpy() - d["market_open_home"].to_numpy())
    edges = [(-99, -1.5, "Home side missing\n1.5+ more"), (-1.5, -0.5, "Home side\n0.5-1.5 more"),
             (-0.5, 0.5, "About\nequal"), (0.5, 1.5, "Away side\n0.5-1.5 more"),
             (1.5, 99, "Away side missing\n1.5+ more")]
    rows = []
    for lo_, hi_, label in edges:
        m = move[(x >= lo_) & (x < hi_)]
        boot = [m[rng.integers(0, len(m), len(m))].mean() for _ in range(n_boot)]
        rows.append({"variant": variant, "gap": label.replace("\n", " "), "label": label, "n": len(m),
                     "home_win_prob_move_pp": m.mean(), "ci_low": np.quantile(boot, 0.025),
                     "ci_high": np.quantile(boot, 0.975)})
    return pd.DataFrame(rows)


def ablation(pred, wf_all, feature_sets):
    """The roadmap's ablation table, on the same test matches (covered by team news, 2023-26)."""
    y = pred["target"].to_numpy().astype(int)
    rows = []

    def add(label, p):
        s = M.summarise(y, p)
        rows.append({"model": label, "rps": s["rps"], "log_loss": s["log_loss"], "brier": s["brier"],
                     "accuracy": s["accuracy"], "ece": s["ece"]})
    sub = wf_all.loc[pred.index]
    for label, name in (("1  Class frequencies", "Class frequencies"), ("2  Elo only", "Elo"),
                        ("2b Dixon-Coles", "Dixon-Coles"),
                        ("3  Statistics: form + ratings", STATS_MODEL),
                        ("4  Statistics + playing style", "Logistic regression [form+ratings+style]")):
        if f"{name}|home" in sub.columns:
            add(label, sub[[f"{name}|{o}" for o in OUT]].to_numpy())
    for v, tag in (("counts", "absence counts"), ("ais_rules", "AIS, rule extraction"),
                   ("ais_llm", "AIS, LLM extraction"), ("tfidf", "raw text TF-IDF"),
                   ("embed", "raw text embeddings")):
        if f"stats:{v}|home" in pred.columns:
            add(f"5  Statistics + team news ({tag})", probs(pred, f"stats:{v}"))
    add("6  Bookmaker pre-match", probs(pred, "market:none"))
    for v, tag in (("ais_rules", "AIS, rule extraction"), ("ais_llm", "AIS, LLM extraction")):
        if f"market:{v}|home" in pred.columns:
            add(f"7  Bookmaker + team news ({tag})", probs(pred, f"market:{v}"))
    add("8  Bookmaker + statistics", probs(pred, "both:none"))
    best = "ais_llm" if "both:ais_llm|home" in pred.columns else "ais_rules"
    add("9  Bookmaker + statistics + team news", probs(pred, f"both:{best}"))
    if "Bookmaker (closing)|home" in sub.columns:
        add("   reference: bookmaker closing odds", sub[[f"Bookmaker (closing)|{o}" for o in OUT]].to_numpy())
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# charts
# ---------------------------------------------------------------------------
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
VARIANT_COLOR = {"counts": "#8a8984", "ais_rules": "#2a78d6", "ais_llm": "#1baf7a", "ais_llmv1": "#eb6834",
                 "ais_rules_all": "#9fc3ee", "tfidf": "#52514e", "embed": "#52514e"}
SIGNAL_LABELS = {"lean": "Where the pre-match odds disagree\nwith the statistics model",
                 "move": "How the odds move from the pre-match\nto the closing price"}


def _style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_effect(summary, path):
    bases = list(BASE_LABELS)
    s = summary[summary["variant"] != "none"]
    variants = [v for v in NEWS_LABELS if v in set(s["variant"])]
    fig, axes = plt.subplots(1, len(bases), figsize=(4.6 * len(bases), 0.5 * len(variants) + 2.4), sharey=True)
    lo_all, hi_all = s["rps_ci_low"].min(), s["rps_ci_high"].max()
    pad = 0.1 * (hi_all - lo_all)
    for ax, base in zip(axes, bases):
        _style(ax)
        sb = s[s["base"] == base].set_index("variant")
        for i, v in enumerate(variants[::-1]):
            r = sb.loc[v]
            c = VARIANT_COLOR[v]
            ax.plot([r["rps_ci_low"], r["rps_ci_high"]], [i, i], color=c, linewidth=2, solid_capstyle="round")
            ax.plot(r["rps_change"], i, "o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.axvline(0, color=INK, linewidth=1)
        ax.set_yticks(range(len(variants)), [NEWS_LABELS[v] for v in variants[::-1]], fontsize=10, color=INK)
        ax.set_xlim(lo_all - pad, hi_all + pad)
        ax.set_title(BASE_LABELS[base], loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.set_xlabel("RPS change vs the same forecast without news\n(left of 0 = news helps)",
                      color=INK_2, fontsize=9)
    n = int(summary["n"].iloc[0])
    fig.suptitle(f"What does pre-match team news add? Walk-forward test on {n} matches (2023-24 to 2025-26)\n"
                 "Dot = mean change in RPS, line = paired bootstrap 95% interval", x=0.01, ha="left",
                 fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_by_gap(gaps, path):
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    order = list(dict.fromkeys(gaps["absence_gap_starters"]))
    for base, c, dx in (("stats", "#2a78d6", -0.1), ("market", "#eb6834", 0.1)):
        g = gaps[gaps["base"] == base].set_index("absence_gap_starters").reindex(order)
        x = np.arange(len(order)) + dx
        ax.vlines(x, g["ci_low"], g["ci_high"], color=c, linewidth=2)
        ax.plot(x, g["rps_change"], "o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                label=BASE_LABELS[base])
    ns = gaps.drop_duplicates("absence_gap_starters").set_index("absence_gap_starters")["n"].reindex(order)
    ax.axhline(0, color=INK, linewidth=1)
    ax.set_xticks(range(len(order)), [f"{o}\n{int(n)} matches" for o, n in zip(order, ns)])
    variant = gaps["variant"].iloc[0]
    ax.set_xlabel(f"Gap between the two teams' scores, in regular starters' worth of minutes ({NEWS_LABELS[variant]})",
                  color=INK_2, fontsize=9)
    ax.set_ylabel("RPS change from adding team news\n(below 0 = news helps)", color=INK_2)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("Effect of team news on forecast accuracy, by size of the absence gap", loc="left",
                 fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_market_signal(signal, path):
    variants = [v for v in NEWS_LABELS if v in set(signal["variant"])]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.55 * len(variants) + 2.3), sharey=True)
    lo_all, hi_all = min(signal["r_ci_low"].min(), 0), signal["r_ci_high"].max()
    for ax, target in zip(axes, ("lean", "move")):
        _style(ax)
        sb = signal[signal["target"] == target].set_index("variant")
        for i, v in enumerate(variants[::-1]):
            r = sb.loc[v]
            c = VARIANT_COLOR[v]
            ax.plot([r["r_ci_low"], r["r_ci_high"]], [i, i], color=c, linewidth=2, solid_capstyle="round")
            ax.plot(r["r"], i, "o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(f"{r['r']:.2f}", (r["r_ci_high"], i), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK_2)
        ax.axvline(0, color=INK, linewidth=1)
        ax.set_yticks(range(len(variants)), [NEWS_LABELS[v] for v in variants[::-1]], fontsize=10, color=INK)
        ax.set_xlim(lo_all - 0.03, hi_all + 0.06)
        ax.set_title(SIGNAL_LABELS[target], loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.set_xlabel("Correlation with the absence gap (away minus home)", color=INK_2, fontsize=9)
    n = int(signal["n"].iloc[0])
    fig.suptitle(f"Does the betting market react to the absences in the team news? {n} matches, 2022-23 to 2025-26\n"
                 "Dot = correlation, line = bootstrap 95% interval; right of 0 = the market moves the way the news points",
                 x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_odds_move(moves, path):
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    x = np.arange(len(moves))
    c = VARIANT_COLOR[moves["variant"].iloc[0]]
    ax.vlines(x, moves["ci_low"], moves["ci_high"], color=c, linewidth=2)
    ax.plot(x, moves["home_win_prob_move_pp"], "o", color=c, markersize=9, markeredgecolor="white",
            markeredgewidth=1.5)
    for xi, (_, r) in zip(x, moves.iterrows()):
        ax.annotate(f"{r['home_win_prob_move_pp']:+.1f}", (xi, r["home_win_prob_move_pp"]), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.axhline(0, color=INK, linewidth=1)
    ax.set_xticks(x, [f"{lab}\n{n} matches" for lab, n in zip(moves["label"], moves["n"])], fontsize=9)
    ax.set_ylabel("Change in the bookmakers' home-win\nprobability before kickoff (points)", color=INK_2)
    ax.set_title("The odds move the way the team news points", loc="left", fontsize=12, color=INK,
                 fontweight="bold", pad=26)
    ax.text(0, 1.03, f"Gap in {NEWS_LABELS[moves['variant'].iloc[0]]}: regular starters' worth of minutes missing."
            " Dot = mean, line = 95% interval", transform=ax.transAxes, fontsize=9, color=INK_2, va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    set_seed()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)
    d, feature_sets, skipped = load()
    use_embed = embeddings_available()
    print(f"Matches with usable team news for both teams and an out-of-sample base forecast: {len(d)}")
    if skipped:
        print(f"Skipped (feature missing for >5% of matches - run llm_extract.py and absence_impact.py): {skipped}")
    if not use_embed:
        print("Sentence embeddings skipped (optional): pip install sentence-transformers")
    main_ais = "ais_llm" if "ais_llm" in feature_sets else "ais_rules"

    # Test 2 first (no model fitting): does the market react to the news?
    signal = market_signal(d, feature_sets)
    moves = pd.concat([odds_move_by_gap(d, feature_sets, v) for v in single_scores(feature_sets)])
    # Test 1: does the news improve forecasts of the results?
    pred, variants, fits = walk_forward(d, feature_sets, use_embed)
    summary = summarise(pred, variants)
    gaps = pd.concat([by_gap(pred, d, v) for v in ("ais_rules", "ais_llm") if v in feature_sets])
    coefs = coefficients(d, feature_sets)
    wf_all = pd.read_csv(WF_PRED, index_col=0)
    abl = ablation(pred, wf_all, feature_sets)

    out = {"news_eval_summary": (summary, 5), "news_eval_folds": (fits, 4), "news_eval_by_gap": (gaps, 5),
           "news_market_signal": (signal, 4), "news_odds_move": (moves.drop(columns="label"), 3),
           "news_coefficients": (coefs, 4), "ablation_table": (abl, 4)}
    for name, (df, digits) in out.items():
        df.round(digits).to_csv(os.path.join(RESULTS_DIR, f"{name}.csv"), index=False)
    pred.to_csv(os.path.join(RESULTS_DIR, "news_eval_predictions.csv"))
    plot_effect(summary, os.path.join(ASSETS_DIR, "news_effect.png"))
    plot_by_gap(gaps[gaps["variant"] == main_ais], os.path.join(ASSETS_DIR, "news_effect_by_gap.png"))
    plot_market_signal(signal, os.path.join(ASSETS_DIR, "news_market_signal.png"))
    plot_odds_move(moves[moves["variant"] == main_ais], os.path.join(ASSETS_DIR, "news_odds_move.png"))

    pd.set_option("display.width", 220)
    print("\nTEST 2 - does the market react to the team news? (correlation with the absence gap)")
    print(signal[["target", "variant", "r", "r_ci_low", "r_ci_high", "slope_logodds_per_unit"]
                 + [c for c in signal.columns if c.startswith("r_20")]].round(3).to_string(index=False))
    print("\nChange in the bookmakers' home-win probability before kickoff, by absence gap (points):")
    print(moves[moves["variant"] == main_ais].drop(columns="label").round(2).to_string(index=False))
    print("\nTEST 1 - RPS change from adding team news (vs the same base forecast without news):")
    print(summary[["base", "variant", "rps", "log_loss", "rps_change", "rps_ci_low", "rps_ci_high", "verdict"]]
          .round(4).to_string(index=False))
    print("\nRidge strength chosen per fold:")
    print(fits.pivot_table(index=["base", "variant"], columns="test_season", values="lambda").to_string())
    print("\nBy size of the absence gap:")
    print(gaps.round(4).to_string(index=False))
    print("\nShift in home-vs-away log-odds per unit of each score (all covered matches), 95% bootstrap CI:")
    print(coefs.round(3).to_string(index=False))
    print("\nAblation table (same test matches):")
    print(abl.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
