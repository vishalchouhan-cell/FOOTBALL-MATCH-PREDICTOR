"""Automated leakage check: every feature for a match may only use information
that was available before that match kicked off.

Method (future-perturbation test)
---------------------------------
Pick a sample of matches from every season. For each sampled match m, played on date d:
  1. scramble everything that was NOT known before kickoff:
       - the result and in-match statistics of m and of every match on or after d,
       - the bookmaker odds of every match after d;
  2. rebuild each feature group from the scrambled data;
  3. compare m's features with the originals.
If any feature of m changes, it used future information -> LEAK.

A deliberately leaky "canary" feature (the match's own goal difference) is included.
It must be flagged; if it is not, the check itself is broken.

Team news (Phase 3) is checked separately, because it comes from other sources:
  - every usable team-news block must come from an article first published AND last
    modified before kickoff;
  - the Absence Impact Score must not change when all player data (Fantasy Premier League)
    from the match day onwards is scrambled; a canary that wrongly includes the match day
    in the player window must be caught.

Run:  python src/check_leakage.py          (exit code 1 if an unexpected leak is found)
"""
import contextlib
import io
import logging
import sys
import tempfile

import numpy as np
import pandas as pd

import os

from config import SEED, TRAIN_END, RESULTS_DIR
from feature_engineering_tactical import create_enriched_features, promoted_team_fallback
from match_table import load_matches, form_features, market_probabilities
from ratings import elo_features, dixon_coles_features
from style_vectors import rolling_style
from absence_impact import BLOCKS_PATH, load_fpl, score_blocks
from tactical_profiler import extract_team_tactical_profiles, build_pca_and_kmeans

SAMPLES_PER_SEASON = 6
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # quiet font notices from plots

# columns describing what happened IN a match (unknown before kickoff)
RESULT_COLS = ["FTHG", "FTAG", "FTR", "HTHG", "HTAG", "HTR", "HS", "AS", "HST", "AST",
               "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR", "target"]
# columns that are fixed before kickoff and never scrambled
IDENTITY_COLS = ["Div", "Date", "Time", "HomeTeam", "AwayTeam", "Referee", "Season"]


# ---------------------------------------------------------------------------
# Feature groups under test: name -> (function(matches, target_ids) -> DataFrame, known_leak_note)
# ---------------------------------------------------------------------------

def _tactical_static(matches, target_ids):
    """The existing tactical pipeline: team profiles fitted on all data before TRAIN_END."""
    with contextlib.redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as tmp:
        profiles = extract_team_tactical_profiles(matches, end_date=TRAIN_END)
        profiles, *_ = build_pca_and_kmeans(profiles, assets_dir=tmp, models_dir=tmp)
    feats = create_enriched_features(matches, profiles, *promoted_team_fallback(profiles))
    keyed = matches.reset_index()[["match_id", "Date", "HomeTeam", "AwayTeam"]].merge(
        feats, on=["Date", "HomeTeam", "AwayTeam"], how="left").set_index("match_id")
    cols = ["home_pc1", "home_pc2", "away_pc1", "away_pc2", "home_cluster", "away_cluster",
            "delta_pc1", "delta_pc2", "tactical_mismatch"]
    return keyed[cols]


def _canary(matches, target_ids):
    """Deliberately leaky: uses the match's own result. Must be caught."""
    return pd.DataFrame({"own_goal_diff": matches["FTHG"] - matches["FTAG"]}, index=matches.index)


GROUPS = {
    "form features (16)": (lambda m, t: form_features(m), None),
    "Elo ratings": (lambda m, t: elo_features(m), None),
    "Dixon-Coles model": (lambda m, t: dixon_coles_features(m, target_index=t), None),
    "bookmaker probabilities": (lambda m, t: market_probabilities(m), None),
    "rolling style metrics (16)": (lambda m, t: rolling_style(m), None),
    "tactical PCA (static profiles)": (
        _tactical_static,
        f"team profiles are fitted on every match before {TRAIN_END}, so matches before "
        f"that date see their own future. Excluded from walk-forward evaluation; "
        f"Phase 2 replaces them with rolling style vectors."),
    "canary: own goal difference": (_canary, "expected: proves the check can detect a leak"),
}


def scramble_future(matches, match_id, rng):
    """Copy of matches where everything unknown before match_id's kickoff is randomised."""
    d = matches.loc[match_id, "Date"]
    out = matches.copy()
    from_d = out["Date"] >= d
    n = int(from_d.sum())
    hg, ag = rng.integers(0, 6, n), rng.integers(0, 6, n)
    out.loc[from_d, "FTHG"], out.loc[from_d, "FTAG"] = hg, ag
    out.loc[from_d, "FTR"] = np.where(hg > ag, "H", np.where(hg == ag, "D", "A"))
    out.loc[from_d, "target"] = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    # make sure the match's own result really changes (a random draw could repeat it)
    own_hg = int(matches.loc[match_id, "FTHG"]) + int(rng.integers(1, 4))
    own_ag = int(matches.loc[match_id, "FTAG"])
    out.loc[match_id, ["FTHG", "FTAG"]] = [own_hg, own_ag]
    out.loc[match_id, "FTR"] = "H" if own_hg > own_ag else ("D" if own_hg == own_ag else "A")
    out.loc[match_id, "target"] = 0 if own_hg > own_ag else (1 if own_hg == own_ag else 2)
    for c in RESULT_COLS:
        if c in out.columns and c not in ("FTHG", "FTAG", "FTR", "target"):
            if out[c].dtype == object or str(out[c].dtype).startswith("str"):
                out.loc[from_d, c] = rng.choice(["H", "D", "A"], n)
            else:
                out.loc[from_d, c] = rng.integers(0, 25, n)
    odds_cols = [c for c in out.columns if c not in RESULT_COLS + IDENTITY_COLS
                 and pd.api.types.is_numeric_dtype(out[c])]
    after_d = out["Date"] > d
    out.loc[after_d, odds_cols] = out.loc[after_d, odds_cols] * rng.uniform(0.7, 1.3, (int(after_d.sum()), len(odds_cols)))
    return out


def same(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return bool(np.all((np.isclose(a, b, rtol=0, atol=1e-9)) | (np.isnan(a) & np.isnan(b))))


def check_team_news(rng, n_blocks=30):
    """Rows for the report: timing rule, AIS future-perturbation test, AIS canary."""
    if not os.path.exists(BLOCKS_PATH):
        print("  SKIPPED    team news: run match_news.py first")
        return []
    blocks = pd.read_csv(BLOCKS_PATH)
    usable = blocks[blocks["usable"]].copy()
    kick = pd.to_datetime(usable["kickoff_utc"], utc=True)
    late = ((pd.to_datetime(usable["first_published"], utc=True) >= kick)
            | (pd.to_datetime(usable["last_modified"], utc=True) >= kick)).sum()
    rows = [("team news timing (published and edited before kickoff)", len(usable), int(late), 0,
             "PASS" if late == 0 else "FAIL")]

    fpl = load_fpl()
    sample = usable.sample(min(n_blocks, len(usable)), random_state=SEED)
    cols = ["ais_minutes", "ais_attack", "n_key_out"]
    base = score_blocks(sample, fpl)[cols].to_numpy()
    shifted = sample.assign(kickoff_utc=(pd.to_datetime(sample["kickoff_utc"], utc=True)
                                         + pd.Timedelta(days=1)).astype(str))
    canary_base = score_blocks(shifted, fpl)[cols].to_numpy()
    leaky, caught = 0, 0
    for i in range(len(sample)):
        k = pd.Timestamp(sample.iloc[i]["kickoff_utc"])
        f2 = fpl.copy()
        future = f2["kickoff"] >= k
        f2.loc[future, "minutes"] = rng.integers(0, 91, int(future.sum()))
        f2.loc[future, "attack"] = rng.uniform(0, 2, int(future.sum()))
        leaky += not same(base[i], score_blocks(sample.iloc[[i]], f2)[cols].to_numpy()[0])
        caught += not same(canary_base[i], score_blocks(shifted.iloc[[i]], f2)[cols].to_numpy()[0])
    rows.append(("Absence Impact Score (team news + FPL)", len(sample), leaky, 0, "PASS" if leaky == 0 else "FAIL"))
    rows.append(("canary: AIS window includes match day", len(sample), caught, 0, "CAUGHT" if caught else "MISSED"))
    for name, n, k, _, verdict in rows:
        print(f"  {verdict:10s} {name:32s} leaking: {k}/{n}")
    return rows


def main():
    rng = np.random.default_rng(SEED)
    matches = load_matches()
    form = form_features(matches)
    eligible = matches.index[form.notna().all(axis=1) & (matches["Season"] > matches["Season"].min())]
    sample = (matches.loc[eligible].groupby("Season", group_keys=False)
              .apply(lambda g: g.sample(min(SAMPLES_PER_SEASON, len(g)), random_state=SEED))
              .index.tolist())
    print(f"Checking {len(sample)} matches ({SAMPLES_PER_SEASON} per season) across {len(GROUPS)} feature groups...\n")

    rows, unexpected = [], []
    for name, (fn, known) in GROUPS.items():
        base = fn(matches, sample)
        leaky = []
        for mid in sample:
            pert = fn(scramble_future(matches, mid, rng), [mid])
            if not same(base.loc[mid], pert.loc[mid]):
                leaky.append(mid)
        before = sum(matches.loc[m, "Date"] < pd.Timestamp(TRAIN_END) for m in leaky)
        if name.startswith("canary"):
            verdict = "CAUGHT" if leaky else "MISSED"
        elif not leaky:
            verdict = "PASS"
        elif known:
            verdict = "KNOWN LEAK"
        else:
            verdict = "FAIL"
            unexpected.append(name)
        rows.append((name, len(sample), len(leaky), before, verdict))
        print(f"  {verdict:10s} {name:32s} leaking matches: {len(leaky)}/{len(sample)}"
              + (f"  ({before} of them before {TRAIN_END})" if leaky else ""))
        if leaky and known:
            print(f"             note: {known}")

    rows += check_team_news(rng)
    unexpected += [r[0] for r in rows if r[4] in ("FAIL", "MISSED") and r[0] not in unexpected]
    report = pd.DataFrame(rows, columns=["feature_group", "matches_checked", "leaking_matches",
                                         f"leaking_before_{TRAIN_END}", "verdict"])
    canary_ok = report.loc[report["feature_group"].str.startswith("canary"), "leaking_matches"].iloc[0] > 0
    if not canary_ok:
        print("\nERROR: the canary feature was not flagged, so the check itself is not working.")
        unexpected.append("canary")
    print("\nResult:", "OK - no unexpected leakage." if not unexpected else f"LEAKAGE FOUND in: {unexpected}")
    return report, unexpected


if __name__ == "__main__":
    report, problems = main()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    report.to_csv(os.path.join(RESULTS_DIR, "leakage_check.csv"), index=False)
    sys.exit(1 if problems else 0)
