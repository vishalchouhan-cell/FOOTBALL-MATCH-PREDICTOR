"""Absence Impact Score (AIS): how much does a team lose through the players its team news
says are missing?

For every team-news block (match_news.py) and every player listed as injured, suspended,
unavailable or doubtful:
  1. find that player in the Fantasy Premier League data (name matching, see match_player);
  2. measure his importance over his team's last N matches BEFORE kickoff (config.yaml:
     players.window_matches):
       minutes_share = minutes played / minutes available (N x 90)
       attack_share  = his share of the team's expected goals + expected assists
                       (actual goals + assists where xG is not available, i.e. 2021-22)
  3. add them up, with doubtful players counting half (players.doubtful_weight).

Per team and match this gives:
  ais_minutes  - how many "regular starters" worth of minutes are missing (1.0 = one ever-present player)
  ais_attack   - share of the team's chance creation that is missing (0.25 = a quarter)
  n_key_out    - confirmed absentees who played at least half of the recent minutes
A long-term injured player has no recent minutes, so he adds ~0: the score measures NEW
absences of players the team has been relying on, which form features cannot know about.

If LLM extractions exist (llm_extract.py), the same scores are also computed from the
LLM's absence lists, in columns prefixed llm_ (and llmv1_ for the first prompt version),
so the extractors can be compared. absent_detail lists each matched absentee with his
recent minutes share and position (used by the web app).

Leakage: only matches that kicked off before the match being scored are used (asserted).
Run:    python src/absence_impact.py
Output: data/processed/team_news_features.csv
"""
import difflib
import glob
import json
import os
import re
import unicodedata

import numpy as np
import pandas as pd

from config import CFG, PROCESSED_DIR, ROOT

P_CFG = CFG["players"]
FPL_DIR = os.path.join(ROOT, *P_CFG["raw_dir"].split("/"))
BLOCKS_PATH = os.path.join(PROCESSED_DIR, "team_news_blocks.csv")
FEATURES_PATH = os.path.join(PROCESSED_DIR, "team_news_features.csv")
LLM_CSV = os.path.join(PROCESSED_DIR, "team_news_llm.csv")
SCORE_COLS = ["ais_minutes", "ais_attack", "n_key_out", "n_injured", "n_suspended", "n_unavailable",
              "n_doubtful", "names_total", "names_matched"]
FPL_TEAM_NAMES = {"Man Utd": "Man United", "Spurs": "Tottenham", "Sheffield Utd": "Sheffield United",
                  "Nott'm Forest": "Nott'm Forest", "Nottingham Forest": "Nott'm Forest"}
CONFIRMED = ["injured", "suspended", "unavailable"]
POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}   # FPL element_type
STATUS_WEIGHT = {"injured": 1.0, "suspended": 1.0, "unavailable": 1.0, "doubtful": P_CFG["doubtful_weight"]}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z' -]", "", s.lower().replace("’", "'")).strip()


def load_fpl(folders=None):
    """All seasons' player-match rows with a season-independent player id ('code').
    folders: season folders to read (default: every folder in data/raw/fpl)."""
    frames = []
    for folder in (sorted(glob.glob(os.path.join(FPL_DIR, "*"))) if folders is None else folders):
        season = os.path.basename(folder)
        gw = pd.read_csv(os.path.join(folder, "merged_gw.csv"), low_memory=False)
        raw = pd.read_csv(os.path.join(folder, "players_raw.csv"),
                          usecols=lambda c: c in ("id", "code", "first_name", "second_name", "web_name", "element_type"))
        raw["pos"] = raw["element_type"].map(POSITIONS) if "element_type" in raw.columns else None
        gw = gw.drop_duplicates(["element", "fixture"]).merge(raw, left_on="element", right_on="id", how="left")
        for c in ("expected_goals", "expected_assists"):
            if c not in gw.columns:
                gw[c] = np.nan
        gw["season"] = season
        frames.append(gw[["season", "code", "name", "first_name", "second_name", "web_name", "pos", "team", "fixture",
                          "kickoff_time", "minutes", "goals_scored", "assists",
                          "expected_goals", "expected_assists"]])
    fpl = pd.concat(frames, ignore_index=True)
    fpl["team"] = fpl["team"].replace(FPL_TEAM_NAMES)
    fpl["kickoff"] = pd.to_datetime(fpl["kickoff_time"], utc=True)
    xgi = fpl["expected_goals"] + fpl["expected_assists"]
    fpl["attack"] = xgi.where(xgi.notna(), fpl["goals_scored"] + fpl["assists"])
    return fpl


def team_fixtures(fpl):
    """Each team's fixtures in kickoff order: (team, season, fixture, kickoff)."""
    return (fpl[["team", "season", "fixture", "kickoff"]].drop_duplicates(["team", "season", "fixture"])
            .sort_values(["team", "kickoff"]).reset_index(drop=True))


def importance_table(fpl, fixtures, team, kickoff, n):
    """Per player: minutes_share and attack_share over the team's last n fixtures before kickoff."""
    past = fixtures[(fixtures["team"] == team) & (fixtures["kickoff"] < kickoff)].tail(n)
    if past.empty:
        return pd.DataFrame(columns=["code", "minutes_share", "attack_share"]), 0
    rows = fpl.merge(past[["team", "season", "fixture"]], on=["team", "season", "fixture"])
    assert (rows["kickoff"] < kickoff).all(), "leakage: a window row kicked off after the match"
    per = rows.groupby("code").agg(minutes=("minutes", "sum"), attack=("attack", "sum")).reset_index()
    team_attack = per["attack"].sum()
    per["minutes_share"] = per["minutes"] / (90.0 * len(past))
    per["attack_share"] = per["attack"] / team_attack if team_attack > 0 else 0.0
    return per[["code", "minutes_share", "attack_share"]], len(past)


def squad_candidates(fpl, team, season_rows_upto):
    """Players who appeared for this team (in any role) up to the match: name keys per code."""
    cand = season_rows_upto.drop_duplicates("code")
    out = []
    for code, first, second, web, full in cand[["code", "first_name", "second_name", "web_name", "name"]].itertuples(
            index=False, name=None):
        first, second, web, full = norm(first), norm(second), norm(web), norm(full)
        out.append({"code": code, "web": web, "full": full, "second": second, "first": first,
                    "last": second.split()[-1] if second else ""})
    return out


def match_player(name, candidates):
    """Guardian name ('Saka', 'J Fletcher', 'Douglas Luiz', 'De Ligt') -> FPL code, or None."""
    g = norm(name)
    if not g:
        return None
    steps = [
        lambda c: c["web"] == g,
        lambda c: c["full"] == g or f"{c['first']} {c['second']}" == g,
        lambda c: c["second"] == g or c["last"] == g,
        lambda c: bool(re.fullmatch(r"[a-z]\.? .+", g)) and c["first"][:1] == g[0]
                  and (c["second"].endswith(g.split(" ", 1)[1]) or c["web"].endswith(g.split(" ", 1)[1])),
        lambda c: re.search(rf"(^| ){re.escape(g)}$", c["full"]) is not None,
        # whole-word anywhere in the full name: 'Guimaraes' -> 'Bruno Guimaraes Rodriguez Moura'
        lambda c: re.search(rf"(^| ){re.escape(g)}( |$)", f"{c['full']} {c['first']} {c['second']}") is not None,
    ]
    for step in steps:
        hits = {c["code"] for c in candidates if step(c)}
        if len(hits) == 1:
            return hits.pop()
        if len(hits) > 1:
            return None  # ambiguous: better unmatched than wrong
    close = difflib.get_close_matches(g, [c["web"] for c in candidates], n=2, cutoff=0.85)
    if len(close) == 1:
        return next(c["code"] for c in candidates if c["web"] == close[0])
    return None


def score_blocks(blocks, fpl, source="rules"):
    fixtures = team_fixtures(fpl)
    position = fpl.dropna(subset=["pos"]).drop_duplicates("code", keep="last").set_index("code")["pos"]
    n = P_CFG["window_matches"]
    # each team's rows (original order), so every block searches its own team, not all of fpl
    by_team = {team: fpl[fpl["team"] == team] for team in blocks["team"].unique()}
    out = []
    for _, b in blocks.iterrows():
        kick = pd.Timestamp(b["kickoff_utc"])
        team_rows = by_team.get(b["team"], fpl.iloc[:0])
        imp, n_past = importance_table(team_rows, fixtures, b["team"], kick, n)
        imp = imp.set_index("code")
        upto = team_rows[(team_rows["kickoff"] < kick)
                         & (team_rows["kickoff"] > kick - pd.Timedelta(days=800))]  # 800 days: promoted teams' last top-flight spell
        cands = squad_candidates(fpl, b["team"], upto)
        rec = {"match_id": b["match_id"], "side": b["side"], "usable": b["usable"], "window_matches": n_past,
               "ais_minutes": 0.0, "ais_attack": 0.0, "n_key_out": 0, "names_total": 0, "names_matched": 0}
        absent = []
        for status in CONFIRMED + ["doubtful"]:
            players = json.loads(b[f"{source}_{status}"])
            rec[f"n_{status}"] = len(players)
            for p in players:
                code = match_player(p["name"], cands)
                rec["names_total"] += 1
                if code is None:
                    continue
                rec["names_matched"] += 1
                ms = float(imp["minutes_share"].get(code, 0.0))
                at = float(imp["attack_share"].get(code, 0.0))
                w = STATUS_WEIGHT[status]
                rec["ais_minutes"] += w * ms
                rec["ais_attack"] += w * at
                rec["n_key_out"] += int(status in CONFIRMED and ms >= 0.5)
                pos = position.get(code)
                absent.append(f"{p['name']} ({status}, {ms:.0%} mins" + (f", {pos})" if pos else ")"))
        rec["absent_detail"] = "; ".join(absent)
        out.append(rec)
    return pd.DataFrame(out)


def main():
    blocks = pd.read_csv(BLOCKS_PATH)
    fpl = load_fpl()
    feats = score_blocks(blocks, fpl)
    # LLM extractions: the current prompt (llm_) and any earlier prompt versions (llmv<N>_)
    sources = [("llm", LLM_CSV)] + [
        (os.path.basename(p)[len("team_news_"):-len(".csv")].replace("_", ""), p)
        for p in sorted(glob.glob(os.path.join(PROCESSED_DIR, "team_news_llm_v*.csv")))]
    for prefix, path in sources:
        if not os.path.exists(path):
            continue
        llm = pd.read_csv(path)
        cols = [f"{prefix}_{c}" for c in CONFIRMED + ["doubtful"]]
        lb = blocks.merge(llm[["match_id", "side"] + cols], on=["match_id", "side"])
        lf = score_blocks(lb, fpl, source=prefix)[["match_id", "side"] + SCORE_COLS + ["absent_detail"]]
        lf = lf.rename(columns={c: f"{prefix}_{c}" for c in SCORE_COLS + ["absent_detail"]})
        feats = feats.merge(lf, on=["match_id", "side"], how="left")
        print(f"{prefix}: extractions found for {len(lf)} blocks, {prefix}_ columns added.")
    feats.round(4).to_csv(FEATURES_PATH, index=False)
    u = feats[feats["usable"]]
    rate = u["names_matched"].sum() / max(u["names_total"].sum(), 1)
    print(f"Scored {len(feats)} team-news blocks ({len(u)} usable). Absentee names matched to FPL players: {rate:.1%}")
    print("Absence Impact Score per team (usable blocks):")
    print(u[["ais_minutes", "ais_attack", "n_key_out"]].describe().loc[["mean", "50%", "max"]].round(3).to_string())
    print(f"Teams missing at least one regular starter (>=50% of recent minutes): {(u['n_key_out'] > 0).mean():.0%}")
    top = u.sort_values("ais_minutes", ascending=False).head(3)
    for _, r in top.merge(blocks[["match_id", "side", "team", "Date"]], on=["match_id", "side"]).iterrows():
        print(f"  biggest: {r['team']} on {r['Date']}: ais_minutes {r['ais_minutes']:.2f} -> {r['absent_detail'][:150]}")
    print(f"Saved {FEATURES_PATH}")


if __name__ == "__main__":
    main()
