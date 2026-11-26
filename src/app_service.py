"""Back end of the web app: everything the API returns, without the web framework.

Past matches (2023-24 to 2025-26, with team news for both sides): every forecast shown is
OUT-OF-SAMPLE. The probabilities and explanations come from the walk-forward evaluation
(evaluate_news.py, explain_model.py), so the model that produced them was trained on earlier
seasons only and never saw the match.

Upcoming matches: produced by src/live.py with the final model (models/final_model.json) and
saved to data/live/upcoming.json; this module only reads that file.

Used by api/app.py. Can be tried without the web app:
    python src/app_service.py            (prints one match as JSON)
"""
import json
import os
import re
import unicodedata

import numpy as np
import pandas as pd

from config import CFG, MODELS_DIR, PROCESSED_DIR, RESULTS_DIR, ROOT
from match_news import BLOCKS_META_PATH, BLOCKS_PATH
from match_table import MATCH_TABLE

OUT = ["home", "draw", "away"]
STATS = "Logistic regression [form+ratings]"
GROUPS = ["Elo ratings", "Dixon-Coles model", "Home team form", "Away team form"]
NEWS_GROUP = "Team news (absences)"
STATUS_ORDER = {"suspended": 0, "unavailable": 1, "injured": 2, "doubtful": 3}
LIVE_PATH = os.path.join(ROOT, "data", "live", "upcoming.json")
GUARDIAN_URL = "https://www.theguardian.com/"

GROUP_TEXT = {
    "Elo ratings": "long-run team strength (Elo ratings)",
    "Dixon-Coles model": "the goals model (Dixon-Coles)",
    "Home team form": "{home_pos} recent form",
    "Away team form": "{away_pos} recent form",
    NEWS_GROUP: "the team news (missing players)",
}
FEATURE_TEXT = {
    "elo_home": "Elo rating of {home}", "elo_away": "Elo rating of {away}", "elo_diff": "Elo difference",
    "elo_home_win_exp": "Elo win expectation", "dc_home": "goals model: P(home win)",
    "dc_draw": "goals model: P(draw)", "dc_away": "goals model: P(away win)",
}


def season_label(s):
    return f"{int(s)}-{str(int(s) + 1)[-2:]}"


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


def possessive(name):
    """Leeds -> Leeds', Arsenal -> Arsenal's"""
    return f"{name}'" if name.endswith("s") else f"{name}'s"


def feature_text(col, home, away):
    if col in FEATURE_TEXT:
        return FEATURE_TEXT[col].format(home=home, away=away)
    side, rest = col.split("_", 1)
    return f"{home if side == 'home' else away}: {rest.replace('_', ' ')}"


DETAIL_RE = re.compile(r"([^;()]+?) \((\w+), (\d+)% mins(?:, (\w+))?\)")


def parse_detail(detail):
    """'Saka (injured, 95% mins, MID); ...' -> {'saka': (0.95, 'MID'), ...} (matched players only)."""
    return {norm(name): (int(share) / 100, pos or None)
            for name, _status, share, pos in DETAIL_RE.findall(str(detail or ""))}


def absentee_list(lists, detail):
    """Players named in the team news, with their share of the team's recent minutes when the
    player could be matched to the FPL data (None otherwise)."""
    shares = parse_detail(detail)
    players = []
    for status in STATUS_ORDER:
        for p in lists.get(status, []):
            share, pos = shares.get(norm(p["name"]), (None, None))
            players.append({"name": p["name"], "status": status, "detail": p.get("detail", ""),
                            "minutes_share": share, "position": pos,
                            "key": bool(share is not None and share >= 0.5 and status != "doubtful")})
    players.sort(key=lambda p: (STATUS_ORDER[p["status"]], -(p["minutes_share"] or 0)))
    return players


def explain_groups(groups, news, home, away, features=None):
    """Turn home-vs-away log-odds contributions into readable drivers."""
    items = [{"group": g, "logodds": float(v)} for g, v in groups.items()]
    if news is not None and not np.isnan(news):
        items.append({"group": NEWS_GROUP, "logodds": float(news)})
    for it in items:
        it["favours"] = home if it["logodds"] > 0 else away
        it["text"] = GROUP_TEXT[it["group"]].format(home=home, away=away, home_pos=possessive(home),
                                                    away_pos=possessive(away))
    ranked = sorted(items, key=lambda it: -abs(it["logodds"]))
    out = {"groups": items, "top_drivers": ranked[:3]}
    if features is not None:
        f = features.reindex(features.abs().sort_values(ascending=False).index)[:6]
        out["top_features"] = [{"feature": c, "text": feature_text(c, home, away), "logodds": float(v),
                                "favours": home if v > 0 else away} for c, v in f.items()]
    return out


def probs_dict(p):
    return {o: float(v) for o, v in zip(OUT, p)}


class NotFound(KeyError):
    """An unknown match id or upcoming key (the API answers 404). Any other KeyError is a bug and
    stays a server error; this is still a KeyError, so callers that catch KeyError keep working."""


class AppData:
    """Loads the evaluation outputs once and answers the API's questions."""

    def __init__(self):
        self.table = pd.read_csv(MATCH_TABLE, index_col="match_id", parse_dates=["Date"])
        self.pred = pd.read_csv(os.path.join(RESULTS_DIR, "news_eval_predictions.csv"), index_col=0)
        self.shap = pd.read_csv(os.path.join(RESULTS_DIR, "shap_values.csv"), index_col="match_id")
        feats = pd.read_csv(os.path.join(PROCESSED_DIR, "team_news_features.csv"))
        self.news = feats.set_index(["match_id", "side"])
        llm_path = os.path.join(PROCESSED_DIR, "team_news_llm.csv")
        self.llm = pd.read_csv(llm_path).set_index(["match_id", "side"]) if os.path.exists(llm_path) else None
        # team_news_blocks.csv holds the Guardian article text and stays local (.gitignore); a fresh
        # clone has the same rows without the text, which is all the app needs (article link and time,
        # rule-based lists). With neither file the app still works, without article links.
        path = next((p for p in (BLOCKS_PATH, BLOCKS_META_PATH) if os.path.exists(p)), None)
        self.blocks = (pd.read_csv(path, usecols=lambda c: c != "block_text").set_index(["match_id", "side"])
                       if path else None)
        self.variant = "ais_llm" if "stats:ais_llm|home" in self.pred.columns else "ais_rules"
        self.prefix = "llm_" if self.variant == "ais_llm" else ""
        with open(os.path.join(MODELS_DIR, "final_model.json"), encoding="utf-8") as f:
            self.model_spec = json.load(f)

    # ------------------------------------------------------------------ lists
    def seasons(self):
        return [{"season": int(s), "label": season_label(s)} for s in sorted(self.pred["Season"].unique())]

    def teams(self):
        t = self.table.loc[self.pred.index]
        return sorted(set(t["HomeTeam"]) | set(t["AwayTeam"]))

    def match_list(self, season=None, team=None):
        idx = self.pred.index
        t = self.table.loc[idx]
        if season is not None:
            t = t[t["Season"] == int(season)]
        if team:
            t = t[(t["HomeTeam"] == team) | (t["AwayTeam"] == team)]
        rows = []
        for mid, r in t.sort_values("Date", ascending=False).iterrows():
            ais = {s: self._ais(mid, s) for s in ("home", "away")}
            p0 = self._p(mid, "stats:none")
            p1 = self._p(mid, f"stats:{self.variant}")
            rows.append({"id": int(mid), "date": r["Date"].strftime("%Y-%m-%d"), "season": int(r["Season"]),
                         "home": r["HomeTeam"], "away": r["AwayTeam"],
                         "score": f"{int(r['FTHG'])}-{int(r['FTAG'])}", "outcome": OUT[int(r["target"])],
                         "ais_home": ais["home"], "ais_away": ais["away"],
                         "news_shift_home_pts": round(100 * (p1[0] - p0[0]), 1)})
        return rows

    # ------------------------------------------------------------------ one match
    def _p(self, mid, name):
        return self.pred.loc[mid, [f"{name}|{o}" for o in OUT]].to_numpy(dtype=float)

    def _ais(self, mid, side):
        try:
            return round(float(self.news.loc[(mid, side), f"{self.prefix}ais_minutes"]), 2)
        except KeyError:
            return None

    def _lists(self, mid, side):
        """Absence lists from the LLM extraction (rule-based parser as fallback, empty without either)."""
        if self.prefix == "llm_" and self.llm is not None and (mid, side) in self.llm.index:
            row, src = self.llm.loc[(mid, side)], "llm"
        elif self.blocks is not None and (mid, side) in self.blocks.index:
            row, src = self.blocks.loc[(mid, side)], "rules"
        else:
            return {s: [] for s in STATUS_ORDER}
        return {s: json.loads(row[f"{src}_{s}"]) if isinstance(row[f"{src}_{s}"], str) else []
                for s in STATUS_ORDER}

    def _article(self, mid):
        """Link and publication time of the team-news article (None without a blocks file)."""
        if self.blocks is None or (mid, "home") not in self.blocks.index:
            return {"article_url": None, "published": None, "hours_before_kickoff": None}
        blk = self.blocks.loc[(mid, "home")]
        return {"article_url": GUARDIAN_URL + str(blk["article_id"]),
                "published": str(blk["first_published"])[:16],
                "hours_before_kickoff": float(blk["hours_before_kickoff"])}

    def match_detail(self, mid):
        mid = int(mid)
        if mid not in self.pred.index:
            raise NotFound(f"match {mid} is not in the evaluated matches with team news")
        r = self.table.loc[mid]
        home, away = r["HomeTeam"], r["AwayTeam"]
        sv = self.shap.loc[mid]
        groups = {g: sv[g] for g in GROUPS}
        news_term = sv.get(NEWS_GROUP, np.nan)
        feats = sv[[c for c in sv.index if c.startswith("f:")]].rename(lambda c: c[2:])
        expl = explain_groups(groups, news_term, home, away, feats)
        expl["baseline"] = float(sv["baseline"])
        sides = {}
        for side, team in (("home", home), ("away", away)):
            row = self.news.loc[(mid, side)]
            players = absentee_list(self._lists(mid, side), row.get(f"{self.prefix}absent_detail", row["absent_detail"]))
            sides[side] = {"team": team, "ais": self._ais(mid, side),
                           "key_out": int(row[f"{self.prefix}n_key_out"]), "players": players}
        p0, p1 = self._p(mid, "stats:none"), self._p(mid, f"stats:{self.variant}")
        return {
            "kind": "past", "id": mid, "season": season_label(r["Season"]),
            "date": r["Date"].strftime("%Y-%m-%d"), "home": home, "away": away,
            "result": {"home_goals": int(r["FTHG"]), "away_goals": int(r["FTAG"]), "outcome": OUT[int(r["target"])]},
            "forecast": {"without_news": probs_dict(p0), "with_news": probs_dict(p1),
                         "bookmaker_pre_match": probs_dict(r[[f"market_open_{o}" for o in OUT]]),
                         "bookmaker_closing": probs_dict(r[[f"market_close_{o}" for o in OUT]])},
            "news": {"source": "LLM extraction" if self.prefix else "rule-based parser", **self._article(mid),
                     "home": sides["home"], "away": sides["away"],
                     "gap": None if sides["home"]["ais"] is None else round(sides["away"]["ais"] - sides["home"]["ais"], 2)},
            "explanation": expl,
            "note": "Out-of-sample: produced by the model trained on seasons before " + season_label(r["Season"]),
        }

    # ------------------------------------------------------------------ upcoming
    @staticmethod
    def upcoming():
        if not os.path.exists(LIVE_PATH):
            return {"status": "none", "message": "No upcoming round prepared yet. Run update_upcoming.bat "
                                                 "(or press Refresh) to fetch the latest team news."}
        with open(LIVE_PATH, encoding="utf-8") as f:
            return json.load(f)

    def upcoming_detail(self, key):
        data = self.upcoming()
        for m in data.get("matches", []):
            if m["key"] == key:
                return m
        raise NotFound(f"upcoming match {key} not found")

    # ------------------------------------------------------------------ about
    def about(self):
        res = {}
        for name, path in (("market_signal", "news_market_signal.csv"), ("ablation", "ablation_table.csv"),
                           ("extraction", "extraction_eval.csv"), ("calibration", "calibration_final.csv")):
            p = os.path.join(RESULTS_DIR, path)
            if os.path.exists(p):
                res[name] = pd.read_csv(p).round(4).replace({np.nan: None}).to_dict(orient="records")
        spec = self.model_spec
        return {"model": {"name": spec.get("name"), "features": len(spec["features"]),
                          "trained_on_matches": spec.get("trained_on_matches"),
                          "seasons": [season_label(s) for s in spec.get("seasons", [])],
                          "news_effect_per_starter": spec.get("news", {}).get("effect_per_unit"),
                          "llm": CFG["llm"]["model"]},
                "matches_with_news": int(len(self.pred)), "results": res}


REASON_SOURCE = {"Elo ratings": "elo", "Dixon-Coles model": "dixon_coles", "Home team form": "form_home",
                 "Away team form": "form_away", NEWS_GROUP: "news"}


def brief_facts(m):
    """The only facts the match brief may use (no result, so a past brief reads as pre-match).
    Percentages are rounded once here, so the brief, its check and the page show the same numbers."""
    p0 = m["forecast"]["without_news"]
    p1 = m["forecast"].get("with_news")
    pct = lambda p: {o: int(round(100 * p[o])) for o in ("home", "draw", "away")}   # noqa: E731
    model = pct(p1 or p0)
    favourite = None
    if model["home"] != model["away"]:
        favourite = "home" if model["home"] > model["away"] else "away"
    facts = {"home": m["home"], "away": m["away"], "model": model, "favourite": favourite,
             "reasons": [{"source": REASON_SOURCE[d["group"]], "text": d["text"], "favours": d["favours"]}
                         for d in m["explanation"]["top_drivers"]],
             "news": None}
    if m.get("news"):
        news = {}
        for side in ("home", "away"):
            players = m["news"][side]["players"]
            doubtful = list(dict.fromkeys(p["name"] for p in players
                                          if p["status"] == "doubtful" and (p["minutes_share"] or 0) >= 0.5))
            # a player the article lists both as out and as doubtful is described as doubtful
            news[side] = {"missing": list(dict.fromkeys(p["name"] for p in players
                                                        if p["key"] and p["name"] not in doubtful)),
                          "doubtful": doubtful}
        effect = None
        if p1:
            side = "home" if p1["home"] >= p0["home"] else "away"     # the side the news moved towards
            before = pct(p0)[side]
            if before != model[side]:
                effect = {"side": side, "before": before, "after": model[side]}
        news["effect"] = effect
        facts["news"] = news
    return facts


if __name__ == "__main__":
    app = AppData()
    first = app.match_list()[0]
    print(json.dumps(app.match_detail(first["id"]), indent=1, ensure_ascii=False)[:3000])
