"""Upcoming round: latest Guardian team news -> absences -> forecast with the final model.

    python src/live.py                     (or update_upcoming.bat, or Refresh in the web app)

 1. this season's results so far   football-data.co.uk  -> data/live/<league>_<season>.csv
 2. this season's FPL player data   vaastav/Fantasy-Premier-League -> data/live/fpl/<season>/
 3. the latest "Premier League team news: predicted line-ups" article (Guardian API, key in .env)
 4. split it into matches and team blocks (match_news.py); absences by the LLM (llm_extract.py),
    or by the rule-based parser if Ollama is not running. As in the evaluation, a match's team
    news is used only if the article was first published AND last modified before kickoff
 5. features for each fixture from all matches played so far - the same code as the evaluation
 6. Absence Impact Scores (absence_impact.py), forecast and explanation (models/final_model.json)
 7. bookmaker odds for the fixtures if football-data.co.uk has published them (fixtures.csv)
Output: data/live/upcoming.json, read by the web app. Live files stay out of data/raw, so the
evaluation and the report never change when the app is updated.

Replay mode (testing, no downloads):  python src/live.py --as-of 2026-02-21  [--check]
  pretends today is that date: only matches played before it, and the team-news article
  published in the week before it, from the files already in data/. The features of the first
  match day can be compared with the evaluation's match table (they must be identical).
  A replay is saved to data/live/replay.json and never replaces the app's upcoming round. The
  final model was trained on the seasons listed in models/final_model.json (2020-21 to 2025-26),
  so a replay of those seasons is IN-SAMPLE: a check of the pipeline, not a test of the forecasts.
"""
import argparse
import difflib
import glob
import io
import json
import os
import re
import sys
import traceback
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

try:   # optional: check HTTPS certificates with the operating system's certificate store
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    truststore = None

import absence_impact as AI
import match_news as MN
from app_service import OUT, absentee_list, explain_groups, probs_dict, season_label
from config import CFG, LEAGUE_CODE, ROOT
from explain_model import FEATURES, FinalModel, group_of
from match_table import DC_COLS, build_match_table, form_features, load_matches, market_probabilities
from ratings import DixonColes, elo_features, season_of

LIVE_DIR = os.path.join(ROOT, "data", "live")
OUT_PATH = os.path.join(LIVE_DIR, "upcoming.json")
REPLAY_PATH = os.path.join(LIVE_DIR, "replay.json")        # replays never replace the app's round
LOG_PATH = os.path.join(ROOT, "logs", "live_log.txt")      # tracebacks of unexpected errors
RESULT_COLS = ["Date", "HomeTeam", "AwayTeam", "FTR"]      # what a results file must have
# the address used by the site's own download links: its certificate does not cover "www."
FD_SEASON_URL = "https://football-data.co.uk/mmz4281/{code}/{league}.csv"
FD_FIXTURES_URL = "https://football-data.co.uk/fixtures.csv"
DAY_NAMES = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
SUFFIXES = ["", " city", " united", " town", " county", " athletic", " albion", " rovers", " wanderers",
            " hotspur", " forest", " fc"]
UK = "Europe/London"


class LiveError(Exception):
    pass


def fd_get(url, timeout=60):
    """GET a public football-data.co.uk file with normal certificate checks. Its HTTPS certificate
    chain is incomplete: browsers repair that themselves, plain Python refuses it
    (CERTIFICATE_VERIFY_FAILED). With the optional package truststore installed, Python checks the
    certificate with the operating system's own certificate store, which repairs it like a browser."""
    try:
        return requests.get(url, timeout=timeout)
    except requests.exceptions.SSLError:
        hint = ("(Installing truststore may help:  pip install truststore)  " if truststore is None else "")
        raise LiveError(
            f"The secure connection to football-data.co.uk was refused {hint}- if your browser also says "
            "'your connection is not private' for this site, your network is blocking it (campus and office "
            "networks often block betting-odds sites). Run update_upcoming.bat once on another network, e.g. "
            "a phone hotspot: the results file is saved in data/live and reused afterwards on any network.") from None


def log(msg, logs):
    print(msg)
    logs.append(msg)


# ---------------------------------------------------------------------------
# 1-2. downloads
# ---------------------------------------------------------------------------

def season_code(season):
    return f"{season % 100:02d}{(season + 1) % 100:02d}"


def decode(raw):
    """football-data files: UTF-8 with a byte-order mark (new) or Latin-1 (older)."""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def read_fd_csv(text):
    text = text.lstrip("\ufeff")
    df = pd.read_csv(io.StringIO(text))
    df = df.dropna(subset=["HomeTeam", "AwayTeam"])
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    return df


def results_table(raw, season, name):
    """A football-data results file (bytes) as a table, after checking that it really is one, for
    this season: an error page sent as a normal download, or an old browser download, is never
    used or saved."""
    try:
        df = read_fd_csv(decode(raw))
    except (ValueError, KeyError) as e:          # pandas parse errors are ValueErrors
        raise LiveError(f"{name} is not a football-data.co.uk results file ({type(e).__name__})") from None
    missing = [c for c in RESULT_COLS if c not in df.columns]
    if missing:
        raise LiveError(f"{name} is not a football-data.co.uk results file (no {', '.join(missing)} column)")
    first = df["Date"].min()
    if pd.notna(first) and season_of(first) != season:
        raise LiveError(f"{name} holds the {season_label(season_of(first))} results, not {season_label(season)}")
    return df


def download_results(season, logs):
    """This season's results so far. A download is checked before it replaces the copy saved in
    data/live/; if the download fails, the newest valid copy saved earlier (by this script or by
    hand from the browser) is used instead, with a note in the log."""
    url = FD_SEASON_URL.format(code=season_code(season), league=LEAGUE_CODE)
    path = os.path.join(LIVE_DIR, f"{LEAGUE_CODE}_{season}.csv")
    manual = os.path.join(LIVE_DIR, f"{LEAGUE_CODE}.csv")          # name a browser download gets
    os.makedirs(LIVE_DIR, exist_ok=True)
    try:
        r = fd_get(url)
        if r.status_code == 404:
            raise LiveError(f"football-data.co.uk has no file for {season_label(season)} yet ({url})")
        r.raise_for_status()
        df = results_table(r.content, season, "The downloaded results file")
        with open(path + ".tmp", "wb") as f:      # write aside, then swap: never a half-written copy
            f.write(r.content)
        os.replace(path + ".tmp", path)
    except (LiveError, requests.RequestException) as e:
        saved = sorted((p for p in (manual, path) if os.path.exists(p)), key=os.path.getmtime, reverse=True)
        for p in saved:                           # newest first
            try:
                with open(p, "rb") as f:
                    df = results_table(f.read(), season, f"The saved file {os.path.basename(p)}")
            except LiveError as bad:
                log(f"{bad}; not used", logs)
                continue
            age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(p))
            log(f"Download failed, using the saved file {os.path.basename(p)} "
                f"({age.days} days old): {e}", logs)
            break
        else:
            raise LiveError(str(e)) from None
    log(f"Results {season_label(season)}: {df['FTR'].notna().sum()} matches played so far", logs)
    return df


def download_fpl(season, logs):
    from collect_players import FILES, download
    folder = os.path.join(LIVE_DIR, "fpl", f"{season}-{str(season + 1)[-2:]}")
    os.makedirs(folder, exist_ok=True)
    base = CFG["players"]["source"]
    for name, rel in FILES.items():
        text = download(f"{base}/{os.path.basename(folder)}/{rel}")
        if text is None:
            log(f"FPL data for {os.path.basename(folder)} not available ({rel}); absences will be listed "
                "without player importance", logs)
            return None
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(text)
    log(f"FPL player data {os.path.basename(folder)} downloaded", logs)
    return folder


def download_fixture_odds(logs):
    try:
        r = fd_get(FD_FIXTURES_URL)
        r.raise_for_status()
        df = read_fd_csv(decode(r.content))
        df = df[df["Div"] == LEAGUE_CODE]
        log(f"Bookmaker odds for {len(df)} upcoming {LEAGUE_CODE} fixtures", logs)
        return df
    except Exception as e:                       # odds are optional
        log(f"No bookmaker odds for the fixtures ({type(e).__name__})", logs)
        return None


# ---------------------------------------------------------------------------
# 3-4. team news
# ---------------------------------------------------------------------------

def latest_article(now, logs, as_of=False):
    if as_of:                                   # replay: the stored articles
        arts = MN.load_articles()
        arts = arts[(arts["first_published"] < now) & (arts["first_published"] > now - timedelta(days=7))]
    else:
        import collect_news as CN
        try:
            key = CN.read_api_key()
            recs, _ = CN.fetch_range(requests.Session(), key, (now - timedelta(days=8)).date(), now.date())
        except SystemExit as e:                 # collect_news stops scripts with sys.exit
            raise LiveError(str(e)) from None
        arts = pd.DataFrame(recs)
        if arts.empty:
            raise LiveError("The Guardian API returned no Premier League articles for the last week")
        arts = arts[arts["title"].fillna("").str.contains(MN.TITLE_PATTERN)].copy()
        for c in ("first_published", "last_modified"):
            arts[c] = pd.to_datetime(arts[c], utc=True)
    if arts.empty:
        raise LiveError("No 'predicted line-ups' article in the last week")
    art = arts.sort_values("first_published").iloc[-1]
    log(f"Team news: '{art['title']}' published {art['first_published']:%a %d %b %H:%M} UTC", logs)
    return art


def team_aliases(teams):
    """match_news aliases plus every team name in this season's data (for promoted teams)."""
    aliases = dict(MN.TEAM_ALIASES)
    for t in teams:
        for suf in SUFFIXES:
            aliases.setdefault((t.lower() + suf).strip(), t)
    return aliases


def split_article(body, aliases):
    alt = "|".join(re.escape(a).replace("'", "['’]") for a in sorted(aliases, key=len, reverse=True))
    header = re.compile(rf"\b(?P<home>{alt}) v (?P<away>{alt}) (?P<day>{'|'.join(DAY_NAMES)})\b"
                        r"(?P<time>\s*\d{1,2}(?:\.\d{2})?\s*[ap]m)?", re.I)
    out = []
    for piece in body.split("***"):
        hits = list(header.finditer(piece))
        for h, nxt in zip(hits, hits[1:] + [None]):
            out.append((h, piece[h.start(): nxt.start() if nxt else len(piece)]))
    return out


def kickoff_from(published, day, time_txt):
    """Next date on/after publication (UK time) with that weekday; time from the header if given."""
    local = published.tz_convert(UK)
    target = DAY_NAMES.index(day.lower())
    date = (local + timedelta(days=(target - local.weekday()) % 7)).date()
    hh, mm = 15, 0
    m = re.search(r"(\d{1,2})(?:\.(\d{2}))?\s*([ap]m)", time_txt or "", re.I)
    if m:
        hh = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "pm" else 0)
        mm = int(m.group(2) or 0)
    return pd.Timestamp(datetime(date.year, date.month, date.day, hh, mm)).tz_localize(UK).tz_convert("UTC")


def news_problem(art, kickoff, now, replay):
    """Why the article's text must not be used for a forecast before this kickoff (None if it may).
    The evaluation's rule (match_news.py): the article was first published AND last modified before
    kickoff, so that the text in hand holds nothing learned after kickoff."""
    published, changed = art["first_published"], art["last_modified"]
    if published >= kickoff:
        return f"the article was published after kickoff ({published:%a %d %b %H:%M} UTC)"
    if pd.isna(changed):
        # a live download is the article as it is now: safe for a kickoff still to come
        return None if (not replay and kickoff > now) else "the time of the article's last change is unknown"
    if changed >= kickoff:
        return f"the article was last changed after kickoff ({changed:%a %d %b %H:%M} UTC)"
    return None


def extract(team, text, use_llm, logs):
    """Absence lists for one block: LLM (as in the evaluation), rule-based parser as fallback."""
    if use_llm:
        try:
            import llm_extract as LX
            raw = LX.ask(requests.Session(), team, text)
            lists, _dropped = LX.clean(raw, text)
            if lists is not None:
                return lists, "llm"
        except Exception as e:
            log(f"  LLM failed for {team} ({type(e).__name__}); using the rule-based parser", logs)
    parsed = MN.parse_fields(text)
    return {f.lower(): parsed[f] for f in MN.ABSENCE_FIELDS}, "rules"


def llm_available():
    try:
        r = requests.get(f"{CFG['llm']['url']}/api/tags", timeout=5)
        names = {m.get("name") for m in r.json().get("models", [])}
        return CFG["llm"]["model"] in names or f"{CFG['llm']['model']}:latest" in names
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 5. features
# ---------------------------------------------------------------------------

def team_batches(fixtures):
    """Row positions of the fixtures in batches in which no team appears twice, earliest fixtures
    first (a single round is a single batch)."""
    batches = []                                  # (positions, teams) of each batch
    for pos in fixtures.sort_values("Date", kind="stable").index:
        pair = {fixtures.at[pos, "HomeTeam"], fixtures.at[pos, "AwayTeam"]}
        batch = next((b for b in batches if not pair & b[1]), None)
        if batch is None:
            batch = ([], set())
            batches.append(batch)
        batch[0].append(pos)
        batch[1].update(pair)
    return [sorted(positions) for positions, _ in batches]


def fixture_features(played, fixtures):
    """Form, Elo and Dixon-Coles features for fixtures, from the played matches only.

    Row i of the result belongs to fixtures.iloc[i], whatever the order of their dates. The shared
    feature code takes every row as a played match, so a fixture (no result yet) would spoil the
    form and Elo of a later fixture of the same team: each batch in which no team appears twice is
    therefore added to the played matches on its own."""
    fx = fixtures[["Date", "HomeTeam", "AwayTeam"]].reset_index(drop=True)
    base = played[["Date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HS", "AS"]]
    parts = []
    for batch in team_batches(fx):
        rows = fx.loc[batch].copy()
        rows["Season"] = rows["Date"].map(season_of)
        for c in ("FTHG", "FTAG", "HS", "AS"):
            rows[c] = np.nan
        rows["FTR"] = None
        rows["fixture"] = batch                   # input position, to return the rows in that order
        allm = pd.concat([base, rows], ignore_index=True).sort_values("Date", kind="stable").reset_index(drop=True)
        is_fix = allm["fixture"].notna()
        parts.append(pd.concat([allm.loc[is_fix, ["fixture", "Date", "HomeTeam", "AwayTeam"]],
                                form_features(allm)[is_fix], elo_features(allm)[is_fix]], axis=1))
    feats = pd.concat(parts).sort_values("fixture").drop(columns="fixture").reset_index(drop=True)
    dc = DixonColes().fit(played, fx["Date"].min()).predict(fx["HomeTeam"], fx["AwayTeam"])
    return pd.concat([feats, pd.DataFrame(dc, columns=DC_COLS)], axis=1)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def build(as_of=None, use_llm=None):
    logs, warnings = [], []
    replay = as_of is not None
    now = pd.Timestamp(as_of, tz="UTC") if replay else pd.Timestamp(datetime.now(timezone.utc))
    season = season_of(now.tz_convert(None))
    history = load_matches()
    cur_season = None
    if replay:
        played = history[pd.to_datetime(history["Date"]) < now.tz_convert(None).normalize()].copy()
        fpl_folders = None
        odds = None
    else:
        cur = download_results(season, logs)
        cur = cur.dropna(subset=["FTR"]).copy()
        cur["Season"] = season
        cur["target"] = cur["FTR"].map({"H": 0, "D": 1, "A": 2})
        cur_season = cur.reset_index(drop=True)
        played = pd.concat([history[history["Season"] < season], cur], ignore_index=True)
        live_fpl = download_fpl(season, logs)
        fpl_folders = sorted(glob.glob(os.path.join(AI.FPL_DIR, "*"))) + ([live_fpl] if live_fpl else [])
        odds = download_fixture_odds(logs)
    played = played.sort_values("Date").reset_index(drop=True)

    art = latest_article(now, logs, as_of=replay)
    teams = sorted(set(played.loc[played["Season"] == played["Season"].max(), "HomeTeam"])
                   | set(played.loc[played["Season"] == played["Season"].max(), "AwayTeam"]))
    aliases = team_aliases(teams)
    known = sorted(set(played["HomeTeam"]) | set(played["AwayTeam"]))

    def canon(name):
        c = aliases.get(name.strip().lower().replace("’", "'"))
        if c:
            return c
        close = difflib.get_close_matches(name.title(), known, n=1, cutoff=0.75)
        return close[0] if close else None

    all_fx = []
    for h, section in split_article(art["body"], aliases):
        home, away = canon(h.group("home")), canon(h.group("away"))
        if home is None or away is None:
            warnings.append(f"Unknown team in '{h.group(0)}'")
            continue
        kick = kickoff_from(art["first_published"], h.group("day"), h.group("time"))
        hb, ab = MN.split_section(section, home, away)
        if hb is None:
            warnings.append(f"Could not split {home} v {away} into team blocks")
            continue
        all_fx.append({"HomeTeam": home, "AwayTeam": away, "Date": kick.tz_convert(None).normalize(),
                       "kickoff_utc": kick, "blocks": {"home": hb, "away": ab}})
    if not all_fx:
        raise LiveError("Could not find any matches in the latest team-news article")
    fixtures = [f for f in all_fx if f["kickoff_utc"] > now]
    if fixtures:
        mode, feat_played = "upcoming", played
        log(f"Fixtures still to play in the article: {len(fixtures)}", logs)
    else:
        # the round in the article has been played: forecast it as it would have been made
        # before kickoff, from the matches played before the article only, and show the results
        mode, fixtures = "last_round", all_fx
        cutoff = art["first_published"].tz_convert(UK).tz_localize(None).normalize()
        feat_played = played[played["Date"] < cutoff].reset_index(drop=True)
        log(f"All {len(fixtures)} matches in the latest article have been played: showing that round as "
            "forecast before kickoff, with the results", logs)
    # the article's current text may have been edited after a kickoff (last round, replays): such a
    # match is forecast without its team news, as the evaluation drops it too
    for f in fixtures:
        problem = news_problem(art, f["kickoff_utc"], now, replay)
        if problem:
            f["news_unused"] = f"Team news not used: {problem}, so it may hold news from after kickoff"
            warnings.append(f"{f['HomeTeam']} v {f['AwayTeam']}: {f['news_unused']}")
    feats = fixture_features(feat_played, pd.DataFrame(fixtures))

    # absences
    use_llm = llm_available() if use_llm is None else use_llm
    log("Extracting absences with " + (f"the LLM ({CFG['llm']['model']})" if use_llm
                                         else "the rule-based parser (Ollama is not running)"), logs)
    block_rows, sources = [], set()
    for i, f in enumerate(fixtures):
        if f.get("news_unused"):
            continue
        for side in ("home", "away"):
            team = f["HomeTeam"] if side == "home" else f["AwayTeam"]
            lists, src = extract(team, f["blocks"][side], use_llm, logs)
            sources.add(src)
            block_rows.append({"match_id": i, "side": side, "team": team, "usable": True,
                               "kickoff_utc": f["kickoff_utc"], "block_text": f["blocks"][side],
                               **{f"x_{s}": json.dumps(lists.get(s, []), ensure_ascii=False)
                                  for s in ("injured", "doubtful", "suspended", "unavailable")}})
    blocks = pd.DataFrame(block_rows)
    fpl = AI.load_fpl(fpl_folders)
    fpl_teams = set(fpl["team"].unique())
    rename = {t: (difflib.get_close_matches(t, teams, n=1, cutoff=0.6) or [t])[0]
              for t in fpl_teams if t not in known}
    fpl["team"] = fpl["team"].replace(rename)
    scores = AI.score_blocks(blocks, fpl, source="x").set_index(["match_id", "side"]) if block_rows else None

    model = FinalModel.load()
    truth_source = history if replay else cur_season
    matches = []
    for i, f in enumerate(fixtures):
        gap = news = None                         # stays None if the team news may not be used
        if not f.get("news_unused"):
            side_info, ais = {}, {}
            for side, team in (("home", f["HomeTeam"]), ("away", f["AwayTeam"])):
                sc = scores.loc[(i, side)]
                b = blocks[(blocks["match_id"] == i) & (blocks["side"] == side)].iloc[0]
                lists = {s: json.loads(b[f"x_{s}"]) for s in ("injured", "doubtful", "suspended", "unavailable")}
                ais[side] = float(sc["ais_minutes"])
                side_info[side] = {"team": team, "ais": round(ais[side], 2), "key_out": int(sc["n_key_out"]),
                                   "players": absentee_list(lists, sc["absent_detail"]),
                                   "names_matched": int(sc["names_matched"]), "names_total": int(sc["names_total"])}
            gap = ais["away"] - ais["home"]
            news = {"source": "LLM extraction" if "llm" in sources else "rule-based parser",
                    "article_url": art.get("url") or MN_URL(art), "published": f"{art['first_published']:%Y-%m-%d %H:%M}",
                    "hours_before_kickoff": round((f["kickoff_utc"] - art["first_published"]).total_seconds() / 3600, 1),
                    "home": side_info["home"], "away": side_info["away"], "gap": round(gap, 2)}
        bm, result = (replay_truth(truth_source, f) if (replay or mode == "last_round") else
                      (bookmaker(odds, f) if odds is not None else None, None))
        matches.append(forecast_entry(model, feats.loc[i, FEATURES], f, gap, news, bm, result,
                                      "played" if result else "upcoming", warnings))

    # the next fixtures whose team news is not out yet (statistics-only forecasts)
    if odds is not None and len(odds):
        taken = {(f["HomeTeam"], f["AwayTeam"]) for f in fixtures}
        nxt = odds[[(h, a) not in taken for h, a in zip(odds["HomeTeam"], odds["AwayTeam"])]].copy()
        nxt = nxt[nxt["HomeTeam"].isin(known) & nxt["AwayTeam"].isin(known)]
        if len(nxt):
            nxt["kickoff_utc"] = [kickoff_from_date(d, t) for d, t in zip(nxt["Date"], nxt.get("Time", ["15:00"] * len(nxt)))]
            nxt = nxt[nxt["kickoff_utc"] > now].sort_values("kickoff_utc").reset_index(drop=True)
            nf = [{"HomeTeam": r["HomeTeam"], "AwayTeam": r["AwayTeam"], "Date": r["Date"].normalize(),
                   "kickoff_utc": r["kickoff_utc"]} for _, r in nxt.iterrows()]
            if nf:
                nfeats = fixture_features(played, pd.DataFrame(nf))
                for i, f in enumerate(nf):
                    matches.append(forecast_entry(model, nfeats.loc[i, FEATURES], f, None, None,
                                                  bookmaker(odds, f), None, "no_news", warnings))
                log(f"Next fixtures without team news yet: {len(nf)}", logs)

    n_in = sum(m["in_sample"] for m in matches)
    if n_in:
        s0, s1 = model.spec["seasons"]
        warnings.append(f"In-sample: {n_in} of these matches are from the seasons the final model was trained "
                        f"on ({season_label(s0)} to {season_label(s1)}), results included, so their forecasts "
                        "are not a test of the model (the walk-forward evaluation is)")
    out = {"status": "ok", "mode": mode, "generated_at": f"{pd.Timestamp.now(tz=UK):%Y-%m-%d %H:%M} UK",
           "as_of": f"{now:%Y-%m-%d}" if replay else None, "replay": replay, "in_sample": n_in > 0,
           "article": {"title": art["title"], "url": art.get("url") or MN_URL(art),
                       "published": f"{art['first_published']:%Y-%m-%d %H:%M} UTC"},
           "extractor": sorted(sources), "matches": matches, "warnings": warnings, "log": logs}
    return out, feats, fixtures


def kickoff_from_date(date, time_txt):
    hh, mm = 15, 0
    m = re.match(r"(\d{1,2}):(\d{2})", str(time_txt or ""))
    if m:
        hh, mm = int(m.group(1)), int(m.group(2))
    d = pd.Timestamp(date)
    return pd.Timestamp(datetime(d.year, d.month, d.day, hh, mm)).tz_localize(UK).tz_convert("UTC")


def forecast_entry(model, x, f, gap, news, bm, result, state, warnings):
    """One fixture for the app: forecasts with/without news, explanation, news, result if played."""
    x = x.astype(float).copy()
    missing = [c for c in FEATURES if np.isnan(x[c])]
    if missing:
        x[missing] = np.array(model.mean)[[FEATURES.index(c) for c in missing]]   # = the average match
        warnings.append(f"{f['HomeTeam']} v {f['AwayTeam']}: {len(missing)} features unavailable "
                        "(not enough recent matches), set to the average")
    xv = x.to_numpy()
    fc = {"without_news": probs_dict(model.predict(xv)[0])}
    if gap is not None:
        fc["with_news"] = probs_dict(model.predict(xv, gap)[0])
    if bm is not None:
        fc["bookmaker_pre_match"] = bm
    ex = model.explain(xv, gap)
    contrib = ex["features"].set_index("feature")["contribution"]
    groups = {g: float(v) for g, v in contrib.groupby(contrib.index.map(group_of)).sum().items()}
    expl = explain_groups(groups, None if gap is None else 2 * model.news_shift(gap),
                          f["HomeTeam"], f["AwayTeam"], contrib)
    expl["baseline"] = ex["baseline"]
    key = f"{f['HomeTeam']}-{f['AwayTeam']}-{f['Date']:%Y%m%d}".replace(" ", "_").replace("'", "")
    s0, s1 = model.spec["seasons"]
    note = (f"Final model (trained on all seasons up to {season_label(s1)}) on features "
            + ("from the matches played before the team news was published" if state == "played"
               else "from the matches played so far"))
    # a played match of a season the final model was trained on: its result was in the training data
    in_sample = result is not None and s0 <= season_of(f["Date"]) <= s1
    if in_sample:
        note += (f". In-sample: the model was trained on the {season_label(s0)} to {season_label(s1)} seasons, "
                 "this result included, so this forecast is not a test of it (the walk-forward evaluation is)")
    if f.get("news_unused"):
        note += ". " + f["news_unused"]
    return {"kind": "upcoming", "state": state, "key": key, "home": f["HomeTeam"], "away": f["AwayTeam"],
            "date": f"{f['Date']:%Y-%m-%d}", "kickoff_uk": f"{f['kickoff_utc'].tz_convert(UK):%a %d %b %H:%M}",
            "season": season_label(season_of(f["Date"])), "forecast": fc, "news": news,
            "explanation": expl, "result": result, "note": note, "in_sample": in_sample,
            "news_unused": f.get("news_unused")}


def MN_URL(art):
    return "https://www.theguardian.com/" + str(art["id"])


def bookmaker(odds, f):
    m = odds[(odds["HomeTeam"] == f["HomeTeam"]) & (odds["AwayTeam"] == f["AwayTeam"])]
    for pre in ("Avg", "B365", "PS"):
        cols = [f"{pre}H", f"{pre}D", f"{pre}A"]
        if len(m) and all(c in m.columns for c in cols) and m[cols].notna().all(axis=1).iloc[0]:
            inv = 1 / m[cols].iloc[0].to_numpy(dtype=float)
            return probs_dict(inv / inv.sum())
    return None


def replay_truth(history, f):
    m = history[(history["HomeTeam"] == f["HomeTeam"]) & (history["AwayTeam"] == f["AwayTeam"])
                & ((pd.to_datetime(history["Date"]) - f["Date"]).abs() <= pd.Timedelta(days=3))]
    if m.empty:
        return None, None
    r = m.iloc[0]
    try:
        mp = market_probabilities(m).iloc[0]
        bm = probs_dict([mp[f"market_open_{o}"] for o in OUT])
    except (KeyError, ValueError):
        bm = None
    return bm, {"home_goals": int(r["FTHG"]), "away_goals": int(r["FTAG"]), "outcome": OUT[int(r["target"])],
                "match_id": int(m.index[0])}


def check_against_evaluation(as_of):
    """Replay check: features and Absence Impact Scores of the replayed fixtures vs the
    evaluation's match table and team_news_features.csv (rule-based scores)."""
    from config import PROCESSED_DIR
    from match_table import MATCH_TABLE
    out, feats, _ = build(as_of, use_llm=False)
    table = pd.read_csv(MATCH_TABLE, index_col="match_id")
    tn = pd.read_csv(os.path.join(PROCESSED_DIR, "team_news_features.csv")).set_index(["match_id", "side"])
    rows = []
    for i, m in enumerate(out["matches"]):
        if not m["result"]:
            continue
        mid = m["result"]["match_id"]
        d = np.abs(table.loc[mid, FEATURES].to_numpy(float) - feats.loc[i, FEATURES].to_numpy(float))
        used = m["news"] is not None
        rows.append({"match": f"{m['home']} v {m['away']}", "day": m["kickoff_uk"][:3],
                     "form": d[:16].max(), "elo": d[16:20].max(), "dixon_coles": d[20:].max(),
                     "news_used": used, "news_used_as_eval": used == bool(tn.loc[(mid, "home"), "usable"]),
                     "ais_identical": (all(abs(m["news"][s]["ais"] - round(tn.loc[(mid, s), "ais_minutes"], 2)) < 1e-9
                                           for s in ("home", "away")) if used else None)})
    print("\nLargest absolute difference to the evaluation's features (0 = identical):")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.1e}"))
    print("Matches after the first match day can differ slightly in the Dixon-Coles features only if the\n"
          "evaluation refitted the goals model with that day's earlier results (unknown on the replay date).")


def log_failure():
    """Append the traceback of an unexpected error to logs/live_log.txt. It can show local file
    paths, so the browser only gets a short message."""
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} refresh failed\n{traceback.format_exc()}\n")
    except OSError:
        pass                                    # refresh() must never raise


def refresh(as_of=None, use_llm=None):
    """Build the upcoming round and save it; never raises (errors go into the JSON). A replay
    (as_of) is saved to data/live/replay.json, so it never replaces the app's upcoming round."""
    try:
        out, _, _ = build(as_of, use_llm)
    except LiveError as e:
        out = {"status": "error", "message": str(e), "matches": []}
    except requests.RequestException as e:
        out = {"status": "error", "message": f"Download failed: {e}", "matches": []}
    except Exception as e:                      # keep the web app alive whatever happens
        log_failure()
        out = {"status": "error", "matches": [],
               "message": f"Unexpected error ({type(e).__name__}); the details are in logs/live_log.txt"}
    path = OUT_PATH if as_of is None else REPLAY_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if out["status"] == "ok" or not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False, default=str)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", help="replay mode: pretend today is this date (YYYY-MM-DD)")
    ap.add_argument("--rules", action="store_true", help="use the rule-based parser instead of the LLM")
    ap.add_argument("--check", action="store_true", help="with --as-of: compare with the evaluation's features")
    a = ap.parse_args()
    if a.check:
        check_against_evaluation(a.as_of or "2026-02-21")
        sys.exit(0)
    res = refresh(a.as_of, False if a.rules else None)
    if res["status"] != "ok":
        sys.exit("Failed: " + res["message"])
    for m in res["matches"]:
        p = m["forecast"].get("with_news") or m["forecast"]["without_news"]   # no news: statistics only
        news = (f"missing regulars: {m['news']['home']['key_out']} v {m['news']['away']['key_out']}"
                if m["news"] else "no team news used")
        print(f"  {m['kickoff_uk']}  {m['home']:>16} v {m['away']:<16}  home {p['home']:.0%}  draw {p['draw']:.0%}  "
              f"away {p['away']:.0%}   {news}")
    for w in res["warnings"]:
        print("  warning:", w)
    print(f"Saved {OUT_PATH if a.as_of is None else REPLAY_PATH}")
