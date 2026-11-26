"""Turns the Guardian's weekly "Premier League team news: predicted lineups" articles into
one team-news block per (match, team), linked to the fixture in data/raw.

Each weekly article has one section per match:
    ARSENAL v BOURNEMOUTH Saturday 12.30pm ... Arsenal Subs from ... Doubtful None
    Injured Timber (knee, unknown) Suspended None Form WWLWWW Leading scorer Saka 15
    Bournemouth Subs from ... Injured Tavernier (hamstring, 11 May), ... *** BRENTFORD v ...

Leakage rule: a block is USABLE for a match only if its article was first published AND
last modified before that match's kickoff (kickoff = Date + Time in UK time, as UTC).

This file also contains the RULE-BASED parser (regular expressions over the fixed field
names Doubtful / Injured / Unavailable / Suspended). It is the baseline the LLM
extractor (llm_extract.py) is compared against.

Run:    python src/match_news.py
Output: data/processed/team_news_blocks.csv  (one row per match and team, with text and parsed absences)
        data/processed/team_news_blocks_meta.csv  (the same without the article text, for the web app)
"""
import glob
import gzip
import json
import os
import re

import pandas as pd

from config import CFG, PROCESSED_DIR, ROOT
from match_table import load_matches

NEWS_DIR = os.path.join(ROOT, *CFG["news"]["raw_dir"].split("/"))
BLOCKS_PATH = os.path.join(PROCESSED_DIR, "team_news_blocks.csv")
# the article text stays local (.gitignore); this copy without it is in git, so the app runs on a fresh clone
BLOCKS_META_PATH = os.path.join(PROCESSED_DIR, "team_news_blocks_meta.csv")
TITLE_PATTERN = re.compile(r"predicted line-?ups", re.I)
MAX_DAYS_BEFORE_KICKOFF = 7

# Guardian spelling (lower case) -> football-data.co.uk spelling
TEAM_ALIASES = {
    "arsenal": "Arsenal", "aston villa": "Aston Villa", "bournemouth": "Bournemouth",
    "brentford": "Brentford", "brighton": "Brighton", "brighton & hove albion": "Brighton",
    "burnley": "Burnley", "chelsea": "Chelsea", "crystal palace": "Crystal Palace",
    "everton": "Everton", "fulham": "Fulham", "ipswich": "Ipswich", "ipswich town": "Ipswich",
    "leeds": "Leeds", "leeds united": "Leeds", "leicester": "Leicester", "leicester city": "Leicester",
    "liverpool": "Liverpool", "luton": "Luton", "luton town": "Luton",
    "manchester city": "Man City", "man city": "Man City",
    "manchester united": "Man United", "manchester utd": "Man United", "man utd": "Man United",
    "newcastle": "Newcastle", "newcastle united": "Newcastle",
    "nottingham forest": "Nott'm Forest", "nottm forest": "Nott'm Forest", "nott'm forest": "Nott'm Forest",
    "norwich": "Norwich", "sheffield united": "Sheffield United", "sheffield utd": "Sheffield United",
    "southampton": "Southampton", "sunderland": "Sunderland", "tottenham": "Tottenham",
    "tottenham hotspur": "Tottenham", "spurs": "Tottenham", "watford": "Watford",
    "west brom": "West Brom", "west bromwich albion": "West Brom", "west ham": "West Ham",
    "west ham united": "West Ham", "wolves": "Wolves", "wolverhampton wanderers": "Wolves",
}
DAYS = "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"
_ALIAS_ALT = "|".join(re.escape(a).replace("'", "['’]") for a in sorted(TEAM_ALIASES, key=len, reverse=True))
# a match header such as "ARSENAL v BOURNEMOUTH Saturday" (only known league team names, so that
# words before a header - e.g. "Mitrovic 3" - are never swallowed into a team name)
HEADER = re.compile(rf"\b(?P<home>{_ALIAS_ALT}) v (?P<away>{_ALIAS_ALT}) (?:{DAYS})\b", re.I)
# end of a team block: "Leading scorer(s) Name[, Name] 15 [(last season)]"
BLOCK_END = re.compile(r"Leading scorers? .*?\d+(?:\s*\(last season\))?", re.S)
FIELD_NAMES = ["Subs from", "Doubtful", "Injured", "Unavailable", "Suspended", "Discipline",
               "Form", "Leading scorers", "Leading scorer"]
FIELD_RE = re.compile(r"\b(" + "|".join(re.escape(f) for f in FIELD_NAMES) + r")\b")
ABSENCE_FIELDS = ["Doubtful", "Injured", "Unavailable", "Suspended"]


def canonical(name):
    return TEAM_ALIASES.get(name.strip().lower().replace("’", "'"))


def load_articles():
    rows = []
    for path in sorted(glob.glob(os.path.join(NEWS_DIR, "*.jsonl.gz"))):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            rows += [json.loads(line) for line in f]
    df = pd.DataFrame(rows)
    df = df[df["title"].fillna("").str.contains(TITLE_PATTERN)].copy()
    df["first_published"] = pd.to_datetime(df["first_published"], utc=True)
    df["last_modified"] = pd.to_datetime(df["last_modified"], utc=True)
    return df.sort_values("first_published").reset_index(drop=True)


def kickoff_utc(matches):
    local = pd.to_datetime(matches["Date"].dt.strftime("%Y-%m-%d") + " " + matches["Time"].fillna("15:00"))
    return local.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")


def split_players(value):
    """'Fredericks (calf, 13 Aug), Rothwell (hamstring, 27 Aug)' -> list of (name, detail).
    Players are separated by commas or (in a few articles) semicolons outside brackets,
    and occasionally by nothing at all after a closing bracket."""
    value = value.strip().rstrip(".")
    if not value or value.lower().startswith("none"):
        return []
    parts, depth, cur = [], 0, ""
    for ch in value:
        # a missing comma between players: "Bettinelli (knock, unknown) Broja (knee, unknown)"
        if depth == 0 and ch.isupper() and cur.rstrip().endswith(")"):
            parts.append(cur)
            cur = ""
        depth += ch == "("
        depth -= ch == ")"
        if ch in ",;" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    out = []
    for p in parts:
        p = re.sub(r"^and ", "", p.strip())
        if not p or p.startswith("("):
            continue
        m = re.match(r"^(?P<name>[^()]+?)\s*(?:\((?P<detail>[^)]*)\))?\s*$", p)
        name, detail = (m.group("name").strip(), (m.group("detail") or "").strip()) if m else (p, "")
        out.append({"name": name, "detail": detail})
    return out


def parse_fields(block):
    """Rule-based parser: value of each known field in one team's block."""
    hits = list(FIELD_RE.finditer(block))
    fields = {}
    for i, h in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(block)
        fields.setdefault(h.group(1), block[h.end():end].strip())
    return {f: split_players(fields.get(f, "")) for f in ABSENCE_FIELDS}


def match_sections(body):
    """Split an article into match sections. Older articles (2022-23) have no '***'
    separators, so sections are cut at every match header as well."""
    out = []
    for piece in body.split("***"):
        starts = [m.start() for m in HEADER.finditer(piece)]
        out += [piece[s:e] for s, e in zip(starts, starts[1:] + [len(piece)])]
    return out


def _trim(block):
    m = BLOCK_END.search(block)
    return block[:m.end()].strip() if m else block.strip()


def split_section(section, home, away):
    """Return (home_block, away_block) text, each starting at that team's 'Subs from'."""
    subs = [m.start() for m in re.finditer(r"\bSubs from\b", section)]
    if len(subs) < 2:
        return None, None
    home_part, away_part = section[:subs[1]], section[subs[1]:]
    # the away team's display name sits just before its 'Subs from': move it to the away block
    aliases = sorted([a for a, c in TEAM_ALIASES.items() if c == away], key=len, reverse=True)
    for a in aliases:
        m = re.search(re.escape(a) + r"\s*$", home_part, re.I)
        if m:
            away_part = home_part[m.start():] + away_part
            home_part = home_part[:m.start()]
            break
    home_block = home_part[subs[0]:].strip()
    return _trim(home_block), _trim(away_part)


def build_blocks(matches=None):
    matches = load_matches() if matches is None else matches
    matches = matches.assign(kickoff=kickoff_utc(matches))
    articles = load_articles()
    rows, unmatched = [], []
    for _, art in articles.iterrows():
        for section in match_sections(art["body"]):
            h = HEADER.match(section)
            if not h:
                continue
            home, away = canonical(h.group("home")), canonical(h.group("away"))
            if home is None or away is None:
                unmatched.append(f"{h.group('home')} v {h.group('away')} (not a league team)")
                continue
            cand = matches[(matches["HomeTeam"] == home) & (matches["AwayTeam"] == away)
                           & (matches["kickoff"] > art["first_published"])
                           & (matches["kickoff"] - art["first_published"] < pd.Timedelta(days=MAX_DAYS_BEFORE_KICKOFF))]
            if cand.empty:
                unmatched.append(f"{home} v {away} {art['first_published']:%Y-%m-%d} (no fixture within {MAX_DAYS_BEFORE_KICKOFF} days)")
                continue
            mid = cand.index[0]
            kick = cand.loc[mid, "kickoff"]
            hb, ab = split_section(section, home, away)
            if hb is None:
                unmatched.append(f"{home} v {away}: could not split into team blocks")
                continue
            for side, team, block in (("home", home, hb), ("away", away, ab)):
                parsed = parse_fields(block)
                rows.append({
                    "match_id": mid, "side": side, "team": team, "Date": matches.loc[mid, "Date"],
                    "Season": matches.loc[mid, "Season"], "kickoff_utc": kick,
                    "article_id": art["id"], "first_published": art["first_published"],
                    "last_modified": art["last_modified"],
                    "hours_before_kickoff": round((kick - art["first_published"]).total_seconds() / 3600, 1),
                    "usable": bool(art["first_published"] < kick and art["last_modified"] < kick),
                    "block_text": block,
                    **{f"rules_{f.lower()}": json.dumps(parsed[f], ensure_ascii=False) for f in ABSENCE_FIELDS},
                    **{f"rules_n_{f.lower()}": len(parsed[f]) for f in ABSENCE_FIELDS},
                })
    blocks = pd.DataFrame(rows).drop_duplicates(subset=["match_id", "side"], keep="last")
    return blocks, unmatched, matches


def main():
    blocks, unmatched, matches = build_blocks()
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    blocks.to_csv(BLOCKS_PATH, index=False)
    blocks.drop(columns="block_text").to_csv(BLOCKS_META_PATH, index=False)

    covered_seasons = sorted(blocks["Season"].unique())
    in_scope = matches[matches["Season"].isin(covered_seasons)]
    usable = blocks[blocks["usable"]]
    both_sides = usable.groupby("match_id")["side"].nunique().eq(2)
    print(f"Team-news blocks: {len(blocks)} (matches {blocks['match_id'].nunique()}), usable before kickoff: {len(usable)}")
    print(f"Excluded because the article was edited after kickoff: {int((~blocks['usable']).sum())} blocks")
    print(f"Coverage of seasons {covered_seasons[0]}-{covered_seasons[-1]}: "
          f"{both_sides.sum()} of {len(in_scope)} matches ({both_sides.sum() / len(in_scope):.0%}) have usable news for both teams")
    print("Per season:", usable.groupby("Season")["match_id"].nunique().to_dict())
    print("Hours between publication and kickoff (median):", usable["hours_before_kickoff"].median())
    print("Mean absences per team (rules):",
          {f: round(usable[f"rules_n_{f.lower()}"].mean(), 2) for f in ABSENCE_FIELDS})
    print(f"Sections not linked to a league fixture: {len(unmatched)}; examples: {unmatched[:4]}")
    print(f"Saved {BLOCKS_PATH} and {BLOCKS_META_PATH} (without the article text)")


if __name__ == "__main__":
    main()
