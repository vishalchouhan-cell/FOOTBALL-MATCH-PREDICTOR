"""Grounded match brief: a short pre-match note written by the local LLM from given facts only.

The LLM (Ollama) receives a few lines of facts produced by the model: the forecast and its
favourite, the main reasons, the regular starters who are missing or doubtful, and how the team
news changed the forecast. It never sees the result or the article, so a brief for a past match
reads exactly as it would have before kickoff. qwen2.5:7b is used when it is installed (config.yaml
llm.brief_model overrides this), otherwise llm.model.

Every draft is checked against the facts before it is shown (check(); a saved brief is checked
again each time it is served):
  - the brief is not empty, and every number is one of the facts' percentages written as one
    ("48%", "48 per cent", the 45 of "from 45 to 48%"); numbers written as words ("missing three
    starters", "unbeaten in five", "a duo") are refused;
  - every capitalised name must appear in the facts, and bookmakers, odds, betting or pundits may
    not be mentioned (the facts have none);
  - every percentage must belong to the right team (or the draw), so "Leeds 37%" is refused
    when 37% is West Ham's, and a change of a few points cannot be written as "2.7%"; the news
    effect's earlier number only where it reads as one ("from 45%", "45% before the team news");
  - the first sentence must name the model's favourite (first, or as "the model favours X" or
    "X, the favourites"); when the two teams are level it must say so, and no favourite may be claimed;
  - a phrase that says a reason or the model favours a team ("favours X", "gives the edge to X",
    "is in X's favour", "X are favoured by", "lowers X's chances", "X are favourites", "X are
    likely to win", "X trail Y" ...) must name the team the facts give. With no reason named it is
    the model's, except that in a sentence about absences a claim that something moved ("...,
    which shifts the forecast towards X") is the team news', which must name the side the news
    moved the forecast towards;
  - each named player is matched to the status word said of them ("Leeds are missing A and B,
    and C is doubtful"), or else to the nearest one ("A is out, and so is B"): a doubtful player
    may not be called missing, out, an absentee, sidelined or "will not play", a missing one may
    not be called doubtful, and neither may be called available or back; "Leeds are missing A",
    "A is doubtful for Leeds", "Leeds must cope without A" (the one team a clause names), "For
    Leeds, A ..." and "Leeds' A" must name A's team; a team with players missing may not be said
    to have none or to be at full strength;
  - "Leeds host ...", "Leeds travel to ...", "the visitors Leeds" must fit the facts' home and away;
  - no result or score.
These are patterns, not understanding: a claim put in other words ("Leeds have the better form",
"the goals model rates Leeds higher"), an invented fact in lower-case words ("Leeds are top of the
league") or grammar the patterns misread can still pass, and a brief may leave facts out.
If both drafts fail, or Ollama is not running, a template brief built directly from the facts is
shown instead, and the response says which one was used and why.

Briefs are cached in data/processed/match_briefs.jsonl (keyed by match, facts, model and version).

  python src/match_brief.py --check-saved   re-check the briefs saved so far with the current checks
  python src/match_brief.py --templates     confirm the template passes the checks for every match
  python src/match_brief.py --sample 30     write LLM briefs for 30 matches and report how many pass
"""
import argparse
import hashlib
import json
import os
import re
import threading
import time
import unicodedata

import requests

from app_service import possessive
from config import CFG, PROCESSED_DIR, RESULTS_DIR, SEED

LLM = CFG["llm"]
CACHE = os.path.join(PROCESSED_DIR, "match_briefs.jsonl")
BRIEF_VERSION = 2
PREFERRED_MODELS = ("qwen2.5:7b",)          # used for briefs when installed (needs ~5 GB)
ALLOWED_WORDS = {"elo", "dixon", "coles", "premier", "league", "team", "news", "the", "a",
                 "model", "our", "with", "without", "however", "but", "and", "both", "draw",
                 "home", "away", "statistics", "goals", "absence", "impact", "score", "dixoncoles"}
STARTERS = {"in", "on", "at", "after", "before", "despite", "overall", "meanwhile", "their", "it", "they",
            "this", "these", "although", "while", "for", "according", "with", "without", "both", "however",
            "the", "a", "an", "team", "home", "away", "our", "if", "as", "missing", "key",
            "long-run", "recent", "news", "absences", "main", "there", "so", "its", "his", "neither",
            "nobody", "no", "only", "all", "each", "elsewhere", "also", "and", "but", "that", "what", "even"}
_lock = threading.Lock()
_models = {"time": 0.0, "names": None}

SYSTEM = ("You write short, neutral pre-match notes for a football forecasting app. Use only the facts "
          "you are given, and copy every name and number exactly as written in them.")
PROMPT = """Write a note of exactly 3 sentences and at most 70 words:
1. Who the model favours, with the model's percentages for both teams and the draw.
2. The main reasons, each with the team it favours.
3. The team news: who is missing, who is doubtful, and the effect of the team news.
Rules: write the team's name every time (never "they", "them" or "their"); call a doubtful player
doubtful, never missing; write no number that is not in the facts (no dates, scores or "points");
do not say who won.

Example facts:
{example_facts}
Example note:
{example_note}

Facts:
{facts}
Note:"""

EXAMPLE = {"home": "Northbridge", "away": "Eastport", "model": {"home": 48, "draw": 26, "away": 26},
           "favourite": "home",
           "reasons": [{"source": "elo", "text": "long-run team strength (Elo ratings)", "favours": "Northbridge"},
                       {"source": "form_away", "text": "Eastport's recent form", "favours": "Northbridge"},
                       {"source": "dixon_coles", "text": "the goals model (Dixon-Coles)", "favours": "Eastport"}],
           "news": {"home": {"missing": [], "doubtful": []},
                    "away": {"missing": ["Kowalski", "Adeyemi"], "doubtful": ["Ruiz"]},
                    "effect": {"side": "home", "before": 45, "after": 48}}}
EXAMPLE_NOTE = ("The model favours Northbridge: Northbridge win 48%, draw 26%, Eastport win 26%. "
                "Long-run team strength and Eastport's recent form both favour Northbridge, while the goals "
                "model favours Eastport. Eastport are missing Kowalski and Adeyemi, and Ruiz is doubtful for "
                "Eastport, so the team news raised Northbridge's win chance from 45% to 48%.")


# ---------------------------------------------------------------------------- facts as text
def _join(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _names(f):
    return {"home": f["home"], "away": f["away"]}


def facts_text(f):
    """The facts as the short labelled lines the LLM reads (also the vocabulary the check allows)."""
    n, p = _names(f), f["model"]
    lines = [f"Match: {f['home']} (home) v {f['away']} (away)",
             f"Model forecast: {f['home']} win {p['home']}%, draw {p['draw']}%, {f['away']} win {p['away']}%"]
    if f["favourite"]:
        other = "away" if f["favourite"] == "home" else "home"
        narrow = " (narrowly)" if p[f["favourite"]] - p[other] <= 3 else ""
        lines.append(f"Model favourite: {n[f['favourite']]}{narrow}")
    else:
        lines.append("Model favourite: none, the two teams are level")
    lines.append("Main reasons, strongest first:")
    lines += [f"- {r['text']} favours {r['favours']}" for r in f["reasons"]]
    news = f["news"]
    if news is None:
        lines.append("Team news: not published yet, so the forecast uses statistics only")
        return "\n".join(lines)
    parts = []
    for side in ("home", "away"):
        miss, dbt = news[side]["missing"], news[side]["doubtful"]
        parts.append(f"{n[side]} are missing {_join(miss)}" if miss else f"{n[side]} have no regular starters missing")
        if dbt:
            parts.append(f"{_join(dbt)} {'is' if len(dbt) == 1 else 'are'} doubtful for {n[side]}")
    lines.append("Team news (regular starters only): " + "; ".join(parts))
    e = news["effect"]
    lines.append(f"Effect of the team news: it raised {possessive(n[e['side']])} win chance from {e['before']}% to {e['after']}%"
                 if e else "Effect of the team news: none on the rounded forecast")
    return "\n".join(lines)


def template_brief(f):
    """Deterministic fallback, built only from the facts (passes check() by construction)."""
    n, p = _names(f), f["model"]
    lead = f"The model favours {n[f['favourite']]}" if f["favourite"] else "The model sees no clear favourite"
    s1 = f"{lead}: {f['home']} win {p['home']}%, draw {p['draw']}%, {f['away']} win {p['away']}%."
    reasons = [f"{r['text']} favours {r['favours']}" for r in f["reasons"][:2]]
    s2 = "The main reasons: " + "; ".join(reasons) + "."
    news = f["news"]
    if news is None:
        return f"{s1} {s2} The team news is not out yet, so this forecast uses statistics only."
    parts = []
    for side in ("home", "away"):
        miss, dbt = news[side]["missing"], news[side]["doubtful"]
        parts.append(f"{n[side]} are missing {_join(miss)}" if miss else f"{n[side]} have no regular starters missing")
        if dbt:
            parts.append(f"{_join(dbt)} {'is' if len(dbt) == 1 else 'are'} doubtful for {n[side]}")
    e = news["effect"]
    s4 = (f"The team news raised {possessive(n[e['side']])} win chance from {e['before']}% to {e['after']}%." if e
          else "The team news does not change the rounded forecast.")
    return f"{s1} {s2} {'; '.join(parts)}. {s4}"


# ---------------------------------------------------------------------------- the check
def _fold(s):
    s = str(s).replace("’", "'").replace("‘", "'")
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


# The sentences are checked in lower case with single spaces, so the patterns use plain spaces.
OTHER = {"home": "away", "away": "home"}
TEAM_ALIASES = {"home": "the hosts|the home side", "away": "the visitors|the away side"}
SOURCE_RE = {"elo": r"\belo\b|team strength|long[- ]run|long[- ]term|\bstrength\b|\bstronger\b",
             "dixon_coles": r"dixon|coles|goals? model",
             "news": r"team news|\babsences?\b|missing players",
             "form": r"\bform\b"}
# Which team a reason (or the model) is said to favour: the team named next after one of these
# words ("the goals model favours Leeds", "gives the edge to Leeds", "helps Leeds") ...
HELPS_RE = (r"\bfavou?r(?:s|ed|ing)?\b|\bin favou?r of\b|\bpoints? (?:to|towards)\b|\btowards?\b|\btilts?\b"
            r"|(?<!-)\bbacks?\b|\bsupports?\b|\bhelps?\b|\bboosts?\b|\bbenefits?\b|\bsuits?\b|\blifts?\b"
            r"|\bprefers?\b|\btips?\b|\brais(?:es|ed|ing)\b|\bincreas(?:es|ed|ing)\b|\bimprov(?:es|ed|ing)\b"
            r"|\bstrengthens?\b|\bleans? (?:to|towards)\b|\bsides? with\b|\b(?:good|better|positive)(?: news)? for\b"
            r"|\b(?:edges?|advantage|upper hand|nod) (?:to|towards)\b|\btrail(?:s|ing)?\b|\bbehind\b"
            r"|\b(?:gives?|giving|hands?|handing)\b(?=.*\b(?:edge|advantage|upper hand|boost|nod|better chance)\b)")
# ... the other team, when it is named after one of these ("lowers Leeds' chances") ...
HURTS_RE = (r"\blower(?:s|ed|ing)?\b|\breduc(?:es|ed|ing)\b|\bcuts?\b|\bhurts?\b|\bweakens?\b|\bharms?\b"
            r"|\bhampers?\b|\bdamages?\b|\bdents?\b|\bdecreas(?:es|ed|ing)\b|\bworsens?\b|\bdrop(?:s|ped)?\b"
            r"|\b(?:counts?|works?|weighs?|goes|went) against\b|\baway from\b|\b(?:bad|worse|negative)(?: news)? for\b"
            r"|\bblows? (?:to|for)\b")
# ... or the team in one of these phrases (TEAM is its name, "the hosts" or "the visitors";
# TEAM_IS: "Leeds are", "Leeds aren't", "Leeds start as", "Leeds go in as")
TEAM_IS = r"(?:(?:are|is)(?:n't| not)?|as|remains?|(?:starts?|go(?:es)? in|begins?) as)"
TEAM_HELPED_RE = (r"\bin TEAM'?s? favou?r\b|\bon TEAM'?s? side\b|\bmakes? TEAM (?:the )?(?:\w+ )?favou?rites?\b"
                  r"|\bfavou?rites? (?:is |are )?TEAM|\bputs? TEAM (?:\w+ )?ahead\b"
                  r"|\b(?:predicts?|expects?) (?:a TEAM win|TEAM to win)\b|TEAM leads? (?:on|in)\b"
                  rf"|TEAM {TEAM_IS} (?:\w+ ){{0,2}}(?:favou?rites?|stronger|better side|ahead"
                  r"|more likely to win|less likely to lose)\b"
                  r"|TEAM (?:are|is|look|looks|seem|seems)(?:n't| not)? (?:(?!less )\w+ )?"
                  r"(?:likely|tipped|expected|predicted|fancied) to win\b(?! \d)"
                  r"|TEAM (?:should|will)(?:n't| not)? win\b(?! \d)"      # not "Leeds will win 26% of the time"
                  r"|TEAM (?:are|is|were|was) (?:\w+ )?(?:favou?red|backed|supported|helped|boosted|lifted"
                  r"|strengthened)\b|TEAM (?:(?:should|could|can|will|may|might) )?(?:benefits?|gains?|profits?) from\b"
                  r"|TEAM (?:have|has|hold|holds|enjoy|enjoys|get|gets|take|takes) (?:the|an|a) (?:\w+ )?"
                  r"(?:edge|advantage|upper hand)\b"
                  r"|TEAM'?s? (?:win )?(?:chances?|hopes|probability) (?:\w+ )?(?:rises?|rose|go(?:es)? up|went up"
                  r"|increas\w*|improv\w*|grows?|grew|climbs?|climbed|raised|boosted|lifted)\b")
TEAM_HURT_RE = (r"TEAM (?:are|is|were|was) (?:\w+ )?(?:hurt|weakened|hampered|harmed|hit|damaged)\b"
                rf"|TEAM {TEAM_IS} (?:\w+ ){{0,2}}(?:underdogs?|outsiders?|weaker"
                r"|less likely to win|more likely to lose|unlikely to win|behind)\b"
                r"|TEAM (?:suffers?|lose out|trails?|trailing)\b|TEAM'?s? (?:win )?(?:chances?|hopes|probability) (?:\w+ )?"
                r"(?:falls?|fell|drops?|dropped|go(?:es)? down|went down|decreas\w*|slips?|slipped|lower\w*"
                r"|reduc\w*|cut|dented|hurt|hit)\b")
# "Leeds, the favourites, ..." (a comma ends a clause, so this is read from the whole sentence)
APPOSITION_RE = r"TEAM, (?:who are |the )?(?:\w+ )?(favou?rites?|underdogs?|outsiders?)\b"
NEGATION_RE = r"(?:\b(?:not|never|no longer)|n't)\b"     # "does not favour Leeds": the other team
# ... also a few words before the claim ("does not appear to favour"), but not across "and" or "but"
NEGATION_BEFORE_RE = NEGATION_RE + r"(?: (?!(?:and|or|but|so|only|just)\b)\w+){0,3} $"
# a claim with no reason named is the model's when it says who is favourite or more likely to win
MODEL_RE = (r"\bmodel\b|\bforecast\b|\bprediction\b|\bfavou?rites?\b|\b(?:more|less) likely\b|\bunderdogs?\b"
            r"|\boutsiders?\b|\bbetter side\b|\bahead\b|\b(?:un)?likely to (?:win|lose)\b|\btipped\b"
            r"|\bexpected to (?:win|lose)\b|\b(?:should|will) win\b|\bbetter chance\b|\btrail\w*|\bbehind\b")
# ... but in a sentence about absences, a claim that the forecast moved is the team news' ("Leeds are
# without A, which shifts the forecast towards Leeds"), even when it names the model or the forecast
CHANGE_RE = (r"\b(?:rais|lift|boost|increas|improv|strengthen|help|benefit|shift|mov|nudg|push|swing|swung|tilt"
             r"|toward|lower|reduc|cut|hurt|weaken|harm|hamper|damag|dent|decreas|worsen|drop|suffer|rise|rising"
             r"|rose|fall|fell|climb|grow|grew|slip|bigger|larger|greater|smaller|extra|further)\w*|\baway from\b"
             r"|\b(?:counts?|works?|weighs?|goes|went) against\b|\bblows?\b")
OUT_RE = (r"\bmissing\b|\bmiss(?:es)?\b|\bwithout\b|\bout\b|\babsen(?:t|ces?|tees?)\b|\binjur\w*|\bsuspen\w*"
          r"|\bunavailable\b|\bsidelin\w*|\bbanned\b|\bunfit\b|\bruled out\b|\bnot in the (?:\w+ )?squad\b"
          r"|(?:\bnot|n't|\bcannot|\bunable to) (?:be )?(?:going to |expected to |set to )?"
          r"(?:play|feature|available|fit|start|involved|make it)\b")
DOUBT_RE = (r"\b(?:injury |fitness )?(?:doubt\w*|concerns?)\b|\bfitness\b|\buncertain\b|\bquestionable\b"
            r"|\bunlikely\b|\blate test\b|\b50-50\b|\btouch and go\b|\bknocks?\b|\bniggles?\b"
            r"|\b(?:may|might|could) (?:not\b|miss|be missing|be out|be without|sit out|be available|be fit"
            r"|play|feature|return)")
# every player in the facts is missing or doubtful, so none may be called available
AVAILABLE_RE = (r"\bavailable\b|\bfit again\b|\bfit\b|(?<!-)\bback\b|\breturns?\b|\brecovered\b"
                r"|\bin contention\b|\b(?:will|expected to) (?:play|start|feature)\b|\bin the (?:\w+ )?squad\b")
# status words that can come before the players they are about ("missing A", "doubts over A")
PREFIX_RE = (r"(?:missing|miss(?:es)?|without|absences? of|(?:injury |fitness )?(?:doubts?|concerns?)(?: \w+)? "
             r"(?:over|about|surrounding)|(?:may|might|could) (?:miss|be missing|be without)|fitness|late test)\b")
# not counted as words between a player and a status word ("Ruiz is a doubt", "Leeds' Ruiz")
LINK_WORDS = {"is", "are", "was", "were", "has", "have", "been", "will", "be", "a", "an", "also", "still",
              "both", "all", "now", "remain", "remains", "currently", "s"}
# "Leeds have no regular starters missing", "Nobody is out for Leeds", "Leeds are at full strength"
# (said of a team that has some)
NONE_OUT = r"no(?:body| ?-?one)? (?:\w+ ){0,3}(?:missing|out|absen\w*|injur\w*|unavailable|sidelined|suspen\w*)\b"
NO_ABSENCES_RE = (rf"TEAM (?:have|has|are|is) (?:got )?(?:{NONE_OUT}|(?:at )?full strength|a full squad"
                  rf"|a clean bill of health)|\b{NONE_OUT} (?:\w+ )?(?:for|at) TEAM")
BOTH_NO_ABSENCES_RE = (r"\bneither (?:team|side)\b|\b(?:both|the two) (?:teams|sides) (?:have|has) no\b"
                       r"|\b(?:for|at|on) either (?:team|side)\b")
BOTH_FULL_RE = r"\b(?:both|the two) (?:teams|sides) (?:are|have) (?:at )?full (?:strength|squads)\b"
# a team named after one of these is the opponent or the ground, not the players' team ("the trip to Leeds")
OPPONENT_RE = (r"\b(?:against|at|to|than|over|versus|vs|v|from|towards?|faces?|facing|visits?|visiting|hosts?"
               r"|hosting|meets?|meeting|plays?|playing|welcomes?|welcoming)(?: the| an?)? $")
# home and away: TEAM is said to be the home team ("Leeds host", "the trip to Leeds") or the away team
VENUE_RE = {"home": r"TEAM (?:hosts?|welcomes?|(?:are|is|play) at home)\b|\bthe (?:hosts|home side),? TEAM"
                    r"|\b(?:visits?|visiting|travel(?:s|ling)? to|trip to|away (?:at|to)) TEAM",
            "away": r"TEAM (?:visits?|travel(?:s|ling)? to|(?:are|is|play) away (?:at|to|from home))\b"
                    r"|\bthe (?:visitors|away side),? TEAM|(?<!the )\b(?:hosts?|hosting|welcomes?|welcoming) TEAM"}
# the first sentence of a level forecast must say so ("The model sees no clear favourite")
LEVEL_RE = (r"\blevel\b|\bno (?:clear )?favou?rite|\bneither\b|\beven(?:ly)?\b|\bequal\w*|\bclose to call\b"
            r"|\bnothing (?:between|to separate)\b|\bsame\b|\bsplit\b|\btoss-?up\b|\bdead heat\b")
LOWER_RE = r"\bcut\b|\blower\w*|\breduc\w*|\bdrop\w*|\bfell\b|\bfall\w*|\bdown\b|\bdecreas\w*|\bworsen\w*"
BEFORE_NEWS_RE = r"\b(?:before|without) (?:the )?(?:team )?news\b"
RESULT_RE = (r"\b(?:won\b(?!'t)|beat|beaten|defeated|lost to|drew with|final score|full[- ]time|scoreline"
             r"|went on to (?:win|lose|draw))\b")
NO_FACTS_RE = (r"\b(?:book(?:maker|ie)s?|odds(?:makers?)?|betting|bets?|bettors?|markets?|punters?|tipsters?"
               r"|sportsbooks?|pundits?)\b")
# counts and runs cannot be checked against the facts ("missing three starters", "unbeaten in five")
NUMBER_WORDS_RE = (r"\b(?:zero|nil|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
                   r"|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty"
                   r"|ninety|hundred|dozen|pair|couple|duo|trio|quartet|half|single|twice|thrice|second|third"
                   r"|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b|\bone (?:\w+ )?(?:starters?|players?"
                   r"|absentees?|absences?|games?|match(?:es)?|wins?|defeats?|loss(?:es)?|goals?|points?)\b")
CLAUSE_RE = r"[,;:]|\bwhile\b|\bwhereas\b|\bbut\b|\balthough\b|\bthough\b"
# a percentage, or the first number of "from 45 to 48%"
PERCENT_RE = (r"(?<![\d.])(-?\d+(?:\.\d+)?)(?:\s*(?:%|per ?cent\b)"
              r"|(?=\s*to\s+-?\d+(?:\.\d+)?\s*(?:%|per ?cent\b)))")
PERCENT_AFTER_RE = r"\s*(?:%|per ?cent\b)|\s*to\s+-?\d+(?:\.\d+)?\s*(?:%|per ?cent\b)"


def _spans(pattern, text):
    return [(m.start(), m.end()) for m in re.finditer(pattern, text)]


def _mentions(text, f):
    """Teams, the draw and the named players in folded text -> sorted (start, end, kind, value)."""
    out = []
    for side, name in _names(f).items():
        out += [(s, e, "team", side) for s, e in _spans(r"(?<![a-z])" + re.escape(_fold(name)) + r"(?![a-z])", text)]
    out += [(s, e, "alias", "draw") for s, e in _spans(r"\bdraw\b", text)]
    out += [(s, e, "alias", "home") for s, e in _spans(r"\bhome[- ]win\b|\bhome side\b|\bthe hosts\b", text)]
    out += [(s, e, "alias", "away") for s, e in _spans(r"\baway[- ]win\b|\baway side\b|\bthe visitors\b", text)]
    if f["news"]:
        players = [(side, status, name) for side in ("home", "away") for status in ("missing", "doubtful")
                   for name in f["news"][side][status]]
        words = [w for _sd, _st, name in players for w in _fold(name).split()]
        team_words = set(_fold(f["home"] + " " + f["away"]).split())
        for side, status, name in players:
            full = _fold(name)
            alts = [re.sub(r"\\([- ])", "[- ]", re.escape(full))]     # "Alexander Arnold" is Alexander-Arnold
            last = full.split()[-1]
            if " " in full and len(last) > 2 and words.count(last) == 1 and last not in team_words:
                alts.append(re.escape(last))            # "Gomes" for "J Gomes", so the checks still apply
            pat = r"(?<![a-z])(?:" + "|".join(alts) + r")(?![a-z])"
            out += [(s, e, "player", (side, status, name)) for s, e in _spans(pat, text)]
    return sorted(out)


def _clauses(sentence):
    cuts = [0] + [m.start() for m in re.finditer(CLAUSE_RE, sentence)] + [len(sentence)]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def _team_re(f, side):
    """A team in folded text: its name, 'the hosts' or 'the visitors'."""
    return rf"(?<![a-z])(?:{re.escape(_fold(f[side]))}|{TEAM_ALIASES[side]})(?![a-z])"


def _claims(cl, ments, f):
    """The phrases in a clause that say something favours a team -> sorted [(start, end, side)]."""
    named = []
    for side in OTHER:
        for pat, favoured in ((TEAM_HELPED_RE, side), (TEAM_HURT_RE, OTHER[side])):
            named += [(m.start(), m.end(), favoured) for m in re.finditer(pat.replace("TEAM", _team_re(f, side)), cl)]
    targets = [(s, v) for s, _e, k, v in ments if k in ("team", "alias")]
    found = list(named)
    for pat, helps in ((HELPS_RE, True), (HURTS_RE, False)):
        for m in re.finditer(pat, cl):
            nxt = [(s, v) for s, v in targets if s >= m.end() and (helps or v != "draw")]
            if (nxt and not any(s <= m.start() < e for s, e, _v in named)     # "in Leeds' favour" is above
                    and not re.search(r"\bneither\b", cl[m.end():nxt[0][0]])):  # "favours neither Leeds nor ..."
                found.append((m.start(), m.end(), nxt[0][1] if helps else OTHER[nxt[0][1]]))
    # "does not favour Leeds", "Leeds are not favourites": the claim is about the other team
    return sorted((s, e, OTHER.get(v, v) if re.search(NEGATION_RE, cl[s:e])
                   or re.search(NEGATION_BEFORE_RE, cl[:s]) else v) for s, e, v in found)


def _expected(src, text, f):
    """The team(s) a reason favours according to the facts (empty: it is not one of the main reasons)."""
    n = _names(f)
    reasons = {r["source"]: r["favours"] for r in f["reasons"]}
    if src == "form":                              # whose form: "Leeds's form" or "the form of Leeds"
        own = [sd for sd, t in n.items()
               if re.search(re.escape(_fold(t)) + r"'s?\s+(?:\w+\s+){0,2}form\b", text)
               or re.search(r"\bform of (?:the\s+)?" + re.escape(_fold(t)), text)]
        keys = [f"form_{own[0]}"] if len(own) == 1 else [k for k in reasons if k.startswith("form_")]
    else:
        keys = [src]
    expected = {reasons[k] for k in keys if k in reasons}
    effect = (f["news"] or {}).get("effect")
    if src == "news" and effect:                   # the facts also say which way the news moved the forecast
        expected.add(n[effect["side"]])
    return expected


def _player_clauses(sent, named):
    """Clauses for the player checks: the comma in a list of players ("A, B and C") does not end one,
    nor do the commas around a description of a player ("A, a regular starter, is out")."""
    starts, ends = {s for s, _e in named}, {e for _s, e in named}
    described = set()
    for e in ends:
        m = re.match(r", (?:a|an|the|both|all|each|who|whose|one of)\b[^,;:]*,", sent[e:])
        if m:
            described |= {e, e + m.end() - 1}
    cuts = [0]
    for m in re.finditer(CLAUSE_RE, sent):
        nxt = m.end() + re.match(r" ?(?:(?:and|or) )?", sent[m.end():]).end()
        if m.start() not in described and not (m.group() == "," and m.start() in ends and nxt in starts):
            cuts.append(m.start())
    cuts.append(len(sent))
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def _clause_team(cl, ments, f):
    """The one team a clause is about when it names only one ("Leeds must cope without A", "Leeds'
    absences are A and B"): not a team it plays or visits ("the trip to Leeds"), and not one a claim
    is about ("A's absence helps Leeds", "Leeds benefit from ...")."""
    first_claim = min((s for s, _e, _v in _claims(cl, ments, f)), default=len(cl))
    sides = {v for s, _e, k, v in ments if k in ("team", "alias") and v != "draw" and s < first_claim
             and not re.search(OPPONENT_RE, cl[:s])}
    return sides.pop() if len(sides) == 1 else None


def _gap(text):
    """How many words lie between a player and a status word ('is', 'a' ... do not count)."""
    return len([w for w in re.findall(r"[a-z0-9]+", text) if w not in LINK_WORDS])


def _subject(cl, s, spans):
    """The players a status word at cl[s] is said of, and its verb: the player just before it
    ("A is doubtful") or the list just before it ("A, B and C are out": one 'and')."""
    subject, ands, nxt, verb = [], 0, s, None
    for a, b in sorted((sp for sp in spans if sp[1] <= s), reverse=True):
        sep = cl[b:nxt].strip()
        if not subject:
            words = set(re.findall(r"[a-z0-9]+", sep))
            if not words <= LINK_WORDS:
                break
            verb = "is" if words & {"is", "was", "has"} else "are" if words & {"are", "were", "have"} else None
        elif sep in (",", "and", ", and") and ands + (sep != ",") <= 1:
            ands += sep != ","
        else:
            break
        subject.append((a, b))
        nxt = a
        if verb == "is":
            break
    return subject, verb


def _fit(cl, ps, pe, word, spans):
    """Sort key: how well a status word fits the player at cl[ps:pe] (smallest fits best).
    A word before the player fits if it can lead a list ("missing A and B", not "A out and B").
    A word after the player with only names, 'and', 'is', 'are' ... in between fits only the players
    it is said of (see _subject): "without A, B and C and D is doubtful" is said of D only.
    Otherwise the nearest word fits best, and on a tie the one before ("missing A and B, and C is doubtful")."""
    s, e, _kind = word
    if s < pe:
        return False, 1 if re.match(PREFIX_RE, cl[s:]) else 2, _gap(cl[e:ps]), False
    rest = cl[pe:s]
    for a, b in sorted((sp for sp in spans if pe <= sp[0] and sp[1] <= s), reverse=True):
        rest = rest[:a - pe] + " " + rest[b - pe:]      # leave out the other players' names
    if not set(re.findall(r"[a-z0-9]+", rest)) <= LINK_WORDS | {"and", "or"}:
        return False, 1, _gap(cl[pe:s]), True
    subject, verb = _subject(cl, s, spans)
    if (ps, pe) not in subject:
        return True, 1, _gap(cl[pe:s]), True
    return False, 0 if verb else 1, _gap(cl[pe:s]), True


def _status_team(cl, s, e, f):
    """The team a status word is about: 'Leeds are missing ...', 'a Leeds side missing ...', '... doubtful
    for Leeds' (None: not said). In 'Spurs travel to Leeds without A' the absence is not Leeds'."""
    for side in OTHER:
        t = _team_re(f, side)
        m = re.search(t + r"( side| team| squad)? ((?:(?:are|is|will|be|also|still|again|both|now|have|has|had"
                      r"|remain|remains) )*)$", cl[:s])
        if ((m and (m.group(1) or m.group(2) or not re.search(OPPONENT_RE, cl[:m.start()])))
                or re.match(r" (?:\w+ )?for (?:the )?" + t, cl[e:])):
            return side
    return None


def _owner(sent, ps, pe, ments, clause):
    """Which team (or the draw) a percentage at sent[ps:pe] belongs to."""
    sides = [m for m in ments if m[2] in ("team", "alias")]
    m = re.match(r"\s*(?:win\s+)?(?:chance\s+)?for\s+(?:a\s+|the\s+)?", sent[pe:pe + 40])
    if m:
        for s, _e, _k, v in sides:
            if s == pe + m.end():
                return v
    for lo, hi in (clause, (0, len(sent))):
        inside = [x for x in sides if lo <= x[0] < hi]
        before = [x for x in inside if x[1] <= ps]
        if before:
            return before[-1][3]
        after = [x for x in inside if x[0] >= pe]
        if after:
            return after[0][3]
    return None


def _check_sentence(i, sent, f, problems):
    n, p = _names(f), f["model"]
    effect = (f["news"] or {}).get("effect")
    ments = _mentions(sent, f)
    clauses = _clauses(sent)
    clause_of = lambda pos: next(c for c in clauses if c[0] <= pos < c[1]) if clauses else (0, len(sent))

    # percentages: each must be the model's number for the team (or draw) it is written with
    seen = {}
    for m in re.finditer(PERCENT_RE, sent):
        num, ps, pe = m.group(1), m.start(), m.end()
        clause = clause_of(ps)
        if "." in num or num.startswith("-"):
            problems.append(f"{num}% is not a forecast (a change in points?)")
            continue
        owner = _owner(sent, ps, pe, ments, clause)
        if owner is None:
            problems.append(f"{num}% is not tied to a team")
            continue
        val, ok = int(num), {p[owner]}
        # the news effect's "before" number only where it reads as one: "from 45%", "45% to 48%",
        # "45% before the team news" (not as the forecast itself)
        if effect and owner == effect["side"] and (sent[:ps].endswith("from ") or re.search(BEFORE_NEWS_RE, sent)
                                                   or re.match(rf"\s*to {effect['after']}\b", sent[pe:])):
            ok.add(effect["before"])
        if val not in ok:
            whose = "the draw's" if owner == "draw" else possessive(n[owner])
            problems.append(f"{num}% is not {whose} forecast ({p[owner]}%)")
        seen.setdefault(owner, []).append((ps, val))
        if any(re.search(pat, sent[clause[0]:clause[1]]) for k, pat in SOURCE_RE.items() if k != "news"):
            problems.append(f"{num}% is credited to a single reason")
    if effect and effect["before"] != effect["after"]:
        nums = seen.get(effect["side"], [])
        vals = [v for _p, v in nums]
        if effect["before"] in vals and effect["after"] in vals:
            frm = re.search(r"\bfrom\b", sent)
            first = min(nums)[1]
            if frm and frm.start() < min(nums)[0] and first != effect["before"]:
                problems.append(f"the team news raised {possessive(n[effect['side']])} chance from "
                                f"{effect['before']}%, not from {first}%")
            if re.search(LOWER_RE, sent):
                problems.append(f"the team news raised {possessive(n[effect['side']])} win chance, "
                                "it did not lower it")

    # what favours whom: each reason must favour the team the facts give, the model its favourite
    absences = bool(re.search(OUT_RE + "|" + DOUBT_RE, sent)) or any(x[2] == "player" for x in ments)
    model_says, earlier = set(), []

    def model_claim(side):
        model_says.add(side)
        team = "a draw" if side == "draw" else n[side]
        if f["favourite"] is None:
            problems.append(f"the model sees the two teams as level, it does not favour {team}")
        elif side != f["favourite"]:
            problems.append(f"the model favours {n[f['favourite']]}, not {team}")

    for a, b in clauses:
        cl = sent[a:b]
        cl_ments = [(x[0] - a, x[1] - a, x[2], x[3]) for x in ments if a <= x[0] < b]
        sources = [k for k, pat in SOURCE_RE.items() if re.search(pat, cl)]
        if sources and re.search(rf"(?:{HELPS_RE}|{HURTS_RE})\W*(?:them|they|their|it)\b", cl):
            problems.append("unclear which team a reason favours ('them')")
        pos = 0
        for s, e, side in _claims(cl, cl_ments, f):
            near = [k for k, pat in SOURCE_RE.items() if re.search(pat, cl[pos:s])]   # "X favours A and Y favours B"
            text, who, pos = (cl[pos:s], near, e) if near else (cl, sources, e)
            if not who:                            # no reason named in the clause
                if absences and re.search(CHANGE_RE, cl):  # "..., which shifts the forecast towards Leeds"
                    who = ["news"]
                elif re.search(MODEL_RE, cl) or (i == 0 and not earlier):
                    who = ["model"]
                else:                              # "..., which helps Leeds": the reason named before it,
                    who = earlier or ["news" if absences else "model"]   # else the model ("Pundits back Leeds")
            team = "a draw" if side == "draw" else n[side]
            for src in who:
                if src == "model":
                    model_claim(side)
                    continue
                expected = _expected(src, text, f)
                label = {"elo": "long-run team strength", "dixon_coles": "the goals model",
                         "news": "the team news"}.get(src, "that form")
                if not expected:
                    problems.append("the team news does not change the rounded forecast" if src == "news"
                                    else f"{label} is not one of the main reasons given")
                elif team not in expected:
                    problems.append(f"{label} favours {' / '.join(sorted(expected))}, not {team}")
        # a later "which helps Leeds" is about the reason named before it, or about the absences
        about_absences = re.search(OUT_RE + "|" + DOUBT_RE, cl) or any(x[2] == "player" for x in cl_ments)
        earlier = sources or (["news"] if about_absences else earlier)
    for side in OTHER:                             # "Leeds, the favourites, ..."
        for m in re.finditer(APPOSITION_RE.replace("TEAM", _team_re(f, side)), sent):
            model_claim(side if m.group(1).startswith("fav") else OTHER[side])

    # the first sentence must name the model's favourite (first, or as "the model favours X"),
    # or say that the two teams are level
    if i == 0 and f["favourite"]:
        teams = [x for x in ments if x[2] == "team"]
        if not teams:
            problems.append("the first sentence does not name the favourite")
        elif teams[0][3] != f["favourite"] and f["favourite"] not in model_says:
            problems.append(f"the model favours {n[f['favourite']]}, not {n[teams[0][3]]}")
    elif i == 0 and not re.search(LEVEL_RE, sent):
        problems.append("the first sentence does not say that the two teams are level")

    # home and away: "Leeds host ...", "the visitors Leeds", "Leeds travel to ..." must fit the facts
    for side, team in n.items():
        t = r"(?<![a-z])" + re.escape(_fold(team)) + r"(?![a-z])"
        if re.search(VENUE_RE[OTHER[side]].replace("TEAM", t), sent):
            problems.append(f"{team} are the {side} team")

    # players: each takes the status word that fits them best in their clause (see _fit: "Leeds are
    # missing A, and B is doubtful"), or else the nearest one in the sentence ("A is out, and so is B"),
    # and must play for the team that word is about: "Leeds are missing A", "A is doubtful for Leeds",
    # else the one team the clause is about ("Leeds must cope without A"), else the team of a label
    # or of an earlier clause ("For Leeds, A is out", "Leeds are without A, and B is doubtful")
    named = {}
    for s, e, k, v in ments:
        if k == "player":
            named.setdefault((s, e), []).append(v)     # a name on both teams' lists matches either
    found, said_of, current = {}, {}, None             # status words: start -> (end, status, team)
    for a, b in _player_clauses(sent, named):
        cl = sent[a:b]
        lab = [sd for sd in OTHER if re.fullmatch(r"[ ,;:]*(?:(?:and|but|while|whereas|meanwhile) )?(?:(?:as )?for "
                                                  r"|at |in )?(?:the )?" + _team_re(f, sd)
                                                  + r"(?: camp| squad| side| team| ranks)?[ ,;:.]*", cl)]
        if lab:                                        # a label for what follows: "For Leeds," "Leeds:"
            current = lab[0]
            continue
        doubt = _spans(DOUBT_RE, cl)
        out = [(s, e) for s, e in _spans(OUT_RE, cl) if not any(d0 <= s < d1 for d0, d1 in doubt)]
        words = [(s, e, "doubtful") for s, e in doubt] + [(s, e, "missing") for s, e in out]
        words += [(s, e, "available") for s, e in _spans(AVAILABLE_RE, cl)
                  if not any(d0 <= s < d1 for d0, d1 in doubt + out)]
        if not words:
            continue
        current = _clause_team(cl, [(x[0] - a, x[1] - a, x[2], x[3]) for x in ments if a <= x[0] < b], f) or current
        for s, e, said in sorted(words):
            side = _status_team(cl, s, e, f) or current
            found[a + s] = (a + e, said, side)
        current = side                                 # the team of the clause's last status word
        spans = [(s - a, e - a) for s, e in named if a <= s < b]
        for ps, pe in spans:
            said_of[(a + ps, a + pe)] = a + min(words, key=lambda w: _fit(cl, ps, pe, w, spans))[0]
    for (ps, pe), cands in named.items():
        if (ps, pe) not in said_of and found:          # no status word in its clause: the nearest one
            said_of[(ps, pe)] = min(found, key=lambda s: (max(s - pe, ps - found[s][0]), s > ps))
        if (ps, pe) not in said_of:
            continue
        _e, said, side = found[said_of[(ps, pe)]]
        name = cands[0][2]
        if not any(st == said for _sd, st, _nm in cands):
            problems.append(f"{name} is {cands[0][1]}, not {said}")
        elif side and not any(sd == side and st == said for sd, st, _nm in cands):
            problems.append(f"{name} plays for {n[cands[0][0]]}, not {n[side]}")
    for (s, _e), cands in named.items():                 # "Leeds' Gnonto"
        for side, team in n.items():
            if all(sd != side for sd, _st, _nm in cands) and re.search(_team_re(f, side) + r"'s? $", sent[:s]):
                problems.append(f"{cands[0][2]} plays for {n[cands[0][0]]}, not {team}")

    # a team with players missing may not be said to have none
    if f["news"]:
        both = re.search(BOTH_FULL_RE, sent) or any(re.search(BOTH_NO_ABSENCES_RE, sent[a:b])
                                                    and re.search(r"missing|absen|injur|\bout\b", sent[a:b])
                                                    for a, b in clauses)
        for side, team in n.items():
            missing = f["news"][side]["missing"]
            if missing and (both or re.search(NO_ABSENCES_RE.replace("TEAM", _team_re(f, side)), sent)):
                problems.append(f"{team} are missing {_join(missing)}")


def check(brief, f):
    """Return a list of problems (empty = the brief states only what the facts say)."""
    ftext = facts_text(f)
    numbers = set(re.findall(r"\d+(?:\.\d+)?", ftext))
    words = set(re.findall(r"[a-z]+", _fold(ftext))) | ALLOWED_WORDS
    folded = " ".join(_fold(brief).split())
    problems = []
    for m in re.finditer(r"(?<![\d.])\d+(?:\.\d+)?", folded):
        if m.group() not in numbers:
            problems.append(f"number {m.group()} is not in the facts")
        elif not re.match(PERCENT_AFTER_RE, folded[m.end():]):    # "Leeds win 26" escapes the % checks
            problems.append(f"{m.group()} is not written as a percentage")
    for m in re.finditer(NUMBER_WORDS_RE, re.sub(r"\bthe two (?:teams|sides)\b", "", folded)):
        problems.append(f"'{m.group()}' is a number that is not in the facts")
    if re.search(NO_FACTS_RE, folded):
        problems.append("mentions bookmakers, odds or pundits, which are not in the facts")
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", brief.strip()) if s]
    if not sentences:                                # e.g. a thinking model that used up num_predict
        problems.append("the brief is empty")
    for s in sentences:
        caps = re.findall(r"[A-ZÀ-ÖØ-Þ][\w'’-]*", s)
        if caps and s.startswith(caps[0]) and _fold(caps[0]) in STARTERS:
            caps = caps[1:]                              # an ordinary word that starts the sentence
        for w in caps:
            for part in re.findall(r"[a-z]+", _fold(w)):
                if len(part) > 2 and part not in words:      # skip possessive 's and initials
                    problems.append(f"'{w}' is not in the facts")
    if re.search(RESULT_RE, folded) or re.search(r"\b\d+\s*[-–]\s*\d+\b", brief):
        problems.append("mentions a result or a score")
    for i, s in enumerate(sentences):
        _check_sentence(i, " ".join(_fold(s).split()), f, problems)
    if len(brief.split()) > 95:
        problems.append("too long")
    if len(sentences) > 4:
        problems.append("more than 4 sentences")
    return list(dict.fromkeys(problems))


# ---------------------------------------------------------------------------- LLM and cache
def installed_models():
    """Names of the models Ollama has, or None when Ollama is not running (cached for a minute)."""
    if time.time() - _models["time"] < 60:
        return _models["names"]
    try:
        r = requests.get(f"{LLM['url']}/api/tags", timeout=3)
        r.raise_for_status()
        names = {m["name"] for m in r.json().get("models", [])}
    except (requests.RequestException, ValueError, KeyError):
        names = None
    _models.update(time=time.time(), names=names)
    return names


def brief_model():
    if LLM.get("brief_model"):
        return LLM["brief_model"]
    names = installed_models()
    if names is None:
        return None
    for m in PREFERRED_MODELS:
        if m in names:
            return m
    return LLM["model"]


def _key(key, facts, model):
    raw = json.dumps({"k": str(key), "f": facts, "m": model, "v": BRIEF_VERSION}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(raw.encode()).hexdigest()


def _load_cache():
    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                    cache[rec["hash"]] = rec
                except (json.JSONDecodeError, KeyError):
                    continue
    return cache


def _save(rec):
    with _lock, open(CACHE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _ask(facts, seed, model):
    prompt = PROMPT.format(example_facts=facts_text(EXAMPLE), example_note=EXAMPLE_NOTE, facts=facts_text(facts))
    body = {"model": model, "stream": False,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": seed, "num_predict": 200}}
    r = requests.post(f"{LLM['url']}/api/chat", json=body, timeout=LLM["timeout_seconds"])
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def get_brief(key, facts, use_llm=True):
    """-> {"text", "source": "llm" | "template", "model", "problems"}"""
    model = brief_model() if use_llm else None
    h = _key(key, facts, model)
    cached = _load_cache().get(h)
    # a saved LLM brief is checked again, so a stricter check() also covers briefs written before it
    if cached and not (cached["source"] == "llm" and check(cached["text"], facts)):
        return {k: cached.get(k) for k in ("text", "source", "model", "problems")}
    rec, drafts, problems = None, [], []
    if use_llm and model is None:
        problems = ["LLM not reachable (Ollama is not running)"]
    elif use_llm:
        for seed in (LLM["seed"], LLM["seed"] + 1):
            try:
                text = _ask(facts, seed, model)
            except requests.RequestException as e:
                problems = [f"LLM not reachable ({type(e).__name__})"]
                break
            problems = check(text, facts)
            if not problems:
                rec = {"text": text, "source": "llm", "model": model, "problems": []}
                break
            drafts.append({"text": text, "problems": problems})
    if rec is None:
        rec = {"text": template_brief(facts), "source": "template", "model": None, "problems": problems}
    if rec["source"] == "llm" or not any("not reachable" in p for p in problems):
        _save({"hash": h, "key": str(key), "version": BRIEF_VERSION, **rec, "llm_model": model, "drafts": drafts})
    return rec


# ---------------------------------------------------------------------------- command line
def _facts_for(app, key):
    import app_service as A
    m = app.match_detail(int(key)) if str(key).isdigit() else app.upcoming_detail(str(key))
    return m, A.brief_facts(m)


def check_saved(app):
    """Re-check every LLM brief saved so far against the current checks."""
    import pandas as pd
    rows = []
    for rec in _load_cache().values():
        drafts = [(rec["text"], rec.get("model"))] if rec["source"] == "llm" else []
        drafts += [(d["text"], rec.get("llm_model")) for d in rec.get("drafts", [])]
        for text, model in drafts:
            try:
                m, facts = _facts_for(app, rec["key"])
            except KeyError:
                continue
            probs = check(text, facts)
            rows.append({"key": rec["key"], "match": f"{m['home']} v {m['away']}", "version": rec.get("version", 1),
                         "model": model, "shown_in_app": rec["source"] == "llm", "passes_now": not probs,
                         "problems": "; ".join(probs), "text": text})
    out = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out.to_csv(os.path.join(RESULTS_DIR, "brief_checks.csv"), index=False, encoding="utf-8-sig")
    if out.empty:
        print("No LLM briefs saved yet.")
        return out
    for v, g in out.groupby("version"):
        print(f"Version {v} drafts: {len(g)}, pass the current checks: {int(g['passes_now'].sum())}")
    print(f"Details: {os.path.join(RESULTS_DIR, 'brief_checks.csv')}")
    return out


def check_templates(app):
    """The template must pass the checks for every match the app can show."""
    bad, n = [], 0
    keys = [r["id"] for r in app.match_list()] + [m["key"] for m in app.upcoming().get("matches", [])]
    for key in keys:
        _m, facts = _facts_for(app, key)
        probs = check(template_brief(facts), facts)
        n += 1
        if probs:
            bad.append((key, probs))
    print(f"Template briefs checked: {n}, with problems: {len(bad)}")
    for key, probs in bad[:10]:
        print(" ", key, probs)
    return bad


def sample(app, n):
    """Write LLM briefs for the matches the news moved most, some random ones and the live round."""
    import random
    rows = app.match_list()
    biggest = sorted(rows, key=lambda r: -abs(r["news_shift_home_pts"]))[:10]
    rest = [r for r in rows if r not in biggest]
    random.Random(SEED).shuffle(rest)
    keys = [r["id"] for r in biggest + rest[:max(0, n - 10)]] + [m["key"] for m in app.upcoming().get("matches", [])]
    print(f"Writing briefs for {len(keys)} matches with {brief_model() or 'no LLM (Ollama is not running)'}...")
    stats = {"llm": 0, "template": 0}
    for i, key in enumerate(keys, 1):
        m, facts = _facts_for(app, key)
        b = get_brief(key, facts)
        stats[b["source"]] += 1
        print(f"{i:3d}/{len(keys)} {m['home']} v {m['away']}: {b['source']}"
              + (f" ({b['problems'][0]})" if b["problems"] else ""))
    print(f"LLM briefs that passed the checks: {stats['llm']} of {len(keys)}; template used: {stats['template']}")
    check_saved(app)


if __name__ == "__main__":
    import app_service as A
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check-saved", action="store_true", help="re-check the saved briefs")
    ap.add_argument("--templates", action="store_true", help="check the template brief for every match")
    ap.add_argument("--sample", type=int, default=0, help="write LLM briefs for this many matches")
    a = ap.parse_args()
    data = A.AppData()
    if a.check_saved:
        check_saved(data)
    elif a.templates:
        check_templates(data)
    elif a.sample:
        sample(data, a.sample)
    else:
        mm, ff = _facts_for(data, data.match_list()[0]["id"])
        print(facts_text(ff))
        print(get_brief(mm["id"], ff))
