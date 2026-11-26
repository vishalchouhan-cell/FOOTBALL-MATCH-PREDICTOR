"""Extraction robustness: what happens when the team news is NOT in the Guardian's fixed template?
And how do model sizes compare?

On the Guardian's templated blocks the rule-based parser is perfect, so it cannot show why an LLM
is useful. This experiment rewrites each of the 60 labelled blocks (data/labels/...label_sheet.csv)
as ordinary sentences, with a fixed program (no LLM): the same players, statuses and injury details,
but no field labels ("Injured", "Doubtful", ...), in a random order, plus distractor names that are
NOT absent (likely substitutes, the leading scorer). The gold labels do not change, so every
extractor is scored on both versions against the same 313 names.

Extractors
  rules              the rule-based parser (match_news.parse_fields)
  LLM, template      the project's prompt v2, written for the labelled template (llm_extract.py)
  LLM, general       a format-free prompt with its own invented free-text example (below)
for each model in --models (default: the config model, plus qwen2.5:7b if Ollama has it).
Scores: precision, recall and F1 by name AND category (as extraction_eval.py), F1 by name only
(category ignored), and the mean seconds per block.

Run:     python src/robustness_eval.py  [--models qwen2.5:3b qwen2.5:7b]  [--limit 10]  [--full]
         (extra models run only the template prompt on the original text and the general prompt on
         free text, unless --full)
Outputs: data/labels/free_text_blocks.csv   the rewritten blocks (check a few by eye)
         data/processed/robustness_llm.jsonl cache (re-running continues where it stopped)
         results/extraction_robustness.csv
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time

import pandas as pd
import requests

import llm_extract as LX
import match_news as MN
from config import CFG, PROCESSED_DIR, RESULTS_DIR, ROOT, SEED
from extraction_eval import CATEGORIES, SHEET, names_from_label, norm

LLM = CFG["llm"]
FREE_TEXT = os.path.join(ROOT, "data", "labels", "free_text_blocks.csv")
CACHE = os.path.join(PROCESSED_DIR, "robustness_llm.jsonl")
OUT = os.path.join(RESULTS_DIR, "extraction_robustness.csv")
EXTRA_MODEL = "qwen2.5:7b"

# ---------------------------------------------------------------------------
# the general (format-free) prompt, with an invented free-text example
# ---------------------------------------------------------------------------
SYSTEM_G = ("You read football team news and extract which players will miss the match or might miss it. "
            "Answer with JSON only.")
PROMPT_G = """Team news for {team} before one match:
\"\"\"{text}\"\"\"

List the players of {team} who will miss the match or might miss it, in four groups:
- injured: ruled out by an injury or illness
- doubtful: might not be fit, faces a fitness test, or is described as a doubt
- suspended: banned or serving a suspension
- unavailable: missing for any other reason (not eligible, personal reasons, loan terms)
Put only the player's name in "name", exactly as written, and the reason in "detail".
Do not list players who are fit, expected to start, substitutes or goal scorers.
Never add players who are not in the text."""
EXAMPLE_G = ("Northbridge will be without Varga, who is still nursing a hamstring injury, while "
             "Ruiz-Hart faces a late fitness test after illness. Okafor serves a one-match ban and "
             "Pellegrini is not eligible to face his parent club. Halley and Mercer are among the likely "
             "substitutes, and Lindqvist is the leading scorer with nine goals.")
ANSWER_G = json.dumps({"injured": [{"name": "Varga", "detail": "hamstring"}],
                       "doubtful": [{"name": "Ruiz-Hart", "detail": "illness"}],
                       "suspended": [{"name": "Okafor", "detail": "one-match ban"}],
                       "unavailable": [{"name": "Pellegrini", "detail": "not eligible against parent club"}]})


def ask(model, prompt_kind, team, text, session):
    if prompt_kind == "template":
        system, prompt, ex_text, ex_answer = LX.SYSTEM, LX.PROMPT, LX.EXAMPLE_TEXT, LX.EXAMPLE_ANSWER
    else:
        system, prompt, ex_text, ex_answer = SYSTEM_G, PROMPT_G, EXAMPLE_G, ANSWER_G
    body = {"model": model, "stream": False, "format": LX.SCHEMA,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt.format(team="Northbridge", text=ex_text)},
                         {"role": "assistant", "content": ex_answer},
                         {"role": "user", "content": prompt.format(team=team, text=text)}],
            "options": {"temperature": LLM["temperature"], "seed": LLM["seed"],
                        "num_predict": LLM["max_output_tokens"]}}
    r = session.post(f"{LLM['url']}/api/chat", json=body, timeout=LLM["timeout_seconds"])
    r.raise_for_status()
    return r.json()["message"]["content"]


# ---------------------------------------------------------------------------
# rewriting a labelled block as free text (deterministic, no LLM)
# ---------------------------------------------------------------------------
NO_INJURY_WORD = {"", "unknown", "illness", "ill", "personal", "personal reasons", "not known", "knock?"}
INJ = ["{n} is out with {a} {inj} injury", "{n} remains sidelined by {a} {inj} problem",
       "{n} will miss the game because of {a} {inj} injury", "there is still no {n}, who is recovering from {a} {inj} issue"]
INJ_PLAIN = ["{n} is ruled out{why}", "{n} has not recovered in time{why}", "{n} is still on the treatment table{why}"]
DOUBT = ["{n} faces a late fitness test{why}", "{n} is a doubt{why}", "{n} may not be fit in time{why}",
         "it is unclear whether {n} will be ready{why}"]
SUSP = ["{n} serves a suspension", "{n} is banned for this one", "{n} misses out through suspension"]
UNAV = ["{n} is not available for selection{why}", "{n} cannot play{why}", "{n} will not be involved{why}"]
CONNECT = ["", "Meanwhile, ", "Elsewhere, ", "In addition, ", "Also, "]


def article(word):
    return "an" if word[:1].lower() in "aeiou" else "a"


def clause(rng, name, status, detail):
    parts = [p.strip() for p in str(detail or "").split(",")]
    why = f" ({detail})" if detail else ""
    if status == "injured":
        inj = parts[0].lower() if parts else ""
        if inj in NO_INJURY_WORD or not re.fullmatch(r"[a-z ]{3,25}", inj):
            return rng.choice(INJ_PLAIN).format(n=name, why=why)
        return rng.choice(INJ).format(n=name, a=article(inj), inj=inj)
    pool = {"doubtful": DOUBT, "suspended": SUSP, "unavailable": UNAV}[status]
    return rng.choice(pool).format(n=name, why=why)


def distractors(block_text, absent_norm):
    """Names that are in the block but NOT absent: likely substitutes and the leading scorer."""
    subs, scorer = [], []
    m = re.search(r"Subs from (.*?)(?=\b(?:Doubtful|Injured|Unavailable|Suspended|Discipline|Form|Leading)\b)",
                  block_text, re.S)
    if m:
        subs = [s.strip(" .") for s in m.group(1).split(",") if s.strip(" .")]
    m = re.search(r"Leading scorers? (.+?)\s*\d", block_text)
    if m:
        scorer = [s.strip() for s in re.split(r",| and ", m.group(1)) if s.strip()]
    ok = lambda n: n and norm(n) not in absent_norm and len(n) < 30 and not re.search(r"\d", n)
    return [s for s in subs if ok(s)][:4], [s for s in scorer if ok(s)][:1]


def join_names(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def free_text(row, details, rng):
    team = row["team"]
    players = [(n.strip(), c) for c in CATEGORIES for n in str(row[c]).split(";") if n.strip()]
    rng.shuffle(players)
    clauses = [clause(rng, n, c, details.get((c, norm(n)), "")) for n, c in players]
    sentences = []
    while clauses:
        take = clauses[:2] if len(clauses) > 1 and rng.random() < 0.5 else clauses[:1]
        clauses = clauses[len(take):]
        s = ", while ".join(take)
        s = rng.choice(CONNECT) + s if sentences else s
        sentences.append(s[0].upper() + s[1:] + ".")
    if not players:
        sentences.append(f"{team} report no fresh injury or suspension worries.")
    subs, scorer = distractors(row["block_text"], {norm(n) for n, _ in players})
    if subs:
        sentences.append(f"{join_names(subs)} {'is' if len(subs) == 1 else 'are'} among the likely substitutes.")
    if scorer:
        sentences.append(f"{scorer[0]} has been the main source of goals this season.")
    return " ".join(sentences)


def build_free_text():
    labels = pd.read_csv(SHEET, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    labels = labels[labels["done"].str.strip() != ""].copy()
    blocks = pd.read_csv(MN.BLOCKS_PATH)
    blocks["match_id"] = blocks["match_id"].astype(str)
    rows = []
    for _, r in labels.iterrows():
        b = blocks[(blocks["match_id"] == r["match_id"]) & (blocks["side"] == r["side"])].iloc[0]
        details = {(c, norm(p["name"])): p.get("detail", "") for c in CATEGORIES for p in json.loads(b[f"rules_{c}"])}
        rng = random.Random(f"{SEED}-{r['match_id']}-{r['side']}")
        rows.append({**{k: r[k] for k in ["match_id", "side", "team", "Date"] + CATEGORIES},
                     "original_text": r["block_text"], "free_text": free_text(r, details, rng)})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(FREE_TEXT), exist_ok=True)
    df.to_csv(FREE_TEXT, index=False, encoding="utf-8-sig")
    return df


# ---------------------------------------------------------------------------
# running and scoring
# ---------------------------------------------------------------------------

def installed_models():
    try:
        r = requests.get(f"{LLM['url']}/api/tags", timeout=10)
        return {m["name"] for m in r.json().get("models", [])}
    except requests.RequestException:
        return None


def load_cache():
    out = {}
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    out[rec["key"]] = rec
                except (json.JSONDecodeError, KeyError):
                    pass
    return out


def run_llm(df, model, prompt_kind, variant, cache, session):
    """LLM extraction for every block of one text variant; cached and resumable."""
    out = []
    todo = 0
    for i, r in df.iterrows():
        text = r[f"{variant}_text"]
        key = "|".join([model, prompt_kind, variant, str(r["match_id"]), r["side"],
                        hashlib.sha1(text.encode()).hexdigest()[:12]])
        rec = cache.get(key)
        if rec is None:
            todo += 1
            t0 = time.time()
            try:
                raw = ask(model, prompt_kind, r["team"], text, session)
                lists, dropped = LX.clean(raw, text)
            except requests.RequestException as e:
                print(f"    {model} failed on block {i}: {type(e).__name__}")
                continue
            rec = {"key": key, "lists": lists, "dropped": dropped, "seconds": round(time.time() - t0, 2)}
            cache[key] = rec
            with open(CACHE, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if todo % 10 == 0:
                print(f"    {model} / {prompt_kind} prompt / {variant}: {i + 1} of {len(df)} blocks")
        out.append((r, rec))
    return out


def score(pairs, name):
    """pairs: list of (label row, {"lists": {...}, "seconds": s, "dropped": d})."""
    tp = fp = fn = 0
    tp_any = fp_any = fn_any = 0
    for r, rec in pairs:
        lists = rec["lists"] or {}
        gold = {(c, n) for c in CATEGORIES for n in names_from_label(r[c])}
        pred = {(c, norm(p["name"])) for c in CATEGORIES for p in lists.get(c, [])}
        tp, fp, fn = tp + len(gold & pred), fp + len(pred - gold), fn + len(gold - pred)
        g_any, p_any = {n for _, n in gold}, {n for _, n in pred}
        tp_any, fp_any, fn_any = tp_any + len(g_any & p_any), fp_any + len(p_any - g_any), fn_any + len(g_any - p_any)
    f1 = lambda t, p, n: 2 * t / (2 * t + p + n) if t + p + n else 1.0
    secs = [rec.get("seconds") for _, rec in pairs if rec.get("seconds") is not None]
    return {**name, "blocks": len(pairs), "true_names": tp + fn,
            "precision": round(tp / (tp + fp), 3) if tp + fp else 1.0,
            "recall": round(tp / (tp + fn), 3) if tp + fn else 1.0,
            "f1": round(f1(tp, fp, fn), 3), "f1_name_only": round(f1(tp_any, fp_any, fn_any), 3),
            # name only = the right player found, whatever status (injured, doubtful, ...) it was given
            "precision_name_only": round(tp_any / (tp_any + fp_any), 3) if tp_any + fp_any else 1.0,
            "recall_name_only": round(tp_any / (tp_any + fn_any), 3) if tp_any + fn_any else 1.0,
            "seconds_per_block": round(sum(secs) / len(secs), 2) if secs else None,
            "names_dropped_by_guard": sum(rec.get("dropped", 0) for _, rec in pairs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="Ollama models (default: config model + qwen2.5:7b if installed)")
    ap.add_argument("--limit", type=int, help="only the first N labelled blocks (quick test)")
    ap.add_argument("--full", action="store_true", help="every prompt/text combination for every model")
    a = ap.parse_args()

    df = build_free_text()
    if a.limit:
        df = df.head(a.limit)
    print(f"Rewrote {len(df)} labelled blocks as free text -> {FREE_TEXT}")
    print("Example:\n  " + df.iloc[0]["free_text"][:400])

    rows = []
    for variant in ("original", "free"):
        pairs = []
        for _, r in df.iterrows():
            parsed = MN.parse_fields(r[f"{variant}_text"])
            pairs.append((r, {"lists": {f.lower(): parsed[f] for f in MN.ABSENCE_FIELDS}}))
        rows.append(score(pairs, {"extractor": "Rule-based parser", "model": "", "prompt": "", "text": variant}))

    available = installed_models()
    if available is None:
        print(f"Ollama is not running at {LLM['url']}: only the rule-based parser was scored.")
        models = []
    else:
        models = a.models or [LLM["model"]] + ([EXTRA_MODEL] if any(m.startswith(EXTRA_MODEL) for m in available) else [])
        missing = [m for m in models if m not in available and f"{m}:latest" not in available]
        if missing:
            print(f"Not installed in Ollama (skipped): {missing}. Install with: ollama pull <name>")
            models = [m for m in models if m not in missing]
        if EXTRA_MODEL not in models and not a.models:
            print(f"Tip: 'ollama pull {EXTRA_MODEL}' adds the model-size comparison.")
    cache = load_cache()
    session = requests.Session()
    for model in models:
        # the main model runs every combination; extra models only the two that answer the size question
        combos = ([(p, v) for p in ("template", "general") for v in ("original", "free")]
                  if model == LLM["model"] or a.full else [("template", "original"), ("general", "free")])
        for prompt_kind, variant in combos:
            print(f"  {model}, {prompt_kind} prompt, {variant} text ...")
            pairs = run_llm(df, model, prompt_kind, variant, cache, session)
            rows.append(score(pairs, {"extractor": "LLM", "model": model, "prompt": prompt_kind, "text": variant}))

    res = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    res.to_csv(OUT, index=False)
    pd.set_option("display.width", 200)
    print("\nExtraction on the Guardian template (original) and on the same news as free text (free):")
    print(res.to_string(index=False))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
