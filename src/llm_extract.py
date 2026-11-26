"""LLM extraction of absent players from team-news text, with a local model served by Ollama.

For every team-news block (match_news.py) the model is asked which players the text lists
as injured, doubtful, suspended or unavailable. The answer is forced into a JSON schema
(Ollama's `format` field), generated at temperature 0 with a fixed seed.

Safeguards
- Hallucination guard: a returned name is kept only if it actually appears in the block
  text; dropped names are counted and reported.
- The model only reads text published before kickoff (usable blocks), and its task is to
  copy names from that text, not to predict anything.
- Resumable: every answer is cached in data/processed/team_news_llm.jsonl; a re-run skips
  blocks already done, so the job can be stopped and restarted at any time.
- Parallel: config llm.parallel requests are sent at once, so a GPU is kept busy (Ollama
  serves several requests together). Batched GPU arithmetic can make answers differ very
  slightly between runs even at temperature 0; set parallel: 1 for strict repeatability.

Setup (once):   install Ollama from https://ollama.com, then:  ollama pull qwen2.5:3b
Prompt history (version 2 is used): a pilot of version 1 on 60 blocks recovered only 68%
of the names the rule parser found - it put injury details inside names and mixed up
categories. Version 2 adds one worked example with invented players, splits "Name (detail)"
answers, and uses a stricter guard. Its prompt checks use --pilot, i.e. blocks that are NOT
in the hand-label sheet, so the prompt is never tuned on the evaluation blocks.

Usage:
    python src/llm_extract.py --pilot 40    40 random blocks outside the label sheet + agreement with the rules
    python src/llm_extract.py --labelled    only the blocks in the label sheet (quick check)
    python src/llm_extract.py --limit 50    the first 50 blocks not done yet
    python src/llm_extract.py               all usable blocks not done yet
Output: data/processed/team_news_llm.csv (llm_injured, llm_doubtful, ... in the same
        format as the rule-based columns, so absence_impact.py and extraction_eval.py
        can use either extractor)
"""
import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import re
import sys
import time
import unicodedata

import pandas as pd
import requests

from config import CFG, PROCESSED_DIR, ROOT
from match_news import BLOCKS_PATH

LLM = CFG["llm"]
CACHE = os.path.join(PROCESSED_DIR, "team_news_llm.jsonl")
LLM_CSV = os.path.join(PROCESSED_DIR, "team_news_llm.csv")
SHEET = os.path.join(ROOT, "data", "labels", "team_news_label_sheet.csv")
LOG = os.path.join(ROOT, "logs", "llm_log.txt")


def log(msg):
    """Print and also append to logs/llm_log.txt (so the run can be checked afterwards)."""
    print(msg, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}\n")


def stop(msg):
    log("STOPPED: " + msg)
    sys.exit(1)
CATEGORIES = ["injured", "doubtful", "suspended", "unavailable"]

_PLAYER_LIST = {"type": "array", "items": {"type": "object",
                                           "properties": {"name": {"type": "string"}, "detail": {"type": "string"}},
                                           "required": ["name"]}}
SCHEMA = {"type": "object", "properties": {c: _PLAYER_LIST for c in CATEGORIES}, "required": CATEGORIES}

PROMPT_VERSION = 2
SYSTEM = ("You read football team news and extract which players are absent. "
          "Answer with JSON only.")
PROMPT = """Team news for {team} before one match:
\"\"\"{text}\"\"\"

The text has labelled fields. Copy the players listed right after each label, up to the next label:
- injured: names after "Injured"
- doubtful: names after "Doubtful"
- suspended: names after "Suspended"
- unavailable: names after "Unavailable"
Put only the player's name in "name" (exactly as written) and the words in brackets in "detail".
Ignore "Subs from", "Discipline", "Form" and "Leading scorer". A field that says "None" gives an
empty list. Never add players who are not in the text."""
# one worked example with invented players and an invented team (no real match information)
EXAMPLE_TEXT = ("Subs from Halley, Mercer, Okafor, Lindqvist Doubtful Varga (hamstring), Ruiz-Hart (illness) "
                "Injured Tembo (knee, 12 Mar), Okonkwo-Bale (ankle, unknown) Suspended Pellow (second of two) "
                "Unavailable None Discipline Y30 R1 Form WDLWWD Leading scorer Lindqvist 9")
EXAMPLE_ANSWER = json.dumps({
    "injured": [{"name": "Tembo", "detail": "knee, 12 Mar"}, {"name": "Okonkwo-Bale", "detail": "ankle, unknown"}],
    "doubtful": [{"name": "Varga", "detail": "hamstring"}, {"name": "Ruiz-Hart", "detail": "illness"}],
    "suspended": [{"name": "Pellow", "detail": "second of two"}],
    "unavailable": []})
NOT_NAMES = {"none", "form", "discipline", "subs", "from", "doubtful", "injured", "suspended",
             "unavailable", "leading", "scorer", "scorers", "unknown", "venue", "referee"}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


def check_server(session):
    try:
        r = session.get(f"{LLM['url']}/api/tags", timeout=10)
        r.raise_for_status()
    except requests.RequestException:
        stop(f"Cannot reach Ollama at {LLM['url']}. Install it from https://ollama.com and make sure it is running "
             f"(after installing, start 'Ollama' from the Start menu once).")
    names = {m.get("name") for m in r.json().get("models", [])}
    want = LLM["model"]
    if want not in names and f"{want}:latest" not in names:
        stop(f"Model '{want}' is not downloaded yet (models present: {sorted(n for n in names if n) or 'none'}). "
             f"Run this once in Command Prompt:  ollama pull {want}")


def ask(session, team, text, model=None):
    body = {
        "model": model or LLM["model"], "stream": False, "format": SCHEMA,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": PROMPT.format(team="Northbridge", text=EXAMPLE_TEXT)},
                     {"role": "assistant", "content": EXAMPLE_ANSWER},
                     {"role": "user", "content": PROMPT.format(team=team, text=text)}],
        "options": {"temperature": LLM["temperature"], "seed": LLM["seed"], "num_predict": LLM["max_output_tokens"]},
    }
    r = session.post(f"{LLM['url']}/api/chat", json=body, timeout=LLM["timeout_seconds"])
    r.raise_for_status()
    return r.json()["message"]["content"]


def tokens(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.findall(r"[a-z]+", s)


def appears_in(name_tokens, text_tokens):
    n = len(name_tokens)
    return n > 0 and any(text_tokens[i:i + n] == name_tokens for i in range(len(text_tokens) - n + 1))


def clean(raw, text):
    """Parse the model's JSON, split 'Name (detail)' answers, and drop any name that is not a
    whole-word sequence of the block text or that is a field word ('Form', 'None', ...)."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None, 0
    text_tokens = tokens(text)
    out, dropped = {}, 0
    for c in CATEGORIES:
        keep = []
        for p in data.get(c, []) or []:
            name = str(p.get("name", "")).strip() if isinstance(p, dict) else str(p).strip()
            detail = str(p.get("detail", "") or "").strip() if isinstance(p, dict) else ""
            m = re.match(r"^([^()]+?)\s*\((.*)\)?\s*$", name)
            if m:
                name, detail = m.group(1).strip(), detail or m.group(2).rstrip(")").strip()
            name = name.strip(" ,.;")
            nt = tokens(name)
            if not nt or name.lower() == "none":
                continue
            if any(t in NOT_NAMES for t in nt) or not appears_in(nt, text_tokens):
                dropped += 1
                continue
            keep.append({"name": name, "detail": detail})
        out[c] = keep
    return out, dropped


def load_cache():
    done = {}
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("model") == LLM["model"] and rec.get("prompt_version") == PROMPT_VERSION:
                    done[(rec["match_id"], rec["side"])] = rec
    return done


def write_old_versions():
    """Save answers from earlier prompt versions (kept in the cache) as their own files,
    team_news_llm_v<N>.csv with columns llmv<N>_..., so prompt versions can be compared."""
    if not os.path.exists(CACHE):
        return
    by_version = {}
    with open(CACHE, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            v = rec.get("prompt_version") or 1
            if rec.get("model") == LLM["model"] and v != PROMPT_VERSION:
                by_version.setdefault(v, {})[(rec["match_id"], rec["side"])] = rec
    for v, recs in by_version.items():
        rows = []
        for (mid, side), rec in recs.items():
            row = {"match_id": mid, "side": side, f"llmv{v}_ok": rec["parsed"] is not None}
            for c in CATEGORIES:
                row[f"llmv{v}_{c}"] = json.dumps((rec["parsed"] or {}).get(c, []), ensure_ascii=False)
            rows.append(row)
        path = os.path.join(PROCESSED_DIR, f"team_news_llm_v{v}.csv")
        pd.DataFrame(rows).sort_values(["match_id", "side"]).to_csv(path, index=False)
        log(f"Saved {len(rows)} answers from prompt version {v} to {path}")


def write_csv(done):
    write_old_versions()
    rows = []
    for (mid, side), rec in done.items():
        row = {"match_id": mid, "side": side, "llm_model": rec["model"], "llm_ok": rec["parsed"] is not None,
               "llm_hallucinated_names": rec["dropped"], "llm_seconds": rec["seconds"]}
        for c in CATEGORIES:
            row[f"llm_{c}"] = json.dumps((rec["parsed"] or {}).get(c, []), ensure_ascii=False)
        rows.append(row)
    pd.DataFrame(rows).sort_values(["match_id", "side"]).to_csv(LLM_CSV, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labelled", action="store_true", help="only blocks in the label sheet")
    ap.add_argument("--limit", type=int, default=None, help="process at most N new blocks")
    ap.add_argument("--pilot", type=int, default=None, help="N random blocks outside the label sheet")
    ap.add_argument("--parallel", type=int, default=None, help="requests sent at once (default: config llm.parallel)")
    args = ap.parse_args()

    blocks = pd.read_csv(BLOCKS_PATH)
    todo = blocks[blocks["usable"]]
    if args.labelled:
        if not os.path.exists(SHEET):
            stop("No label sheet found; run  python src/extraction_eval.py --make-sheet  first.")
        keys = pd.read_csv(SHEET, encoding="utf-8-sig", usecols=["match_id", "side"])
        todo = todo.merge(keys, on=["match_id", "side"])
    if args.pilot:
        if os.path.exists(SHEET):
            keys = pd.read_csv(SHEET, encoding="utf-8-sig", usecols=["match_id", "side"])
            in_sheet = set(zip(keys["match_id"], keys["side"]))
            todo = todo[[(m, s) not in in_sheet for m, s in zip(todo["match_id"], todo["side"])]]
        todo = todo.sample(min(args.pilot, len(todo)), random_state=CFG["seed"])
    pilot_keys = set(zip(todo["match_id"], todo["side"]))
    done = load_cache()
    todo = todo[[(m, s) not in done for m, s in zip(todo["match_id"], todo["side"])]]
    if args.limit:
        todo = todo.head(args.limit)
    mode = "pilot blocks" if args.pilot else ("label-sheet blocks" if args.labelled else "all usable blocks")
    log(f"Model {LLM['model']}, prompt v{PROMPT_VERSION} ({mode}): "
        f"{len(done)} blocks already done, {len(todo)} to process.")
    if todo.empty:
        write_csv(done)
        if args.pilot:
            agreement(done, blocks, pilot_keys)
        return

    check_server(requests.Session())
    workers = max(1, args.parallel or int(LLM.get("parallel", 1)))
    log(f"Sending {workers} request(s) at a time.")
    local = threading.local()

    def work(b):
        if not hasattr(local, "session"):
            local.session = requests.Session()
        t0 = time.time()
        return b, ask(local.session, b["team"], b["block_text"]), time.time() - t0

    start, failures, recent = time.time(), 0, []
    pool = ThreadPoolExecutor(max_workers=workers)
    with open(CACHE, "a", encoding="utf-8") as cache:
        futures = [pool.submit(work, b) for _, b in todo.iterrows()]
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                b, raw, secs = fut.result()
            except requests.RequestException as e:
                failures += 1  # counts failures IN A ROW (reset after every success)
                log(f"  request failed (will be retried on the next run): {e}")
                if failures >= 5:
                    log("  5 failures in a row - stopping; check that Ollama is running, then re-run "
                        "to continue where it stopped.")
                    break
                time.sleep(30)
                continue
            failures = 0
            parsed, dropped = clean(raw, b["block_text"])
            rec = {"match_id": int(b["match_id"]), "side": b["side"], "model": LLM["model"],
                   "prompt_version": PROMPT_VERSION,
                   "parsed": parsed, "dropped": dropped, "raw": raw, "seconds": round(secs, 2)}
            cache.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cache.flush()
            done[(rec["match_id"], rec["side"])] = rec
            recent.append(time.time())
            if i % 25 == 0 or i == len(todo):
                # speed over the last 25 blocks only, so a pause (e.g. the laptop sleeping) does not
                # distort the estimate for the rest of the run
                window = recent[-26:]
                rate = (window[-1] - (window[0] if len(window) > 1 else start)) / max(len(window) - 1, 1)
                log(f"  {i}/{len(todo)} blocks, {rate:.1f} s per block recently, "
                    f"about {rate * (len(todo) - i) / 60:.0f} min left")
    pool.shutdown(wait=False, cancel_futures=True)
    write_csv(done)
    ok = sum(r["parsed"] is not None for r in done.values())
    dropped = sum(r["dropped"] for r in done.values())
    log(f"Done: {len(done)} blocks extracted ({ok} valid JSON); names dropped by the hallucination guard: {dropped}")
    log(f"Saved {LLM_CSV}")
    if args.pilot:
        agreement(done, blocks, pilot_keys)


def agreement(done, blocks, keys):
    """How closely the LLM reproduces the rule parser on the given blocks (not an accuracy
    measure - the hand labels are - but a quick check that the prompt works)."""
    both = only_rules = only_llm = 0
    for _, b in blocks.iterrows():
        k = (b["match_id"], b["side"])
        if k not in keys or k not in done or done[k]["parsed"] is None:
            continue
        for c in CATEGORIES:
            r = {norm(p["name"]) for p in json.loads(b[f"rules_{c}"])}
            l = {norm(p["name"]) for p in done[k]["parsed"][c]}
            both += len(r & l)
            only_rules += len(r - l)
            only_llm += len(l - r)
    total = both + only_rules
    log(f"Agreement with the rule parser on {len(keys)} pilot blocks: LLM finds {both}/{total} "
        f"({both / max(total, 1):.0%}) of the rule names (same category); {only_llm} extra LLM names.")


if __name__ == "__main__":
    main()
