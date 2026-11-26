"""Measures how accurately team news is turned into absence lists, against hand labels.

Step 1 - make the labelling sheet (once; never overwrites an existing sheet):
    python src/extraction_eval.py --make-sheet
  writes data/labels/team_news_label_sheet.csv with LABEL_SAMPLE random team-news blocks
  (equal numbers per season). For each row, read block_text and type the players into the
  columns injured / doubtful / suspended / unavailable, separated by semicolons, surnames as
  written in the text (e.g.  Timber; Saka ). Leave a cell empty when there are none, and
  type x in the 'done' column when a row is finished (so "no absences" differs from "not done").

Step 2 - score every extractor that exists (rules now, LLM later) against the labels:
    python src/extraction_eval.py
  Output: results/extraction_eval.csv  (precision, recall and F1 per category, name level)

Independent second labelling (inter-annotator agreement):
    python src/extraction_eval.py --make-author-sheet
  writes data/labels/team_news_label_sheet_author.csv: the same 60 blocks with EMPTY label columns,
  so the author can label them without seeing the first labels. Fill it in exactly like the first
  sheet (names separated by ';', x in 'done'). The next evaluation then also reports
    results/label_agreement.csv        how far the two labellings agree (author = reference)
    results/extraction_eval_author.csv every extractor scored against the author's labels
"""
import argparse
import glob
import json
import os
import re
import sys
import unicodedata

import pandas as pd

from config import RESULTS_DIR, ROOT, SEED
from match_news import BLOCKS_PATH

LLM_CSV = os.path.join(ROOT, "data", "processed", "team_news_llm.csv")

LABEL_DIR = os.path.join(ROOT, "data", "labels")
SHEET = os.path.join(LABEL_DIR, "team_news_label_sheet.csv")
AUTHOR_SHEET = os.path.join(LABEL_DIR, "team_news_label_sheet_author.csv")
LABEL_SAMPLE = 60
CATEGORIES = ["injured", "doubtful", "suspended", "unavailable"]


def norm(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


def make_sheet():
    if os.path.exists(SHEET):
        print(f"{SHEET} already exists - not overwriting your labels.")
        return
    blocks = pd.read_csv(BLOCKS_PATH)
    usable = blocks[blocks["usable"]]
    per_season = LABEL_SAMPLE // usable["Season"].nunique()
    sample = (usable.groupby("Season", group_keys=False)
              .apply(lambda g: g.sample(min(per_season, len(g)), random_state=SEED)))
    sheet = sample[["match_id", "side", "team", "Date", "block_text"]].copy()
    for c in CATEGORIES + ["done", "notes"]:
        sheet[c] = ""
    os.makedirs(LABEL_DIR, exist_ok=True)
    sheet.to_csv(SHEET, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows accents correctly
    print(f"Wrote {len(sheet)} blocks to {SHEET}. Fill in the columns {CATEGORIES} (names separated by ';').")


def make_author_sheet():
    if os.path.exists(AUTHOR_SHEET):
        print(f"{AUTHOR_SHEET} already exists - not overwriting your labels.")
        return
    if not os.path.exists(SHEET):
        sys.exit("Make the first label sheet first:  python src/extraction_eval.py --make-sheet")
    first = pd.read_csv(SHEET, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    sheet = first[["match_id", "side", "team", "Date", "block_text"]].copy()
    for c in CATEGORIES + ["done", "notes"]:
        sheet[c] = ""
    sheet.to_csv(AUTHOR_SHEET, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(sheet)} blocks with empty labels to {AUTHOR_SHEET}.")


def read_labels(path):
    labels = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    labels[["match_id"]] = labels[["match_id"]].astype(int)
    return labels[labels["done"].str.strip() != ""]


def prf(gold_sets, pred_sets):
    tp = sum(len(g & p) for g, p in zip(gold_sets, pred_sets))
    fp = sum(len(p - g) for g, p in zip(gold_sets, pred_sets))
    fn = sum(len(g - p) for g, p in zip(gold_sets, pred_sets))
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return {"true_names": tp + fn, "precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


def looks_copied(author, first):
    """True if every row of the second sheet has exactly the same label cells AND notes as the
    first sheet. Two people labelling independently almost never write identical free-text
    notes, so this means the sheet was copied and the agreement would be meaningless."""
    cols = CATEGORIES + ["notes"]
    both = author.merge(first, on=["match_id", "side"], suffixes=("_a", "_f"))
    if both.empty or "notes" not in author.columns or "notes" not in first.columns:
        return False
    same = all((both[f"{c}_a"].str.strip() == both[f"{c}_f"].str.strip()).all() for c in cols)
    return same and (both["notes_a"].str.strip() != "").any()


def agreement(author, first):
    """How far the first labels agree with the author's (author = reference), per category."""
    both = author.merge(first, on=["match_id", "side"], suffixes=("_author", "_first"))
    rows = []
    for cat in CATEGORIES + ["all"]:
        cats = CATEGORIES if cat == "all" else [cat]
        gold = [{(c, n) for c in cats for n in names_from_label(r[f"{c}_author"])} for _, r in both.iterrows()]
        pred = [{(c, n) for c in cats for n in names_from_label(r[f"{c}_first"])} for _, r in both.iterrows()]
        rows.append({"category": cat, "blocks": len(both), **prf(gold, pred),
                     "blocks_identical": round(sum(g == p for g, p in zip(gold, pred)) / max(len(both), 1), 3)})
    return pd.DataFrame(rows)


def names_from_label(cell):
    if pd.isna(cell) or not str(cell).strip():
        return set()
    return {norm(n) for n in str(cell).split(";") if norm(n)}


def names_from_extractor(cell):
    return {norm(p["name"]) for p in json.loads(cell)} if isinstance(cell, str) else set()


def extractor_blocks():
    blocks = pd.read_csv(BLOCKS_PATH)
    if os.path.exists(LLM_CSV):
        llm = pd.read_csv(LLM_CSV)
        blocks = blocks.merge(llm[["match_id", "side"] + [f"llm_{c}" for c in CATEGORIES]],
                              on=["match_id", "side"], how="left")
    # earlier prompt versions (llm_extract.py writes team_news_llm_v<N>.csv)
    for path in sorted(glob.glob(os.path.join(os.path.dirname(LLM_CSV), "team_news_llm_v*.csv"))):
        old = pd.read_csv(path)
        cols = [c for c in old.columns if any(c.endswith(f"_{cat}") for cat in CATEGORIES)]
        blocks = blocks.merge(old[["match_id", "side"] + cols], on=["match_id", "side"], how="left")
    return blocks


def score_extractors(labelled, blocks):
    merged = labelled.merge(blocks, on=["match_id", "side"], suffixes=("", "_b"))
    extractors = sorted({c.split("_")[0] for c in blocks.columns
                         if any(c.endswith(f"_{cat}") for cat in CATEGORIES) and not c.startswith(("rules_n", "llm_n"))})
    rows = []
    for ex in extractors:
        scored = merged[merged[f"{ex}_injured"].apply(lambda v: isinstance(v, str))]
        for cat in CATEGORIES + ["all"]:
            cats = CATEGORIES if cat == "all" else [cat]
            gold = [{(c, n) for c in cats for n in names_from_label(r[c])} for _, r in scored.iterrows()]
            pred = [{(c, n) for c in cats for n in names_from_extractor(r.get(f"{ex}_{c}"))} for _, r in scored.iterrows()]
            rows.append({"extractor": ex, "category": cat, "blocks": len(scored), **prf(gold, pred)})
    return pd.DataFrame(rows), len(merged)


def evaluate():
    if not os.path.exists(SHEET):
        sys.exit("No label sheet yet: run  python src/extraction_eval.py --make-sheet  and fill it in.")
    labelled = read_labels(SHEET)
    if labelled.empty:
        sys.exit("No rows are marked done yet (type x in the 'done' column of finished rows).")
    blocks = extractor_blocks()
    out, n = score_extractors(labelled, blocks)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out.to_csv(os.path.join(RESULTS_DIR, "extraction_eval.csv"), index=False)
    print(f"Scored {n} labelled blocks.")
    print(out.to_string(index=False))

    if os.path.exists(AUTHOR_SHEET):
        author = read_labels(AUTHOR_SHEET)
        if author.empty:
            print(f"\n{AUTHOR_SHEET}: no rows marked done yet.")
            return
        if looks_copied(author, labelled):
            print(f"\nWARNING: {AUTHOR_SHEET} has exactly the same labels AND notes as the first sheet in "
                  f"every row, so it looks copied, not independently labelled. Inter-annotator agreement "
                  f"is NOT computed. Create a fresh empty sheet (delete the file, then run with "
                  f"--make-author-sheet) and fill it in without looking at the first labels.")
            return
        agree = agreement(author, labelled)
        agree.to_csv(os.path.join(RESULTS_DIR, "label_agreement.csv"), index=False)
        print(f"\nAgreement of the first labels with the author's labels ({len(author)} blocks, author = reference):")
        print(agree.to_string(index=False))
        out_a, n_a = score_extractors(author, blocks)
        out_a.to_csv(os.path.join(RESULTS_DIR, "extraction_eval_author.csv"), index=False)
        print(f"\nExtractors scored against the author's labels ({n_a} blocks):")
        print(out_a[out_a["category"] == "all"].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-sheet", action="store_true")
    ap.add_argument("--make-author-sheet", action="store_true", help="empty copy of the 60 blocks for a second labelling")
    a = ap.parse_args()
    make_sheet() if a.make_sheet else (make_author_sheet() if a.make_author_sheet else evaluate())
