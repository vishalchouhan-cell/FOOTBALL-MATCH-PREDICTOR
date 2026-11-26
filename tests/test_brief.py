"""The match brief's fact check (src/match_brief.py check()): wrong briefs are refused, correct
ones and the template brief are accepted, and a saved LLM brief is checked again before it is shown.

check() is called directly with hand-written briefs, so Ollama is never called. The facts are the
module's own EXAMPLE: Northbridge 48%, draw 26%, Eastport 26% (favourite Northbridge); long-run
strength and Eastport's form favour Northbridge, the goals model Eastport; Eastport miss Kowalski and
Adeyemi, Ruiz is doubtful; the team news raised Northbridge's win chance from 45% to 48%.
"""
import copy
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import requests

import helpers  # noqa: F401  (puts src/ on the path)
import app_service as S
import match_brief as B

F = B.EXAMPLE
S1 = "The model favours Northbridge: Northbridge win 48%, draw 26%, Eastport win 26%."
S2 = ("Long-run team strength and Eastport's recent form both favour Northbridge, while the goals model "
      "favours Eastport.")
S3 = ("Eastport are missing Kowalski and Adeyemi, and Ruiz is doubtful for Eastport, so the team news raised "
      "Northbridge's win chance from 45% to 48%.")

# wrong brief -> a problem check() must report for it
WRONG = {
    # found in the code review: each of these passed the check before
    "both statuses swapped": (f"{S1} {S2} Eastport are missing Ruiz and Kowalski is doubtful for Eastport.",
                              "Ruiz is doubtful, not missing"),
    "player on the wrong team": (f"{S1} {S2} Kowalski is missing for Northbridge.",
                                 "Kowalski plays for Eastport, not Northbridge"),
    "bookmakers (the facts have no odds)": (f"{S1} The bookmakers favour Eastport. {S3}", "bookmakers"),
    "reason direction, 'gives the edge to'": (f"{S1} The goals model gives the edge to Northbridge. {S3}",
                                              "the goals model favours Eastport, not Northbridge"),
    "reason direction, 'in X's favour'": (f"{S1} The goals model is in Northbridge's favour. {S3}",
                                          "the goals model favours Eastport, not Northbridge"),
    "numbers without %": ("The model favours Northbridge: Northbridge win 26, draw 26, Eastport win 48. " + S2,
                          "not written as a percentage"),
    "team news 'lowers' the favoured side": (f"{S1} {S2} Eastport are missing Kowalski and Adeyemi, so the team news "
                                             "lowers Northbridge's chances.",
                                             "the team news favours Northbridge, not Eastport"),
    "team news 'helps' the wrong side": (f"{S1} {S2} Eastport are missing Kowalski and Adeyemi; the team news helps "
                                         "Eastport.", "the team news favours Northbridge, not Eastport"),
    "number in words (a run)": (f"{S1} {S2} Northbridge are unbeaten in five games.", "'five'"),
    "number in words (a count)": (f"{S1} {S2} Eastport are missing three regular starters.", "'three'"),
    "doubtful player 'will not play'": (f"{S1} {S2} Ruiz will not play for Eastport.", "Ruiz is doubtful, not missing"),
    "doubtful player 'is sidelined'": (f"{S1} {S2} Ruiz is sidelined for Eastport.", "Ruiz is doubtful, not missing"),
    # more of the same kinds
    "doubtful player first in a list": (f"{S1} {S2} Ruiz, Kowalski and Adeyemi are missing for Eastport.",
                                        "Ruiz is doubtful, not missing"),
    "doubtful player last in a list": (f"{S1} {S2} Eastport are missing Kowalski, Adeyemi and Ruiz.",
                                       "Ruiz is doubtful, not missing"),
    "statuses swapped, comma splice": (f"{S1} {S2} Eastport are missing Ruiz, Kowalski is doubtful.",
                                       "Kowalski is missing, not doubtful"),
    "missing player called doubtful": (f"{S1} {S2} Kowalski is doubtful for Eastport.",
                                       "Kowalski is missing, not doubtful"),
    "missing player 'returns'": (f"{S1} {S2} Kowalski returns for Eastport.", "Kowalski is missing, not available"),
    "wrong team as the subject": (f"{S1} {S2} Northbridge will be without Kowalski.",
                                  "Kowalski plays for Eastport, not Northbridge"),
    "wrong team, possessive": (f"{S1} {S2} Northbridge's Kowalski is out.", "Kowalski plays for Eastport, not Northbridge"),
    "wrong team, 'For X,'": (f"{S1} {S2} For Northbridge, Kowalski is missing.",
                             "Kowalski plays for Eastport, not Northbridge"),
    "team with absences said to have none": (f"{S1} {S2} Eastport have no regular starters missing.",
                                             "Eastport are missing Kowalski and Adeyemi"),
    "reason direction, passive": (f"{S1} Eastport are favoured by long-run team strength. {S3}",
                                  "long-run team strength favours Northbridge, not Eastport"),
    "reason direction, negated": (f"{S1} The goals model does not favour Eastport. {S3}",
                                  "the goals model favours Eastport, not Northbridge"),
    "team news direction, no reason named": (f"{S1} {S2} Eastport are missing Kowalski and Adeyemi, which lowers "
                                             "Northbridge's chances.", "the team news favours Northbridge, not Eastport"),
    "model favours the other team later on": (f"{S1} {S2} Overall, the model gives the edge to Eastport.",
                                              "the model favours Northbridge, not Eastport"),
    "the other team called favourites": (f"Eastport are the favourites: Northbridge win 48%, draw 26%, Eastport "
                                         f"win 26%. {S2}", "the model favours Northbridge, not Eastport"),
    "wrong 'from' number of the news effect": (f"{S1} {S2} The team news raised Northbridge's win chance from 26 to "
                                               "48%.", "26% is not Northbridge's forecast"),
}

RIGHT = {
    "the prompt's example note": B.EXAMPLE_NOTE,
    "the template": B.template_brief(F),
    # rejected before only because the other team was named first / the news was not a top-3 reason
    "other team named first": ("Eastport visit Northbridge, and the model favours Northbridge: Northbridge win 48%, "
                               "draw 26%, Eastport win 26%. " + S2),
    "team news favours the side it moved towards": (f"{S1} {S2} The team news favours Northbridge, raising "
                                                    "Northbridge's win chance from 45% to 48%."),
    "new subject after 'and'": f"{S1} {S2} Eastport are missing Kowalski and Adeyemi and Ruiz is doubtful.",
    "list, then a new subject with 'is'": f"{S1} {S2} Eastport will be without Kowalski, Adeyemi and Ruiz is doubtful.",
    "players named first": f"{S1} {S2} Kowalski and Adeyemi are out for Eastport, and Ruiz is a doubt.",
    "'with A out and B doubtful'": (f"{S1} {S2} With Kowalski and Adeyemi out and Ruiz doubtful for Eastport, the team "
                                    "news raised Northbridge's win chance from 45% to 48%."),
    "comma splice": f"{S1} {S2} Eastport are missing Kowalski, Ruiz is doubtful.",
    "'For X,' label": f"{S1} {S2} For Eastport, Kowalski and Adeyemi are out and Ruiz is doubtful.",
    "doubtful player 'could be available'": (f"{S1} {S2} Eastport are missing Kowalski and Adeyemi, while Ruiz could "
                                             "be available."),
    "passive and 'points to'": (f"{S1} Northbridge are favoured by long-run team strength and Eastport's recent form, "
                                f"while the goals model points to Eastport. {S3}"),
    "'gives X the edge'": f"{S1} Long-run team strength gives Northbridge the edge, but the goals model favours Eastport. {S3}",
    "'from 45 to 48%' and 'per cent'": ("The model favours Northbridge: Northbridge win 48 per cent, draw 26 per cent, "
                                        f"Eastport win 26 per cent. {S2} Eastport are missing Kowalski and Adeyemi, so "
                                        "the team news raised Northbridge's win chance from 45 to 48%."),
    "absences 'help' the right side": f"{S1} {S2} Eastport are missing Kowalski and Adeyemi, which helps Northbridge.",
}


def level_facts():
    f = copy.deepcopy(F)
    f.update(model={"home": 37, "draw": 26, "away": 37}, favourite=None)
    f["news"]["effect"] = None
    return f


class WrongBriefsAreRefused(unittest.TestCase):
    def test_each_wrong_brief_gets_the_right_problem(self):
        for name, (text, problem) in WRONG.items():
            with self.subTest(name):
                problems = B.check(text, F)
                self.assertTrue(any(problem in p for p in problems), f"{problem!r} not in {problems}")

    def test_no_favourite_may_be_claimed_when_the_teams_are_level(self):
        f = level_facts()
        for text in ("The model favours Eastport: Northbridge win 37%, draw 26%, Eastport win 37%. " + S2,
                     "Eastport are slight favourites: Northbridge win 37%, draw 26%, Eastport win 37%. " + S2):
            with self.subTest(text):
                self.assertIn("the model sees the two teams as level, it does not favour Eastport", B.check(text, f))


class CorrectBriefsAreAccepted(unittest.TestCase):
    def test_correct_briefs_pass(self):
        for name, text in RIGHT.items():
            with self.subTest(name):
                self.assertEqual(B.check(text, F), [])

    def test_level_teams(self):
        f = level_facts()
        for text in (B.template_brief(f),
                     "The model favours neither Northbridge nor Eastport: Northbridge win 37%, draw 26%, Eastport win 37%."):
            with self.subTest(text):
                self.assertEqual(B.check(text, f), [])

    def test_template_on_awkward_facts(self):
        away = copy.deepcopy(F)                      # favourite away, news effect for the away side
        away.update(home="Nott'm Forest", away="Wolves", model={"home": 30, "draw": 25, "away": 45}, favourite="away")
        away["reasons"] = [{"source": "elo", "text": "long-run team strength (Elo ratings)", "favours": "Wolves"},
                           {"source": "form_home", "text": "Nott'm Forest's recent form", "favours": "Wolves"},
                           {"source": "news", "text": "the team news (missing players)", "favours": "Wolves"}]
        away["news"] = {"home": {"missing": ["O'Brien", "Gibbs-White", "J Gomes"], "doubtful": ["Ødegaard"]},
                        "away": {"missing": [], "doubtful": ["Silva"]},
                        "effect": {"side": "away", "before": 43, "after": 45}}
        same_name = copy.deepcopy(F)                 # one surname doubtful for both teams (two Silvas)
        same_name["news"] = {"home": {"missing": [], "doubtful": ["Gvardiol", "Silva"]},
                             "away": {"missing": [], "doubtful": ["Silva"]}, "effect": None}
        no_news = copy.deepcopy(F)                   # an upcoming match before the team news is out
        no_news["news"] = None
        for name, f in (("away", away), ("same name", same_name), ("no news", no_news), ("level", level_facts())):
            with self.subTest(name):
                self.assertEqual(B.check(B.template_brief(f), f), [])
        self.assertEqual(B.check(f"{S1} {S2} Silva is doubtful for Northbridge, and Silva is doubtful for Eastport.",
                                 same_name), [])


class TemplateForEveryMatch(unittest.TestCase):
    def test_template_passes_for_every_past_and_upcoming_match(self):
        # the app's fallback brief must always pass, so the app never shows an unchecked brief
        try:
            app = S.AppData()
        except (OSError, KeyError) as e:              # result files not on this computer
            self.skipTest(f"app data not available: {e}")
        facts = [S.brief_facts(app.match_detail(r["id"])) for r in app.match_list()]
        facts += [S.brief_facts(m) for m in app.upcoming().get("matches", [])]
        bad = [(f["home"], f["away"], B.check(B.template_brief(f), f)) for f in facts]
        self.assertEqual([b for b in bad if b[2]], [])
        self.assertGreater(len(facts), 0)


class SavedBriefsAreCheckedAgain(unittest.TestCase):
    """A brief saved by an earlier, laxer check must not be shown once the check refuses it."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for p in (mock.patch.object(B, "CACHE", os.path.join(self.tmp, "match_briefs.jsonl")),
                  mock.patch.object(B, "brief_model", return_value="qwen2.5:7b"),
                  mock.patch.object(B, "_ask", side_effect=requests.ConnectionError("no Ollama in the tests"))):
            p.start()
            self.addCleanup(p.stop)

    def save(self, text):
        rec = {"hash": B._key("m1", F, "qwen2.5:7b"), "key": "m1", "version": B.BRIEF_VERSION, "text": text,
               "source": "llm", "model": "qwen2.5:7b", "problems": []}
        with open(B.CACHE, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    def test_saved_brief_that_now_fails_is_replaced_by_the_template(self):
        self.save(WRONG["both statuses swapped"][0])
        brief = B.get_brief("m1", F)
        self.assertEqual((brief["source"], brief["text"]), ("template", B.template_brief(F)))

    def test_saved_brief_that_passes_is_shown(self):
        self.save(B.EXAMPLE_NOTE)
        brief = B.get_brief("m1", F)
        self.assertEqual((brief["source"], brief["text"]), ("llm", B.EXAMPLE_NOTE))
        B._ask.assert_not_called()


if __name__ == "__main__":
    unittest.main()
