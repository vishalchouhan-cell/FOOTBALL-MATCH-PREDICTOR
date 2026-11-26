"""Team news: the rule-based parser, kickoff times, the LLM answer cleaner (hallucination guard),
matching Guardian names to Fantasy Premier League players, and the Absence Impact Score."""
import json
import unittest

import numpy as np
import pandas as pd

import helpers  # noqa: F401  (puts src/ on the path)
import absence_impact as AI
import extraction_eval as EE
import llm_extract as LX
import match_news as MN

SECTION = ("ARSENAL v BOURNEMOUTH Saturday 12.30pm Venue Emirates Stadium Referee X "
           "Arsenal Subs from Raya, Kiwior Doubtful None Injured Timber (knee, unknown) Suspended None "
           "Form WWLWWW Leading scorer Saka 15 "
           "Bournemouth Subs from Neto, Kelly Doubtful Smith (knock) Injured Tavernier (hamstring, 11 May), "
           "Scott (knee, Oct) Unavailable Semenyo (Afcon) Suspended None Form LLDW Leading scorer Solanke 7")


def names(players):
    return [p["name"] for p in players]


class RuleParser(unittest.TestCase):
    def test_split_players(self):
        self.assertEqual(names(MN.split_players("Fredericks (calf, 13 Aug), Rothwell (hamstring, 27 Aug)")),
                         ["Fredericks", "Rothwell"])
        self.assertEqual(MN.split_players("Fredericks (calf, 13 Aug)")[0]["detail"], "calf, 13 Aug")
        self.assertEqual(MN.split_players("None"), [])
        self.assertEqual(MN.split_players(""), [])

    def test_split_players_handles_source_quirks(self):
        # a missing comma after a closing bracket, semicolons, initials
        self.assertEqual(names(MN.split_players("Bettinelli (knock, unknown) Broja (knee, unknown)")),
                         ["Bettinelli", "Broja"])
        self.assertEqual(names(MN.split_players("Doucouré (knock); Édouard (knock)")), ["Doucouré", "Édouard"])
        self.assertEqual(names(MN.split_players("W Fofana (hamstring)")), ["W Fofana"])

    def test_section_is_split_into_team_blocks(self):
        header = MN.HEADER.match(SECTION)
        self.assertEqual((MN.canonical(header["home"]), MN.canonical(header["away"])), ("Arsenal", "Bournemouth"))
        home, away = MN.split_section(SECTION, "Arsenal", "Bournemouth")
        self.assertTrue(home.startswith("Subs from Raya") and home.endswith("Saka 15"))
        self.assertTrue(away.startswith("Bournemouth Subs from"))
        h, a = MN.parse_fields(home), MN.parse_fields(away)
        self.assertEqual(names(h["Injured"]), ["Timber"])
        self.assertEqual(h["Doubtful"] + h["Suspended"] + h["Unavailable"], [])
        self.assertEqual(names(a["Injured"]), ["Tavernier", "Scott"])
        self.assertEqual(names(a["Doubtful"]), ["Smith"])
        self.assertEqual(names(a["Unavailable"]), ["Semenyo"])

    def test_articles_without_separators_are_cut_at_each_header(self):
        second = SECTION.replace("ARSENAL", "CHELSEA").replace("Arsenal", "Chelsea")
        sections = MN.match_sections("Intro paragraph. " + SECTION + " " + second)
        self.assertEqual(len(sections), 2)
        self.assertTrue(sections[1].startswith("CHELSEA v BOURNEMOUTH"))

    def test_team_names(self):
        self.assertEqual(MN.canonical("Man Utd"), "Man United")
        self.assertEqual(MN.canonical("Nott’m Forest"), "Nott'm Forest")
        self.assertIsNone(MN.canonical("Real Madrid"))


class KickoffTimes(unittest.TestCase):
    def test_uk_local_time_is_converted_to_utc(self):
        m = pd.DataFrame({"Date": pd.to_datetime(["2024-08-17", "2024-12-14", "2024-12-14"]),
                          "Time": ["15:00", "20:00", None]})
        k = MN.kickoff_utc(m)
        self.assertEqual(str(k.iloc[0]), "2024-08-17 14:00:00+00:00")   # summer time: UTC+1
        self.assertEqual(str(k.iloc[1]), "2024-12-14 20:00:00+00:00")   # winter: UTC
        self.assertEqual(str(k.iloc[2]), "2024-12-14 15:00:00+00:00")   # missing time -> 3pm


class LLMAnswerCleaner(unittest.TestCase):
    def test_hallucinated_and_field_words_are_dropped(self):
        raw = json.dumps({"injured": [{"name": "Tembo", "detail": "knee"}, {"name": "Haaland"}],
                          "doubtful": [{"name": "Varga (hamstring)"}],
                          "suspended": [{"name": "Form"}],
                          "unavailable": [{"name": "None"}]})
        out, dropped = LX.clean(raw, LX.EXAMPLE_TEXT)
        self.assertEqual(names(out["injured"]), ["Tembo"])           # Haaland is not in the text
        self.assertEqual(out["doubtful"], [{"name": "Varga", "detail": "hamstring"}])  # detail split off
        self.assertEqual(out["suspended"], [])                        # a field word, not a player
        self.assertEqual(out["unavailable"], [])                      # "None" is an empty list
        self.assertEqual(dropped, 2)

    def test_invalid_json_is_reported_not_guessed(self):
        self.assertEqual(LX.clean("not json {", LX.EXAMPLE_TEXT), (None, 0))

    def test_name_must_appear_as_whole_words(self):
        text_tokens = LX.tokens("Injured Okonkwo-Bale (ankle)")
        self.assertTrue(LX.appears_in(LX.tokens("Okonkwo-Bale"), text_tokens))
        self.assertFalse(LX.appears_in(LX.tokens("Bal"), text_tokens))


def fpl_rows():
    """A tiny Fantasy Premier League table: one team, four fixtures a week apart."""
    players = [  # code, first, second, web
        (1, "Bukayo", "Saka", "Saka"),
        (2, "Ashley", "Fletcher", "A.Fletcher"),
        (3, "Jordan", "Fletcher", "J.Fletcher"),
        (4, "Bruno", "Guimarães Rodrigues Moura", "Bruno G."),
        (5, "Douglas Luiz", "Soares de Paulo", "Douglas Luiz"),
    ]
    minutes = {1: [90, 90, 90, 90], 2: [0, 0, 0, 90], 3: [45, 45, 45, 45], 4: [90, 0, 90, 0], 5: [0, 0, 0, 0]}
    rows = []
    for f in range(4):
        for code, first, second, web in players:
            rows.append({"season": "2024-25", "code": code, "name": f"{first} {second}", "first_name": first,
                         "second_name": second, "web_name": web, "pos": "MID", "team": "Arsenal",
                         "fixture": f + 1, "kickoff": pd.Timestamp("2024-08-17", tz="UTC") + pd.Timedelta(days=7 * f),
                         "minutes": minutes[code][f], "attack": 0.5 if code == 1 else 0.1})
    return pd.DataFrame(rows)


class PlayerMatching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fpl = fpl_rows()
        cls.cands = AI.squad_candidates(fpl, "Arsenal", fpl)

    def test_names_as_the_guardian_writes_them(self):
        self.assertEqual(AI.match_player("Saka", self.cands), 1)
        self.assertEqual(AI.match_player("J Fletcher", self.cands), 3)     # initial + surname
        self.assertEqual(AI.match_player("Douglas Luiz", self.cands), 5)
        self.assertEqual(AI.match_player("Guimarães", self.cands), 4)      # accent, part of a long name

    def test_ambiguous_or_unknown_names_stay_unmatched(self):
        self.assertIsNone(AI.match_player("Fletcher", self.cands))         # two Fletchers: better none than wrong
        self.assertIsNone(AI.match_player("Nobody", self.cands))


class AbsenceImpactScore(unittest.TestCase):
    def setUp(self):
        self.fpl = fpl_rows()
        self.kick = pd.Timestamp("2024-09-06 14:00", tz="UTC")   # after fixtures 1-3, before fixture 4

    def test_only_matches_before_kickoff_are_used(self):
        imp, n = AI.importance_table(self.fpl, AI.team_fixtures(self.fpl), "Arsenal", self.kick, 10)
        imp = imp.set_index("code")
        self.assertEqual(n, 3)
        self.assertAlmostEqual(imp.loc[1, "minutes_share"], 1.0)
        self.assertAlmostEqual(imp.loc[2, "minutes_share"], 0.0)    # his 90 minutes come after kickoff
        self.assertAlmostEqual(imp.loc[3, "minutes_share"], 0.5)
        self.assertAlmostEqual(imp["attack_share"].sum(), 1.0)

    def test_score_with_doubtful_weight(self):
        block = pd.DataFrame([{
            "match_id": 1, "side": "home", "team": "Arsenal", "usable": True, "kickoff_utc": str(self.kick),
            "rules_injured": json.dumps([{"name": "Saka"}]), "rules_suspended": "[]", "rules_unavailable": "[]",
            "rules_doubtful": json.dumps([{"name": "J Fletcher"}])}])
        s = AI.score_blocks(block, self.fpl).iloc[0]
        expected = 1.0 * 1.0 + AI.STATUS_WEIGHT["doubtful"] * 0.5
        self.assertAlmostEqual(s["ais_minutes"], expected)
        self.assertEqual(s["n_key_out"], 1)                  # only Saka: confirmed out and a regular starter
        self.assertEqual((s["names_total"], s["names_matched"]), (2, 2))

    def test_score_ignores_data_from_the_match_day_on(self):
        block = pd.DataFrame([{
            "match_id": 1, "side": "home", "team": "Arsenal", "usable": True, "kickoff_utc": str(self.kick),
            "rules_injured": json.dumps([{"name": "A Fletcher"}]), "rules_suspended": "[]",
            "rules_unavailable": "[]", "rules_doubtful": "[]"}])
        before = AI.score_blocks(block, self.fpl).iloc[0]["ais_minutes"]
        self.assertEqual(before, 0.0)          # A Fletcher's only minutes come after kickoff
        changed = self.fpl.copy()
        changed.loc[changed["kickoff"] >= self.kick, "minutes"] = 0
        changed.loc[changed["kickoff"] >= self.kick, "attack"] = 5.0
        after = AI.score_blocks(block, changed).iloc[0][["ais_minutes", "ais_attack"]].to_numpy(dtype=float)
        self.assertTrue(np.allclose(after, AI.score_blocks(block, self.fpl).iloc[0][["ais_minutes", "ais_attack"]]
                                    .to_numpy(dtype=float)))


class ExtractionScores(unittest.TestCase):
    def test_precision_recall_f1(self):
        r = EE.prf([{"a", "b"}], [{"a", "c"}])
        self.assertEqual((r["precision"], r["recall"], r["f1"], r["true_names"]), (0.5, 0.5, 0.5, 2))
        self.assertEqual(EE.prf([set()], [set()])["f1"], 1.0)   # nothing to find, nothing found

    def test_a_copied_second_label_sheet_is_detected(self):
        first = pd.DataFrame({"match_id": [1, 2], "side": ["home", "away"], "injured": ["Saka", ""],
                              "doubtful": ["", "Rice"], "suspended": ["", ""], "unavailable": ["", ""],
                              "notes": ["source typo", ""]})
        self.assertTrue(EE.looks_copied(first.copy(), first))
        independent = first.assign(notes=["", "checked twice"])        # same labels, own notes
        self.assertFalse(EE.looks_copied(independent, first))
        disagree = first.assign(injured=["Saka; Odegaard", ""])
        self.assertFalse(EE.looks_copied(disagree, first))

    def test_label_cells_are_normalised(self):
        self.assertEqual(EE.names_from_label(" Saka; Gabriel Jesus ;"), {"saka", "gabrieljesus"})
        self.assertEqual(EE.names_from_label(np.nan), set())


if __name__ == "__main__":
    unittest.main()
