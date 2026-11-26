"""The upcoming-round pipeline (src/live.py) on a synthetic league, with every download, article
and model replaced by a stub: no network, no Ollama, and nothing in data/ is written.

Checked: fixtures keep their own features whatever their order or how often a team appears; team
news only counts if the article was not changed after kickoff (the evaluation's rule); replays
never replace the app's upcoming round and say they are in-sample; a broken download never
replaces the saved results; unexpected errors do not send local details to the browser.
"""
import helpers

import contextlib
import io
import json
import os
import shutil
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

import live as L
from explain_model import FEATURES, FinalModel
from match_table import ELO_COLS, FORM_COLS, form_features
from ratings import dixon_coles_features, elo_features

FIX = ["Date", "HomeTeam", "AwayTeam"]


def round_days(m, season):
    return [pd.Timestamp(d) for d in sorted(m.loc[m["Season"] == season, "Date"].unique())]


def evaluation_features(m, idx):
    """The evaluation's pre-match features (match_table.py) for the matches in idx."""
    return pd.concat([form_features(m), elo_features(m), dixon_coles_features(m, target_index=idx)],
                     axis=1).loc[idx]


class FixtureFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = helpers.synthetic_matches()
        days = round_days(cls.m, 2023)
        cls.day, cls.next_day = days[9], days[10]
        cls.played = cls.m[cls.m["Date"] < cls.day]
        cls.r1 = cls.m[cls.m["Date"] == cls.day]
        cls.r2 = cls.m[cls.m["Date"] == cls.next_day]
        cls.ev = evaluation_features(cls.m, cls.r1.index)

    def test_a_match_day_equals_the_evaluation_in_any_order(self):
        shuffled = self.r1[FIX].sample(frac=1, random_state=3)
        got = L.fixture_features(self.played, shuffled)
        self.assertEqual(list(zip(got["HomeTeam"], got["AwayTeam"])),
                         list(zip(shuffled["HomeTeam"], shuffled["AwayTeam"])))
        self.assertTrue(helpers.same_values(got[FEATURES], self.ev.loc[shuffled.index, FEATURES]))

    def test_rows_follow_the_input_order_not_the_dates(self):
        # the article lists Sunday's match before Saturday's (6 of the stored articles do this)
        sunday, saturday = self.r1.index[0], self.r1.index[1]
        fx = pd.DataFrame([{**self.r1.loc[sunday, FIX], "Date": self.day + pd.Timedelta(days=1)},
                           {**self.r1.loc[saturday, FIX]}])
        got = L.fixture_features(self.played, fx)
        self.assertEqual(list(got["HomeTeam"]), list(fx["HomeTeam"]))
        self.assertEqual(list(got["Date"]), list(fx["Date"]))
        # neither team plays in between, so each row has the evaluation's features of its own match
        self.assertTrue(helpers.same_values(got[FEATURES], self.ev.loc[[sunday, saturday], FEATURES]))

    def test_a_team_twice_gets_features_from_the_played_matches(self):
        # two rounds at once (fixtures.csv): every team appears twice
        both = pd.concat([self.r1[FIX], self.r2[FIX]])
        got = L.fixture_features(self.played, both)
        self.assertFalse(got[FEATURES].isna().any().any())
        # first round: exactly the evaluation's features
        n = len(self.r1)
        self.assertTrue(helpers.same_values(got.iloc[:n][FEATURES], self.ev[FEATURES]))
        # second round: the same form and Elo as when it is forecast on its own (no phantom first round)
        alone = L.fixture_features(self.played, self.r2[FIX])
        self.assertTrue(helpers.same_values(got.iloc[n:][FORM_COLS + ELO_COLS], alone[FORM_COLS + ELO_COLS]))

    def test_team_batches(self):
        d = pd.Timestamp("2023-10-14")
        fx = pd.DataFrame({"Date": [d, d + pd.Timedelta(days=4), d + pd.Timedelta(days=7)],
                           "HomeTeam": ["Arsenal", "Arsenal", "Chelsea"],
                           "AwayTeam": ["Burnley", "Chelsea", "Leeds"]})
        self.assertEqual(L.team_batches(fx), [[0, 2], [1]])
        self.assertEqual(L.team_batches(self.r1[FIX].reset_index(drop=True)), [list(range(len(self.r1)))])


class NewsTiming(unittest.TestCase):
    """match_news.py's rule: first published AND last modified before kickoff."""

    def setUp(self):
        self.kick = pd.Timestamp("2026-04-11 14:00", tz="UTC")
        self.now = pd.Timestamp("2026-04-11 09:00", tz="UTC")

    def art(self, published, changed):
        return {"first_published": pd.Timestamp(published, tz="UTC"),
                "last_modified": pd.Timestamp(changed, tz="UTC") if changed else pd.NaT}

    def test_changed_before_kickoff_is_used(self):
        self.assertIsNone(L.news_problem(self.art("2026-04-10 17:57", "2026-04-11 08:00"), self.kick, self.now, True))

    def test_changed_after_kickoff_is_not_used(self):
        why = L.news_problem(self.art("2026-04-10 17:57", "2026-04-11 14:11"), self.kick, self.now, True)
        self.assertIn("last changed after kickoff", why)
        why = L.news_problem(self.art("2026-04-11 15:00", "2026-04-11 15:00"), self.kick, self.now, False)
        self.assertIn("published after kickoff", why)

    def test_unknown_change_time(self):
        art = self.art("2026-04-10 17:57", None)
        self.assertIsNone(L.news_problem(art, self.kick, self.now, replay=False))   # downloaded just now
        self.assertIsNotNone(L.news_problem(art, self.kick, self.now, replay=True))  # stored text: unknown


def fake_model(seasons):
    n = len(FEATURES)
    coef = np.zeros((3, n))
    coef[0, FEATURES.index("elo_diff")], coef[2, FEATURES.index("elo_diff")] = 0.004, -0.004
    return FinalModel({"features": FEATURES, "scaler_mean": [0.0] * n, "scaler_scale": [1.0] * n,
                       "coef": coef.tolist(), "intercept": [0.3, 0.0, -0.1], "seasons": list(seasons),
                       "news": {"effect_per_unit": 0.3}})


def fake_scores(blocks, fpl, source="x"):
    """Absence Impact Score = number of injured players (no FPL data needed)."""
    rows = []
    for _, b in blocks.iterrows():
        n = len(json.loads(b[f"{source}_injured"]))
        rows.append({"match_id": b["match_id"], "side": b["side"], "ais_minutes": float(n), "n_key_out": n,
                     "absent_detail": "", "names_matched": 0, "names_total": n})
    return pd.DataFrame(rows)


def section(home, away, day, time_txt, injured):
    """One match in the Guardian's predicted line-ups template."""
    return (f"{home.upper()} v {away.upper()} {day} {time_txt} Venue Ground "
            f"{home} Subs from Aa, Bb Doubtful None Injured {injured} Suspended None Unavailable None "
            f"Discipline Y10 R0 Form WWDLW Leading scorer Smith 4 "
            f"{away} Subs from Cc, Dd Doubtful None Injured None Suspended None Unavailable None "
            f"Discipline Y8 R0 Form LDWLW Leading scorer Jones 3 ")


class BuildReplay(unittest.TestCase):
    """build() in replay mode on the synthetic league. The stored article lists Wednesday's match
    before Tuesday's and was edited after Tuesday's kickoff but before Wednesday's."""

    @classmethod
    def setUpClass(cls):
        cls.m = helpers.synthetic_matches()
        cls.day = round_days(cls.m, 2023)[9]                     # a Tuesday
        rnd = cls.m[cls.m["Date"] == cls.day]
        cls.ev = evaluation_features(cls.m, rnd.index)
        cls.early, cls.late = rnd.index[0], rnd.index[1]
        published = cls.day - pd.Timedelta(days=2) + pd.Timedelta(hours=10)        # Sunday morning
        published = published.tz_localize("UTC")
        tue, wed = cls.day.day_name(), (cls.day + pd.Timedelta(days=1)).day_name()
        kick_tue = L.kickoff_from(published, tue, " 7.45pm")
        kick_wed = L.kickoff_from(published, wed, " 8pm")
        changed = kick_tue + pd.Timedelta(hours=1)
        assert changed < kick_wed
        e, la = rnd.loc[cls.early], rnd.loc[cls.late]
        body = (section(la["HomeTeam"], la["AwayTeam"], wed, "8pm", "Smith (knee, unknown)") + "*** "
                + section(e["HomeTeam"], e["AwayTeam"], tue, "7.45pm", "None"))
        cls.art = pd.Series({"title": "Premier League team news: predicted line-ups", "id": "football/test",
                             "body": body, "first_published": published, "last_modified": changed})
        cls.as_of = f"{cls.day - pd.Timedelta(days=1):%Y-%m-%d}"   # the Monday

    def run_build(self, seasons):
        model = fake_model(seasons)
        with mock.patch.object(L, "load_matches", return_value=self.m.copy()), \
                mock.patch.object(L, "latest_article", return_value=self.art), \
                mock.patch.object(L, "FinalModel", SimpleNamespace(load=lambda: model)), \
                mock.patch.object(L.AI, "load_fpl", return_value=pd.DataFrame({"team": pd.Series(dtype=object)})), \
                mock.patch.object(L.AI, "score_blocks", side_effect=fake_scores), \
                contextlib.redirect_stdout(io.StringIO()):
            out, feats, fixtures = L.build(self.as_of, use_llm=False)
        return model, out, feats, fixtures

    def test_article_order_and_kickoff_rule(self):
        model, out, feats, fixtures = self.run_build((2020, 2023))
        order = [self.late, self.early]                          # the article's order
        self.assertEqual([(f["HomeTeam"], f["AwayTeam"]) for f in fixtures],
                         [tuple(self.m.loc[i, ["HomeTeam", "AwayTeam"]]) for i in order])
        # each fixture is forecast from its own features
        self.assertTrue(helpers.same_values(feats[FEATURES], self.ev.loc[order, FEATURES]))
        for m, i in zip(out["matches"], order):
            expected = model.predict(self.ev.loc[i, FEATURES].to_numpy(float))[0]
            got = [m["forecast"]["without_news"][o] for o in ("home", "draw", "away")]
            self.assertTrue(np.allclose(got, expected, rtol=0, atol=1e-9))
        wed, tue = out["matches"]
        # Wednesday: the article was last changed before kickoff, so its team news counts
        self.assertIsNotNone(wed["news"])
        self.assertIn("with_news", wed["forecast"])
        self.assertEqual([p["name"] for p in wed["news"]["home"]["players"]], ["Smith"])
        self.assertIsNone(wed["news_unused"])
        # Tuesday: changed after kickoff, so the forecast does not use it, and says why
        self.assertIsNone(tue["news"])
        self.assertNotIn("with_news", tue["forecast"])
        self.assertIn("after kickoff", tue["news_unused"])
        self.assertIn(tue["news_unused"], tue["note"])
        self.assertTrue(any(w.startswith(f"{tue['home']} v {tue['away']}: Team news not used")
                            for w in out["warnings"]))

    def test_replay_of_a_training_season_is_in_sample(self):
        _, out, _, _ = self.run_build((2020, 2023))
        self.assertTrue(out["in_sample"])
        self.assertTrue(all(m["in_sample"] and "In-sample" in m["note"] for m in out["matches"]))
        self.assertTrue(any(w.startswith("In-sample") for w in out["warnings"]))
        _, out, _, _ = self.run_build((2020, 2022))                # model trained before this season
        self.assertFalse(out["in_sample"])
        self.assertFalse(any(m["in_sample"] for m in out["matches"]))
        self.assertFalse(any(w.startswith("In-sample") for w in out["warnings"]))


class Refresh(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.upcoming = os.path.join(self.tmp, "upcoming.json")
        self.replay = os.path.join(self.tmp, "replay.json")
        self.log = os.path.join(self.tmp, "logs", "live_log.txt")
        paths = mock.patch.multiple(L, OUT_PATH=self.upcoming, REPLAY_PATH=self.replay, LOG_PATH=self.log)
        paths.start()
        self.addCleanup(paths.stop)

    def test_a_replay_never_replaces_the_upcoming_round(self):
        ok = {"status": "ok", "matches": [], "warnings": []}
        with mock.patch.object(L, "build", return_value=(ok, None, None)):
            L.refresh("2026-02-21", False)
            self.assertTrue(os.path.exists(self.replay))
            self.assertFalse(os.path.exists(self.upcoming))
            L.refresh(None, False)
            self.assertTrue(os.path.exists(self.upcoming))

    def test_unexpected_errors_keep_local_details_in_the_log(self):
        secret = r"C:\Users\someone\private\results.csv"
        with mock.patch.object(L, "build", side_effect=RuntimeError(f"cannot open {secret}")):
            out = L.refresh(None, False)
        self.assertEqual(out["status"], "error")
        self.assertNotIn(secret, out["message"])
        self.assertIn("RuntimeError", out["message"])
        with open(self.upcoming, encoding="utf-8") as f:
            self.assertNotIn("someone", f.read())
        with open(self.log, encoding="utf-8") as f:
            log = f.read()
        self.assertIn("Traceback", log)
        self.assertIn(secret, log)

    def test_messages_written_for_users_are_kept(self):
        msg = "No 'predicted line-ups' article in the last week"
        with mock.patch.object(L, "build", side_effect=L.LiveError(msg)):
            self.assertEqual(L.refresh(None, False)["message"], msg)


class FakeResponse:
    def __init__(self, content, status_code=200):
        self.content, self.status_code = content, status_code

    def raise_for_status(self):
        pass


def results_csv(*rows):
    lines = ["Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR"]
    lines += [f"{L.LEAGUE_CODE},{d},15:00,{h},{a},{hg},{ag},{r}" for d, h, a, hg, ag, r in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")


ONE = results_csv(("15/08/2026", "Arsenal", "Chelsea", 2, 1, "H"))
TWO = results_csv(("15/08/2026", "Arsenal", "Chelsea", 2, 1, "H"), ("16/08/2026", "Leeds", "Wolves", 0, 0, "D"))


class DownloadResults(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.own = os.path.join(self.tmp, f"{L.LEAGUE_CODE}_2026.csv")    # saved by the script
        self.manual = os.path.join(self.tmp, f"{L.LEAGUE_CODE}.csv")      # a browser download
        live_dir = mock.patch.object(L, "LIVE_DIR", self.tmp)
        live_dir.start()
        self.addCleanup(live_dir.stop)

    def write(self, path, content, age_days):
        with open(path, "wb") as f:
            f.write(content)
        t = time.time() - age_days * 86400
        os.utime(path, (t, t))

    def download(self, **fd_get):
        logs = []
        with mock.patch.object(L, "fd_get", **fd_get), contextlib.redirect_stdout(io.StringIO()):
            return L.download_results(2026, logs), logs

    def test_an_error_page_never_replaces_the_saved_file(self):
        self.write(self.own, TWO, age_days=1)
        page = b"<!DOCTYPE html><html><body>Service unavailable, please retry</body></html>"
        df, logs = self.download(return_value=FakeResponse(page))
        with open(self.own, "rb") as f:
            self.assertEqual(f.read(), TWO)
        self.assertEqual(len(df), 2)
        self.assertTrue(any(m.startswith("Download failed") for m in logs))
        self.assertFalse(os.path.exists(self.own + ".tmp"))

    def test_a_good_download_is_saved(self):
        self.write(self.own, ONE, age_days=1)
        df, _ = self.download(return_value=FakeResponse(TWO))
        self.assertEqual(len(df), 2)
        with open(self.own, "rb") as f:
            self.assertEqual(f.read(), TWO)
        self.assertEqual(os.listdir(self.tmp), [os.path.basename(self.own)])

    def test_the_newest_saved_copy_is_used(self):
        blocked = {"side_effect": L.LiveError("network blocked")}
        self.write(self.manual, ONE, age_days=3)
        self.write(self.own, TWO, age_days=0)
        self.assertEqual(len(self.download(**blocked)[0]), 2)
        self.write(self.manual, ONE, age_days=-0.01)             # a newer browser download
        self.assertEqual(len(self.download(**blocked)[0]), 1)

    def test_a_saved_file_of_another_season_is_not_used(self):
        self.write(self.manual, results_csv(("16/08/2025", "Arsenal", "Chelsea", 1, 0, "H")), age_days=0)
        with self.assertRaises(L.LiveError):
            self.download(side_effect=L.LiveError("network blocked"))


if __name__ == "__main__":
    unittest.main()
