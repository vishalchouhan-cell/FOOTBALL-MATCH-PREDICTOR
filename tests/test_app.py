"""The web app (api/app.py, src/app_service.py) on the project's own result files, read only:
it must run on a fresh clone, where the Guardian article text (team_news_blocks.csv) is absent;
only an unknown match is a 404, an internal error is not; and only the page can start a refresh.

Nothing is downloaded and Ollama is never called: briefs are asked for with llm=false (the Ollama
calls are replaced by failures), the brief cache and the upcoming round point to a temporary
folder, and live.refresh is replaced by a stub. The HTTP tests need httpx for FastAPI's TestClient
(it comes with jupyter, not with requirements.txt) and are skipped without it.
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
import warnings
from unittest import mock
from urllib.parse import urlencode

import pandas as pd

import helpers  # puts src/ on the path
import app_service as S
import match_brief as B
import match_news as MN

if helpers.ROOT not in sys.path:          # api/ sits next to src/
    sys.path.insert(0, helpers.ROOT)
from api import app as A  # noqa: E402

try:
    with warnings.catch_warnings():       # starlette asks for httpx2 instead of httpx
        warnings.simplefilter("ignore")
        from fastapi.testclient import TestClient
except (ImportError, RuntimeError):       # starlette raises RuntimeError when httpx is missing
    TestClient = None

PAGE = {"X-Requested-With": "football-app"}     # the header the web page sends with a refresh
UPCOMING_BRIEF = "/api/upcoming/Leeds-Spurs-20261121/brief?llm=false"


def fresh_clone_data(missing):
    """AppData as on a fresh clone: team_news_blocks.csv is missing, the metadata file is there."""
    with mock.patch.object(S, "BLOCKS_PATH", missing):
        return S.AppData()


class BlocksFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.missing = os.path.join(cls.tmp, "missing.csv")
        cls.local = S.AppData()                      # whatever this computer has
        cls.meta = fresh_clone_data(cls.missing)
        with mock.patch.multiple(S, BLOCKS_PATH=cls.missing, BLOCKS_META_PATH=cls.missing):
            cls.none = S.AppData()                   # neither file
        cls.mid = int(cls.local.pred.index[0])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_metadata_file_covers_every_match_without_the_article_text(self):
        meta = pd.read_csv(MN.BLOCKS_META_PATH)
        self.assertNotIn("block_text", meta.columns)
        needed = {"match_id", "side", "article_id", "first_published", "hours_before_kickoff"}
        self.assertLessEqual(needed | {f"rules_{s}" for s in S.STATUS_ORDER}, set(meta.columns))
        pairs = pd.MultiIndex.from_product([self.local.pred.index, ["home", "away"]])
        self.assertEqual(len(pairs.difference(meta.set_index(["match_id", "side"]).index)), 0)

    @unittest.skipUnless(os.path.exists(MN.BLOCKS_PATH), "the full blocks file is not on this computer")
    def test_metadata_file_is_the_full_file_without_the_text(self):
        # if this fails, run python src/match_news.py, which writes both files
        full = pd.read_csv(MN.BLOCKS_PATH).drop(columns="block_text")
        pd.testing.assert_frame_equal(pd.read_csv(MN.BLOCKS_META_PATH), full)

    def test_fresh_clone_shows_the_same_match(self):
        self.assertNotIn("block_text", self.meta.blocks.columns)
        m = self.meta.match_detail(self.mid)
        self.assertEqual(m, self.local.match_detail(self.mid))
        self.assertTrue(m["news"]["article_url"].startswith(S.GUARDIAN_URL))
        self.assertIsInstance(m["news"]["hours_before_kickoff"], float)

    def test_without_either_file_the_match_is_shown_without_the_article(self):
        self.assertIsNone(self.none.blocks)
        m = self.none.match_detail(self.mid)
        self.assertEqual([m["news"][k] for k in ("article_url", "published", "hours_before_kickoff")],
                         [None, None, None])
        self.assertEqual(m["news"]["home"], self.local.match_detail(self.mid)["news"]["home"])  # LLM lists
        with mock.patch.object(self.none, "llm", None):          # no LLM lists and no rule-based lists
            m = self.none.match_detail(self.mid)
        self.assertEqual(m["news"]["home"]["players"] + m["news"]["away"]["players"], [])
        self.assertIn(m["home"], B.template_brief(S.brief_facts(m)))

    def test_only_an_unknown_match_is_not_found(self):
        self.assertTrue(issubclass(S.NotFound, KeyError))          # callers catching KeyError still work
        with self.assertRaises(S.NotFound):
            self.local.match_detail(999999)
        with mock.patch.object(S, "LIVE_PATH", self.missing), self.assertRaises(S.NotFound):
            self.local.upcoming_detail("Leeds-Spurs-20261121")
        broken = self.local.shap.drop(index=self.mid)              # a bug: one explanation is missing
        with mock.patch.object(self.local, "shap", broken), self.assertRaises(KeyError) as caught:
            self.local.match_detail(self.mid)
        self.assertNotIsInstance(caught.exception, S.NotFound)

    def test_match_news_writes_the_metadata_file_too(self):
        blocks = pd.DataFrame([
            {"match_id": 7, "side": side, "team": team, "Season": 2024, "article_id": "football/2024/aug/16/x",
             "first_published": "2024-08-16 10:00:00+00:00", "hours_before_kickoff": 29.0, "usable": True,
             "block_text": f"{team} Subs from A Doubtful None Injured None Suspended None",
             **{f"rules_{f.lower()}": "[]" for f in MN.ABSENCE_FIELDS},
             **{f"rules_n_{f.lower()}": 0 for f in MN.ABSENCE_FIELDS}}
            for side, team in (("home", "Leeds"), ("away", "Fulham"))])
        matches = pd.DataFrame({"Season": [2024]}, index=[7])
        tmp = os.path.join(self.tmp, "match_news")
        full, meta = os.path.join(tmp, "blocks.csv"), os.path.join(tmp, "blocks_meta.csv")
        with mock.patch.multiple(MN, PROCESSED_DIR=tmp, BLOCKS_PATH=full, BLOCKS_META_PATH=meta,
                                 build_blocks=lambda: (blocks, [], matches)), \
                contextlib.redirect_stdout(io.StringIO()):
            MN.main()
        written = pd.read_csv(full)
        self.assertIn("block_text", written.columns)
        pd.testing.assert_frame_equal(pd.read_csv(meta), written.drop(columns="block_text"))


class RefreshDate(unittest.TestCase):
    def test_only_real_dates_written_as_yyyy_mm_dd(self):
        self.assertTrue(A.is_date("2026-02-21"))
        self.assertTrue(A.is_date("2024-02-29"))
        for text in ("2026-02-30", "2025-02-29", "2026-2-21", "20260221", "21-02-2026", "2026-02-21T10:00",
                     " 2026-02-21", "", "yesterday"):
            with self.subTest(text=text):
                self.assertFalse(A.is_date(text))


@unittest.skipIf(TestClient is None, "FastAPI's TestClient needs httpx (pip install httpx)")
class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.data = fresh_clone_data(os.path.join(cls.tmp, "missing.csv"))
        cls.mid = int(cls.data.pred.index[0])
        cls.client = TestClient(A.app, raise_server_exceptions=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        # the app's data, plus an empty brief cache and no upcoming round outside data/; no Ollama
        for p in (mock.patch.object(A, "_data", self.data),
                  mock.patch.object(B, "CACHE", os.path.join(self.tmp, "match_briefs.jsonl")),
                  mock.patch.object(S, "LIVE_PATH", os.path.join(self.tmp, "upcoming.json")),
                  mock.patch.object(B, "installed_models", side_effect=AssertionError("Ollama was called")),
                  mock.patch.object(B, "_ask", side_effect=AssertionError("Ollama was called"))):
            p.start()
            self.addCleanup(p.stop)
        # the refresh endpoint imports live when it runs: give it a stub (only this entry of
        # sys.modules is swapped; patch.dict would drop every module imported during the test)
        self.refresh = mock.Mock(return_value={"status": "ok", "matches": []})
        real_live = sys.modules.pop("live", None)
        sys.modules["live"] = types.SimpleNamespace(refresh=self.refresh)

        def restore_live():
            del sys.modules["live"]
            if real_live is not None:
                sys.modules["live"] = real_live
        self.addCleanup(restore_live)

    def test_every_page_answers_on_a_fresh_clone(self):
        season = self.data.seasons()[-1]["season"]
        team = self.data.table.loc[self.mid, "HomeTeam"]
        matches = "/api/matches?" + urlencode({"season": season, "team": team})
        for path in ("/api/about", "/api/seasons", "/api/teams", matches, f"/api/match/{self.mid}",
                     f"/api/match/{self.mid}/brief?llm=false", "/api/upcoming", "/"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 200)
        self.assertEqual(self.client.get(f"/api/match/{self.mid}/brief?llm=false").json()["source"], "template")
        self.assertEqual(self.client.get("/api/upcoming").json()["status"], "none")
        self.assertIn(b"<html", self.client.get("/").content.lower())

    def test_unknown_ids_are_404(self):
        for path in ("/api/match/999999", "/api/match/999999/brief?llm=false", UPCOMING_BRIEF):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)

    def test_an_internal_error_is_not_a_404(self):
        with mock.patch.object(self.data, "shap", self.data.shap.drop(index=self.mid)):
            for path in (f"/api/match/{self.mid}", f"/api/match/{self.mid}/brief?llm=false"):
                with self.subTest(path=path):
                    self.assertEqual(self.client.get(path).status_code, 500)
        broken = os.path.join(self.tmp, "broken_upcoming.json")
        with open(broken, "w", encoding="utf-8") as f:
            json.dump({"status": "ok", "matches": [{"home": "Leeds"}]}, f)      # a match without a key
        with mock.patch.object(S, "LIVE_PATH", broken):
            self.assertEqual(self.client.get(UPCOMING_BRIEF).status_code, 500)

    def test_no_cors_headers_for_other_websites(self):
        other = {"Origin": "https://example.com"}
        r = self.client.get("/api/seasons", headers=other)
        self.assertEqual(r.status_code, 200)
        self.assertNotIn("access-control-allow-origin", r.headers)
        r = self.client.options("/api/upcoming/refresh", headers={
            **other, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "x-requested-with"})
        self.assertNotIn("access-control-allow-origin", r.headers)
        self.assertNotIn("access-control-allow-headers", r.headers)

    def test_refresh_needs_the_page_header(self):
        for headers in ({}, {"X-Requested-With": "XMLHttpRequest"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.client.post("/api/upcoming/refresh", headers=headers).status_code, 403)
        self.refresh.assert_not_called()
        r = self.client.post("/api/upcoming/refresh", headers=PAGE)
        self.assertEqual((r.status_code, r.json()), (200, {"status": "ok", "matches": []}))
        self.refresh.assert_called_once_with(None, None)

    def test_refresh_date_must_be_a_real_date(self):
        for as_of in ("2026-02-30", "2026-2-21", "20260221", ""):
            with self.subTest(as_of=as_of):
                r = self.client.post("/api/upcoming/refresh", params={"as_of": as_of}, headers=PAGE)
                self.assertEqual(r.status_code, 422)
        self.refresh.assert_not_called()
        r = self.client.post("/api/upcoming/refresh", params={"as_of": "2026-02-21", "rules": "true"},
                             headers=PAGE)
        self.assertEqual(r.status_code, 200)
        self.refresh.assert_called_once_with("2026-02-21", False)


if __name__ == "__main__":
    unittest.main()
