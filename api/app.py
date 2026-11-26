"""Web API and web page for the team-news-aware forecasts.

Run from the project folder (or double-click run_app.bat):
    uvicorn api.app:app --port 8000
then open http://127.0.0.1:8000  (API documentation: http://127.0.0.1:8000/docs)

Endpoints
  GET  /api/about                     model facts and headline results
  GET  /api/seasons, /api/teams       filters for the match browser
  GET  /api/matches?season=&team=     past matches with team news (out-of-sample forecasts)
  GET  /api/match/{id}                one past match: forecast with/without news, absences, drivers
  GET  /api/match/{id}/brief          grounded LLM match brief (template if Ollama is off)
  GET  /api/upcoming                  the prepared upcoming round (data/live/upcoming.json)
  POST /api/upcoming/refresh          fetch the latest team news and forecast the round (1-3 min);
                                      ?as_of=YYYY-MM-DD replays a past date, ?rules=true skips the LLM
  GET  /api/upcoming/{key}/brief      match brief for an upcoming match

The page is served by this app (same origin), so the API sends no CORS headers and other websites
cannot read its answers. POST /api/upcoming/refresh also needs the header
X-Requested-With: football-app, which the page sends: a form or script on another website cannot
add it (the browser would first ask this app for permission, which it never gives), so visiting
such a site cannot start a refresh.
"""
import os
import sys
import threading
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.staticfiles import StaticFiles

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import app_service as S  # noqa: E402
import match_brief as B  # noqa: E402

app = FastAPI(title="Team-news-aware match forecasts", version="2.0.0")

REFRESH_HEADER = "football-app"     # value of X-Requested-With that the page sends with a refresh
_data = None
_refresh_lock = threading.Lock()


def data():
    global _data
    if _data is None:
        _data = S.AppData()
    return _data


@app.get("/api/about")
def about():
    return data().about()


@app.get("/api/seasons")
def seasons():
    return data().seasons()


@app.get("/api/teams")
def teams():
    return data().teams()


@app.get("/api/matches")
def matches(season: Optional[int] = None, team: Optional[str] = None):
    return data().match_list(season, team)


@app.get("/api/match/{match_id}")
def match(match_id: int):
    try:
        return data().match_detail(match_id)
    except S.NotFound as e:          # only an unknown id is a 404; any other error is a bug (500)
        raise HTTPException(status_code=404, detail=str(e.args[0]))


@app.get("/api/match/{match_id}/brief")
def match_brief(match_id: int, llm: bool = True):
    try:
        m = data().match_detail(match_id)
    except S.NotFound as e:
        raise HTTPException(status_code=404, detail=str(e.args[0]))
    return B.get_brief(match_id, S.brief_facts(m), use_llm=llm)


@app.get("/api/upcoming")
def upcoming():
    return data().upcoming()


def is_date(text):
    """True only for a real date written as YYYY-MM-DD (not 2026-2-21, 20260221 or 2026-02-30)."""
    try:
        return datetime.strptime(text, "%Y-%m-%d").strftime("%Y-%m-%d") == text
    except ValueError:
        return False


@app.post("/api/upcoming/refresh")
def upcoming_refresh(as_of: Optional[str] = None, rules: bool = False,
                     x_requested_with: Optional[str] = Header(None)):
    if x_requested_with != REFRESH_HEADER:
        raise HTTPException(status_code=403, detail=f"A refresh needs the header X-Requested-With: {REFRESH_HEADER}")
    if as_of is not None and not is_date(as_of):
        raise HTTPException(status_code=422, detail="as_of must be a date written as YYYY-MM-DD")
    import live
    if not _refresh_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A refresh is already running")
    try:
        return live.refresh(as_of, False if rules else None)
    finally:
        _refresh_lock.release()


@app.get("/api/upcoming/{key}/brief")
def upcoming_brief(key: str, llm: bool = True):
    try:
        m = data().upcoming_detail(key)
    except S.NotFound as e:
        raise HTTPException(status_code=404, detail=str(e.args[0]))
    return B.get_brief(key, S.brief_facts(m), use_llm=llm)


# the web page (web/index.html, script.js, style.css) - mounted last so /api routes win
app.mount("/", StaticFiles(directory=os.path.join(ROOT, "web"), html=True), name="web")
