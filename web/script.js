// Team news forecaster - front end. Talks to the API in api/app.py (same address when served by it).
// Kits come from kits.js (simple shirts in club colours).
const API = location.protocol.startsWith("http") ? "" : "http://127.0.0.1:8000";

const el = (id) => document.getElementById(id);
const state = { tab: "past", seasonRows: [], matches: [], upcoming: null, currentKey: null, current: null };
let sheetRequest = 0;   // counts the matches opened, so a slow answer for an earlier pick can be dropped
const TAB_IDS = { past: "tabPast", upcoming: "tabUpcoming" };

const pct = (p) => `${Math.round(100 * p)}%`;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const STATUS = { injured: "Injured", doubtful: "Doubtful", suspended: "Suspended", unavailable: "Unavailable" };
const POS_NAME = { GK: "Goalkeeper", DEF: "Defender", MID: "Midfielder", FWD: "Forward" };
const GROUP_LABEL = {
  "Elo ratings": "Long-run strength (Elo)",
  "Dixon-Coles model": "Goals model (Dixon–Coles)",
  "Home team form": "Home side's recent form",
  "Away team form": "Away side's recent form",
  "Team news (absences)": "Team news",
};

async function getJSON(path, options) {
  const r = await fetch(API + path, options);
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).detail || msg; } catch (_) { /* plain text */ }
    throw new Error(msg);
  }
  return r.json();
}

function longDate(iso) {
  return new Date(iso + "T12:00:00").toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long", year: "numeric" });
}
function shortDate(iso) {
  return new Date(iso + "T12:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" });
}

// ------------------------------------------------------------------ start
async function init() {
  try {
    const [seasons, teams] = await Promise.all([getJSON("/api/seasons"), getJSON("/api/teams")]);
    el("season").innerHTML = seasons.map((s) => `<option value="${s.season}">${s.label}</option>`).join("");
    el("season").value = seasons[seasons.length - 1].season;
    el("team").innerHTML += teams.map((t) => `<option>${esc(t)}</option>`).join("");
  } catch (e) {
    el("sheet").innerHTML = `<p class="status error">The API is not answering (${esc(e.message)}). Start it with run_app.bat, then reload this page.</p>`;
    return;
  }
  el("season").addEventListener("change", () => loadPast(true));
  ["team", "newsOnly"].forEach((id) => el(id).addEventListener("change", () => loadPast(false)));
  el("tabPast").addEventListener("click", () => switchTab("past"));
  el("tabUpcoming").addEventListener("click", () => switchTab("upcoming"));
  Object.values(TAB_IDS).forEach((id) => el(id).addEventListener("keydown", tabKeys));
  el("refreshBtn").addEventListener("click", refreshUpcoming);
  let resizeTimer;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { if (state.current && state.current.news) el("pitch").innerHTML = pitchSVG(state.current); }, 200);
  });
  await loadPast(true);
  loadAbout();
  const params = new URLSearchParams(location.search);
  const first = params.get("match") || (state.matches.find((m) => Math.abs(m.news_shift_home_pts) >= 2) || state.matches[0])?.id;
  if (first) openPast(first);
}

// ------------------------------------------------------------------ kit rail (team picker)
function renderKitRail() {
  const teams = [...new Set(state.seasonRows.flatMap((m) => [m.home, m.away]))].sort();
  const current = el("team").value;
  el("kitRail").innerHTML = teams.map((t) => `
    <button class="kit-btn" data-team="${esc(t)}" aria-pressed="${t === current}" title="${esc(t)}">
      ${kitSVG(t, 34, { title: false })}<span>${esc(teamStyle(t).code)}</span>
    </button>`).join("");
  el("kitRail").querySelectorAll(".kit-btn").forEach((b) => b.addEventListener("click", async () => {
    el("team").value = el("team").value === b.dataset.team ? "" : b.dataset.team;
    if (state.tab !== "past") await switchTab("past");
    await loadPast(false);
    if (state.matches.length) openPast(state.matches[0].id);
  }));
}

// ------------------------------------------------------------------ match lists
async function loadPast(newSeason) {
  if (newSeason || !state.seasonRows.length) {
    const season = el("season").value;
    const seasonRows = await getJSON(`/api/matches?season=${season}`);
    if (season !== el("season").value) return;          // the user has picked another season meanwhile
    state.seasonRows = seasonRows;
  }
  let rows = state.seasonRows;
  if (el("team").value) rows = rows.filter((m) => m.home === el("team").value || m.away === el("team").value);
  if (el("newsOnly").checked) rows = rows.filter((m) => Math.abs(m.news_shift_home_pts) >= 2);
  state.matches = rows;
  renderKitRail();
  el("listCount").textContent = `${rows.length} matches with team news for both sides`;
  el("matchList").innerHTML = rows.map((m) => {
    const [hg, ag] = m.score.split("-");
    const tag = Math.abs(m.news_shift_home_pts) >= 2
      ? `<span class="fx-shift" title="Team news moved the home-win chance by ${m.news_shift_home_pts} points">${m.news_shift_home_pts > 0 ? "+" : ""}${m.news_shift_home_pts}</span>` : "";
    return `<li><button class="fixture" data-id="${m.id}">
      <span class="fx-date">${shortDate(m.date)}</span>
      ${fxTeams(m.home, m.away, hg, ag, m.outcome)}
      <span class="fx-tag">${tag}</span>
    </button></li>`;
  }).join("");
  el("matchList").querySelectorAll(".fixture").forEach((b) => b.addEventListener("click", () => openPast(b.dataset.id)));
  markCurrent();
}

function fxTeams(home, away, hg, ag, outcome) {
  const row = (team, goals, won) => `<span class="fx-row${won ? " won" : ""}">${kitSVG(team, 18, { title: false })}<span class="fx-name">${esc(team)}</span><span class="fx-goals">${goals ?? ""}</span></span>`;
  return `<span class="fx-teams">${row(home, hg, outcome === "home")}${row(away, ag, outcome === "away")}</span>`;
}

function markCurrent() {
  el("matchList").querySelectorAll(".fixture").forEach((b) => b.setAttribute("aria-current", String((b.dataset.id || b.dataset.key) == state.currentKey)));
}

async function switchTab(tab) {
  state.tab = tab;
  for (const [name, id] of Object.entries(TAB_IDS)) {
    el(id).setAttribute("aria-selected", String(name === tab));
    el(id).tabIndex = name === tab ? 0 : -1;            // roving tabindex: Tab reaches only the selected tab
  }
  el("matchPanel").setAttribute("aria-labelledby", TAB_IDS[tab]);
  el("pastControls").hidden = tab !== "past";
  el("upcomingControls").hidden = tab !== "upcoming";
  if (tab === "past") return loadPast(false);
  state.upcoming = null;                                // nothing is listed until the saved round arrives
  el("matchList").innerHTML = "";
  el("listCount").textContent = "";
  try {
    showUpcoming(await getJSON("/api/upcoming"));
  } catch (e) {
    setUpcomingStatus(`Could not read the upcoming round (${e.message}).`, true);
  }
}

// Tabs keyboard pattern (WAI-ARIA): Left/Right move to the other tab (wrapping round), Home/End to the first/last
function tabKeys(e) {
  if (e.altKey || e.ctrlKey || e.metaKey) return;      // leave browser shortcuts such as Alt+Left (back) alone
  const names = Object.keys(TAB_IDS), last = names.length - 1, i = names.indexOf(state.tab);
  const to = { ArrowLeft: i > 0 ? i - 1 : last, ArrowRight: i < last ? i + 1 : 0, Home: 0, End: last }[e.key];
  if (to === undefined) return;
  e.preventDefault();                                   // the arrow keys would otherwise scroll the page
  el(TAB_IDS[names[to]]).focus();
  if (names[to] !== state.tab) switchTab(names[to]);
}

function setUpcomingStatus(text, error = false) {
  el("upcomingStatus").textContent = text;
  el("upcomingStatus").classList.toggle("error", error);
}

function showUpcoming(data) {
  if (state.tab !== "upcoming") return;                 // it arrived after the user went back to past matches
  state.upcoming = data;
  if (data.status !== "ok") {
    setUpcomingStatus(data.message || "No upcoming round yet.", data.status === "error");
    el("matchList").innerHTML = "";
    return;
  }
  const replay = data.replay ? ` Replay of ${data.as_of}.` : "";
  setUpcomingStatus(data.mode === "last_round"
    ? `The latest team news (published ${data.article.published}) is for a round that has now been played, so those matches are shown as forecast before kickoff, with the results. The next round's team news usually appears on the Thursday or Friday before it: fetch again then. Prepared ${data.generated_at}.${replay}`
    : `Team news from "${data.article.title}", published ${data.article.published}. Prepared ${data.generated_at}.${replay}`);
  const groups = [
    ["upcoming", "Still to play, with team news"],
    ["played", "Last round, forecast before kickoff"],
    ["no_news", "Next fixtures, team news not out yet"],
  ];
  const item = (m) => {
    const p = m.forecast.with_news || m.forecast.without_news;
    const played = m.state === "played" && m.result;
    const tag = m.state === "no_news" ? `<span class="fx-shift muted">no news yet</span>` : `<span class="fx-shift">${pct(p.home)} home</span>`;
    return `<li><button class="fixture" data-key="${esc(m.key)}">
      <span class="fx-date">${esc(m.kickoff_uk.slice(0, 10))}<br>${esc(m.kickoff_uk.slice(11))}</span>
      ${fxTeams(m.home, m.away, played ? m.result.home_goals : null, played ? m.result.away_goals : null, played ? m.result.outcome : null)}
      <span class="fx-tag">${tag}</span>
    </button></li>`;
  };
  const html = groups.map(([st, title]) => {
    const ms = data.matches.filter((m) => (m.state || "upcoming") === st);
    return ms.length ? `<li class="group">${title}</li>${ms.map(item).join("")}` : "";
  }).join("");
  const nNews = data.matches.filter((m) => m.state !== "no_news").length;
  el("listCount").textContent = `${data.matches.length} fixtures, ${nNews} with team news`;
  el("matchList").innerHTML = html;
  el("matchList").querySelectorAll(".fixture").forEach((b) => b.addEventListener("click", () => openUpcoming(b.dataset.key)));
  if (data.matches.length) openUpcoming(data.matches[0].key);
}

async function refreshUpcoming() {
  const btn = el("refreshBtn");
  btn.disabled = true;
  btn.textContent = "Fetching team news…";
  setUpcomingStatus("Downloading results, player data and the latest article, then reading the team news. This takes one to three minutes.");
  try {
    // the API refuses a refresh without this header (a form or link on another website cannot add it)
    const data = await getJSON("/api/upcoming/refresh", { method: "POST", headers: { "X-Requested-With": "football-app" } });
    if (data.status !== "ok") throw new Error(data.message || "no reason given");   // a failed refresh still answers 200
    showUpcoming(data);
  } catch (e) {
    // a failed refresh leaves the saved round on disk untouched, so it stays in the list under the error
    const saved = state.upcoming && state.upcoming.status === "ok"
      ? ` The list still shows the round prepared ${state.upcoming.generated_at}.` : "";
    setUpcomingStatus(`Refresh failed (${e.message}).${saved}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Fetch the latest team news";
  }
}

// ------------------------------------------------------------------ match sheet
// The sheet is not a live region (a screen reader would read all of it on every render), so a short
// "Showing X v Y" goes to a visually hidden status line instead.
function announce(text) {
  el("announce").textContent = text;
}

async function openPast(id) {
  const request = ++sheetRequest;
  state.currentKey = String(id);
  markCurrent();
  try {
    const m = await getJSON(`/api/match/${id}`);
    if (request !== sheetRequest) return;               // the user has opened another match meanwhile
    render(m);
    loadBrief(`/api/match/${id}/brief`, String(id));
    history.replaceState(null, "", `?match=${id}`);
  } catch (e) {
    if (request !== sheetRequest) return;
    el("sheet").innerHTML = `<p class="status error">Could not load this match (${esc(e.message)}).</p>`;
    announce("Could not load this match.");
  }
}

function openUpcoming(key) {
  sheetRequest++;                                       // a past match still loading must not replace this one
  state.currentKey = key;
  markCurrent();
  const m = state.upcoming.matches.find((x) => x.key === key);
  render(m);
  loadBrief(`/api/upcoming/${encodeURIComponent(key)}/brief`, key);
}

function scoreboard(m) {
  const played = m.result && m.result.home_goals !== undefined;
  const mid = played
    ? `<span class="sb-score">${m.result.home_goals}<i>–</i>${m.result.away_goals}</span><span class="sb-label">Full time</span>`
    : `<span class="sb-score sb-time">${esc(m.kickoff_uk ? m.kickoff_uk.slice(11) : "")}</span><span class="sb-label">${esc(m.kickoff_uk ? m.kickoff_uk.slice(0, 10) : "")}</span>`;
  return `<header class="scoreboard">
      <div class="sb-team sb-home">${kitSVG(m.home, 64)}<span class="sb-name">${esc(m.home)}</span></div>
      <div class="sb-mid">${mid}</div>
      <div class="sb-team sb-away"><span class="sb-name">${esc(m.away)}</span>${kitSVG(m.away, 64)}</div>
    </header>`;
}

function render(m) {
  state.current = m;
  const f = m.forecast;
  const strips = [["Statistics only", "form, Elo, goals model", f.without_news, false]];
  if (f.with_news) strips.push(["With team news", "adds the missing players", f.with_news, true]);
  if (f.bookmaker_pre_match) strips.push(["Bookmakers", "pre-match odds", f.bookmaker_pre_match, false]);
  if (f.bookmaker_closing) strips.push(["Bookmakers", "closing odds, at kickoff", f.bookmaker_closing, false]);
  const when = m.kind === "upcoming"
    ? `${esc(m.kickoff_uk)} (UK time), ${esc(m.season)} season`
    : `${longDate(m.date)}, ${esc(m.season)} season`;

  el("sheet").innerHTML = `
    ${scoreboard(m)}
    <p class="when">${when}</p>

    <section aria-labelledby="hForecast">
      <h3 id="hForecast">Forecast</h3>
      <p class="sub">Chances of each result.${f.with_news ? " The highlighted strip is the project's model: the statistics forecast adjusted for the players each side is missing." : ""}</p>
      <div class="strips">${strips.map(([label, small, p, news]) => strip(label, small, p, news, f.without_news)).join("")}</div>
      <div class="legend"><span><i style="background:var(--home)"></i>${esc(m.home)} win</span><span><i style="background:var(--draw)"></i>Draw</span><span><i style="background:var(--away)"></i>${esc(m.away)} win</span></div>
      <p class="delta">${deltaSentence(m)}</p>
    </section>

    <section aria-labelledby="hNews">
      <h3 id="hNews">Team news</h3>
      ${m.news ? `<p class="sub">Each faded shirt is a missing player who has been playing (at least 10% of recent minutes), placed in his usual position. The bigger the shirt, the bigger his share of the team's minutes over the last ten matches; yellow rings mark regulars who are ruled out.</p>
      <div id="pitch" class="pitch">${pitchSVG(m)}</div>
      ${pitchLegend()}
      <div class="ais-row">${aisCard(m.news.home, "home")}${aisCard(m.news.away, "away")}</div>
      <details class="full-list"><summary>Full list with injury details</summary>
        <div class="teams">${teamSheet(m.news.home, "home")}${teamSheet(m.news.away, "away")}</div>
      </details>
      <p class="source">Read by the ${esc(m.news.source)} from <a href="${esc(m.news.article_url)}" target="_blank" rel="noopener">the Guardian's predicted line-ups</a>, published ${m.news.hours_before_kickoff} hours before kickoff.</p>`
      : `<p class="sub">Not out yet. The Guardian publishes its predicted line-ups on the Thursday or Friday before each round; fetch the latest team news then to see who is missing and how it changes the forecast.</p>`}
    </section>

    <section aria-labelledby="hWhy">
      <h3 id="hWhy">Why the model leans this way</h3>
      <p class="sub">How strongly each part of the model pushes the forecast towards one side (SHAP values on the home-versus-away log-odds; longer bar, bigger push).</p>
      ${drivers(m)}
    </section>

    <section aria-labelledby="hBrief">
      <h3 id="hBrief">Match brief</h3>
      <p id="brief" class="brief-text loading">Writing the brief…</p>
      <p id="briefSrc" class="brief-src"></p>
    </section>

    <p class="note">${esc(m.note)}.</p>`;
  announce(`Showing ${m.home} v ${m.away}`);

  // the one animation: the team-news strip moves from the statistics-only split to the adjusted one
  const segs = el("sheet").querySelectorAll(".strip.news .seg");
  const go = () => segs.forEach((s) => { s.style.flexBasis = s.dataset.to; });
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) go();
  else requestAnimationFrame(() => requestAnimationFrame(go));
}

function strip(label, small, p, news, from) {
  const seg = (cls, key) => {
    const to = `${(100 * p[key]).toFixed(2)}%`;
    const start = news ? `${(100 * from[key]).toFixed(2)}%` : to;
    const txt = p[key] >= 0.08 ? pct(p[key]) : "";
    return `<span class="seg ${cls}" style="flex-basis:${start}" data-to="${to}">${txt}</span>`;
  };
  return `<div class="strip${news ? " news" : ""}" role="img" aria-label="${esc(label)}: home ${pct(p.home)}, draw ${pct(p.draw)}, away ${pct(p.away)}">
    <span class="strip-label">${esc(label)}<small>${esc(small)}</small></span>
    <span class="bar">${seg("h", "home")}${seg("d", "draw")}${seg("a", "away")}</span>
  </div>`;
}

function deltaSentence(m) {
  if (!m.forecast.with_news) return "No team news yet, so this is the statistics-only forecast.";
  const a = m.forecast.without_news, b = m.forecast.with_news;
  const dh = b.home - a.home, da = b.away - a.away;
  if (Math.max(Math.abs(dh), Math.abs(da)) < 0.005) {
    return "The team news barely changes this forecast (less than half a point either way).";
  }
  const [team, from, to] = Math.abs(dh) >= Math.abs(da) ? [m.home, a.home, b.home] : [m.away, a.away, b.away];
  const gap = m.news.gap;
  const who = gap > 0 ? m.away : m.home;
  return `The team news moves ${esc(team)}'s win chance from ${pct(from)} to ${pct(to)}: ${esc(who)} are missing more of their regulars (absence gap ${Math.abs(gap).toFixed(2)}).`;
}

// ------------------------------------------------------------------ the pitch
const POS_X = { GK: 80, DEF: 195, MID: 315, FWD: 425 };       // home half, horizontal pitch (0-1000)
const POS_Y = { GK: 835, DEF: 730, MID: 620, FWD: 520 };      // home half, vertical pitch (0-900)
const ON_PITCH = 0.10;   // players with at least this share of recent minutes are drawn on the pitch
const onPitch = (p) => p.position && POS_X[p.position] !== undefined && (p.minutes_share || 0) >= ON_PITCH;

function badge(status, x, y, r) {
  if (status === "suspended") return `<rect x="${x - r * 0.55}" y="${y - r * 0.8}" width="${r * 1.1}" height="${r * 1.6}" rx="2" fill="#d4202f" stroke="#fff" stroke-width="1.5" transform="rotate(12 ${x} ${y})"><title>Suspended</title></rect>`;
  if (status === "injured") return `<g><title>Injured</title><circle cx="${x}" cy="${y}" r="${r}" fill="#fff"/><path d="M${x - r * 0.55} ${y}h${r * 1.1}M${x} ${y - r * 0.55}v${r * 1.1}" stroke="#d4202f" stroke-width="${r * 0.42}"/></g>`;
  if (status === "doubtful") return `<g><title>Doubtful</title><circle cx="${x}" cy="${y}" r="${r}" fill="#f2c230"/><text x="${x}" y="${y + r * 0.42}" text-anchor="middle" font-size="${r * 1.3}" font-weight="800" fill="#3d3000">?</text></g>`;
  return `<g><title>Unavailable</title><circle cx="${x}" cy="${y}" r="${r}" fill="#dfe4e0"/><path d="M${x - r * 0.5} ${y}h${r}" stroke="#333" stroke-width="${r * 0.35}"/></g>`;
}

function pitchSVG(m) {
  const vertical = (el("sheet").clientWidth || 800) < 640;
  const W = vertical ? 540 : 1000, H = vertical ? 900 : 600;
  const fs = vertical ? 19 : 15;
  const lines = vertical
    ? `<rect x="20" y="20" width="500" height="860"/><line x1="20" y1="450" x2="520" y2="450"/><circle cx="270" cy="450" r="68"/>
       <rect x="140" y="20" width="260" height="125"/><rect x="205" y="20" width="130" height="45"/>
       <rect x="140" y="755" width="260" height="125"/><rect x="205" y="835" width="130" height="45"/>`
    : `<rect x="20" y="20" width="960" height="560"/><line x1="500" y1="20" x2="500" y2="580"/><circle cx="500" cy="300" r="75"/>
       <rect x="20" y="160" width="135" height="280"/><rect x="20" y="235" width="48" height="130"/>
       <rect x="845" y="160" width="135" height="280"/><rect x="932" y="235" width="48" height="130"/>`;
  const stripes = vertical
    ? Array.from({ length: 9 }, (_, i) => `<rect x="0" y="${i * 100}" width="${W}" height="50" fill="#2b7a46"/>`).join("")
    : Array.from({ length: 10 }, (_, i) => `<rect x="${i * 100}" y="0" width="50" height="${H}" fill="#2b7a46"/>`).join("");
  let players = "";
  const empty = [];
  for (const side of ["home", "away"]) {
    const s = m.news[side];
    const placed = s.players.filter(onPitch);
    if (!placed.length) empty.push(side);
    for (const pos of Object.keys(POS_X)) {
      const group = placed.filter((p) => p.position === pos).sort((a, b) => (b.minutes_share || 0) - (a.minutes_share || 0));
      group.forEach((p, i) => {
        const share = p.minutes_share || 0;
        const spread = 440 / group.length;
        const size = Math.min((vertical ? 42 : 38) + (vertical ? 38 : 34) * share, spread * (vertical ? 0.62 : 0.56));
        let x, y;
        if (vertical) {
          x = 50 + (i + 0.5) * spread;
          y = side === "home" ? POS_Y[pos] : H - POS_Y[pos];
        } else {
          x = side === "home" ? POS_X[pos] : W - POS_X[pos];
          y = 105 + (i + 0.5) * spread;
        }
        const ring = p.key ? `<circle cx="${x}" cy="${y}" r="${size * 0.62}" fill="#f2c230" opacity="0.92"/>` : "";
        const kit = kitSVG(s.team, size, { missing: true, title: `${p.name}: ${STATUS[p.status].toLowerCase()}, ${POS_NAME[pos].toLowerCase()}` })
          .replace("<svg ", `<svg x="${x - size / 2}" y="${y - size / 2}" `);
        const crowded = vertical && group.length > 3;
        const label = `${p.name}${!crowded && p.minutes_share !== null && p.minutes_share !== undefined ? ` ${Math.round(100 * share)}%` : ""}`;
        const above = crowded && i % 2 === 1;                 // alternate labels above/below in a crowded row
        const ty = above ? y - size / 2 - 6 : y + size / 2 + fs + 2;
        players += `<g class="pl">${ring}${kit}${badge(p.status, x + size * 0.36, y - size * 0.34, vertical ? 11 : 9)}
          <text x="${x}" y="${ty}" text-anchor="middle" font-size="${crowded ? fs - 2 : fs}" class="pl-name">${esc(label)}</text></g>`;
      });
    }
  }
  const label = (side) => {
    const team = m.news[side].team;
    if (vertical) return `<text x="34" y="${side === "home" ? H - 34 : 52}" class="half-name" font-size="22">${esc(team)}</text>`;
    return `<text x="${side === "home" ? 36 : W - 36}" y="50" text-anchor="${side === "home" ? "start" : "end"}" class="half-name" font-size="20">${esc(team)}</text>`;
  };
  const emptyNote = empty.map((side) => {
    const [x, y] = vertical ? [270, side === "home" ? 680 : 220] : [side === "home" ? 260 : 740, 320];
    return `<text x="${x}" y="${y}" text-anchor="middle" class="empty-note" font-size="${fs + 3}">No regulars missing</text>`;
  }).join("");
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Missing players on the pitch: ${esc(m.news.home.team)} on the ${vertical ? "bottom" : "left"}, ${esc(m.news.away.team)} on the ${vertical ? "top" : "right"}">
    <rect width="${W}" height="${H}" fill="#26703f" rx="10"/>${stripes}
    <g fill="none" stroke="#ffffff" stroke-opacity="0.75" stroke-width="2.5">${lines}</g>
    ${label("home")}${label("away")}${emptyNote}${players}
  </svg>`;
}

function pitchLegend() {
  const icon = (svg) => `<svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">${svg}</svg>`;
  return `<p class="pitch-legend">
    <span>${icon(badge("injured", 12, 12, 9))}Injured</span>
    <span>${icon(badge("suspended", 12, 12, 9))}Suspended</span>
    <span>${icon(badge("doubtful", 12, 12, 9))}Doubtful (counts half)</span>
    <span><i class="ring"></i>Regular starter ruled out</span>
  </p>`;
}

function aisCard(s, side) {
  const rarely = s.players.filter((p) => p.position && !onPitch(p)).map((p) => p.name);
  const unplaced = s.players.filter((p) => !p.position).map((p) => p.name);
  return `<div class="ais-card ${side}">
    ${kitSVG(s.team, 28, { title: false })}
    <div><p class="ais"><strong>${s.ais === null ? "–" : s.ais.toFixed(2)}</strong> regulars' worth of minutes missing</p>
    <p class="ais-sub">${esc(s.team)}: ${s.key_out} regular starter${s.key_out === 1 ? "" : "s"} ruled out.${rarely.length ? ` Also out, rarely played lately: ${esc(rarely.join(", "))}.` : ""}${unplaced.length ? ` Not in the player data: ${esc(unplaced.join(", "))}.` : ""}</p></div>
  </div>`;
}

function teamSheet(s, side) {
  const players = s.players.length
    ? `<ul class="players">${s.players.map((p) => {
        const share = p.minutes_share === null || p.minutes_share === undefined
          ? `<span class="share" title="Not found in the player data"><span></span>–</span>`
          : `<span class="share" title="Share of the team's minutes over its last 10 matches"><span class="track"><span class="fill" style="width:${Math.round(100 * p.minutes_share)}%"></span></span>${Math.round(100 * p.minutes_share)}%</span>`;
        return `<li class="player${p.key ? " key" : ""}">
          <span class="name"><span>${esc(p.name)}</span><small>${[p.position ? POS_NAME[p.position] : "", p.detail].filter(Boolean).map(esc).join(", ")}</small></span>
          <span class="status-tag ${p.status}">${STATUS[p.status]}</span>${share}</li>`;
      }).join("")}</ul>`
    : `<p class="none">No absences listed.</p>`;
  return `<div class="teamsheet ${side}"><h4>${esc(s.team)}</h4>${players}</div>`;
}

// ------------------------------------------------------------------ drivers and brief
function drivers(m) {
  const g = [...m.explanation.groups].sort((x, y) => Math.abs(y.logodds) - Math.abs(x.logodds));
  const max = Math.max(0.5, ...g.map((x) => Math.abs(x.logodds)));
  const rows = g.map((x) => {
    const w = `${(100 * Math.abs(x.logodds) / max).toFixed(1)}%`;
    const left = x.logodds > 0 ? `<span class="b" style="width:${w}"></span>` : "";
    const right = x.logodds < 0 ? `<span class="b" style="width:${w}"></span>` : "";
    const label = (GROUP_LABEL[x.group] || x.group).replace("Home side", m.home).replace("Away side", m.away);
    return `<div class="driver${x.group.startsWith("Team news") ? " news" : ""}">
      <span class="lbl">${esc(label)}</span>
      <span class="half left">${left}</span><span class="half right">${right}</span>
      <span class="val">${x.logodds > 0 ? "+" : ""}${x.logodds.toFixed(2)}</span></div>`;
  }).join("");
  const feats = (m.explanation.top_features || []).map((f) =>
    `<tr><td>${esc(f.text)}</td><td>favours ${esc(f.favours)}</td><td>${f.logodds > 0 ? "+" : ""}${f.logodds.toFixed(2)}</td></tr>`).join("");
  return `<div class="drivers" role="img" aria-label="Contributions: ${g.map((x) => `${x.group} ${x.logodds.toFixed(2)}`).join(", ")}">
      <div class="driver-axis"><span></span><span>towards ${esc(m.home)}</span><span>towards ${esc(m.away)}</span><span></span></div>
      ${rows}
    </div>
    ${feats ? `<details><summary>Single features with the biggest push</summary><table>${feats}</table></details>` : ""}`;
}

async function loadBrief(path, key) {
  try {
    const b = await getJSON(path);
    if (state.currentKey !== key) return;
    el("brief").textContent = b.text;
    el("brief").classList.remove("loading");
    el("briefSrc").textContent = b.source === "llm"
      ? `Written by the local LLM (${b.model}) from the facts on this page only, then checked: every name and number, the favourite, which percentage belongs to which team, and who is missing or doubtful. It never sees the result.`
      : b.problems && b.problems.some((p) => p.startsWith("LLM not reachable"))
        ? "Template text: the local LLM (Ollama) is not running."
        : b.problems && b.problems.length
          ? `Template text: the LLM's draft failed the fact check (${b.problems[0]}), so it was not used.`
          : "Template text, built directly from the facts.";
  } catch (e) {
    if (state.currentKey !== key) return;
    el("brief").textContent = `No brief (${e.message}).`;
  }
}

// ------------------------------------------------------------------ about
async function loadAbout() {
  try {
    const a = await getJSON("/api/about");
    const sig = (a.results.market_signal || []).find((r) => r.target === "move" && r.variant === "ais_llm")
      || (a.results.market_signal || []).find((r) => r.target === "move" && r.variant === "ais_rules");
    const ext = (a.results.extraction || []).find((r) => r.extractor === "llm" && r.category === "all");
    const abl = a.results.ablation || [];
    const rps = (start) => abl.find((r) => r.model.trim().startsWith(start));
    const stats = rps("3"), withNews = abl.find((r) => r.model.includes("Statistics + team news (AIS, LLM")) || rps("5"), book = rps("6");
    el("aboutBody").innerHTML = `
      <div><span class="figure">${ext ? ext.f1.toFixed(3) : "–"}</span><h3>The LLM reads team news reliably</h3>
        <p>A small local model (${esc(a.model.llm)}) pulls the injured, doubtful and suspended players out of each article. Against 313 hand-labelled names its F1 score is ${ext ? ext.f1.toFixed(3) : "–"}.</p></div>
      <div><span class="figure">r = ${sig ? sig.r.toFixed(2) : "–"}</span><h3>The betting market moves the way the news points</h3>
        <p>Across ${sig ? sig.n : "–"} matches, the gap in Absence Impact Score predicts how the odds shift between the pre-match and the closing price, in every season.</p></div>
      <div><span class="figure">${withNews ? withNews.rps.toFixed(4) : "–"}</span><h3>But single results barely change</h3>
        <p>On ${a.matches_with_news} out-of-sample matches the ranked probability score moves from ${stats ? stats.rps.toFixed(4) : "–"} to ${withNews ? withNews.rps.toFixed(4) : "–"} (lower is better), a difference too small to detect; the bookmakers score ${book ? book.rps.toFixed(4) : "–"}.</p></div>`;
  } catch (_) { el("about").hidden = true; }
}

init();
