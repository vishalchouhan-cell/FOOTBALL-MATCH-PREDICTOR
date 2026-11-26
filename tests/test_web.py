"""The web page (web/): live regions, the tabs pattern and text contrast in index.html and style.css,
and the page's JavaScript (kits.js + script.js) run in Node.js on a small fake browser page.

The JavaScript tests are skipped when Node.js is not installed. Every request the page makes is
answered by the test itself, so nothing is downloaded and no server is needed.
"""
import html.parser
import json
import os
import re
import shutil
import subprocess
import unittest

import helpers  # noqa: F401  (puts src/ on the path)

WEB = os.path.join(helpers.ROOT, "web")
NODE = shutil.which("node")


def read(name):
    with open(os.path.join(WEB, name), encoding="utf-8") as f:
        return f.read()


class _Elements(html.parser.HTMLParser):
    """Attributes of every element in index.html that has an id."""
    def __init__(self):
        super().__init__()
        self.by_id = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.by_id[attrs["id"]] = attrs


def elements_by_id():
    parser = _Elements()
    parser.feed(read("index.html"))
    return parser.by_id


def css_colours():
    """The custom properties (--name: value) declared in :root of style.css."""
    css = re.sub(r"/\*.*?\*/", "", read("style.css"), flags=re.S)       # comments may mention --names too
    root = re.search(r":root\s*\{(.*?)\}", css, re.S).group(1)
    return {k: v.strip() for k, v in re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", root)}


def contrast(fg, bg):
    """WCAG 2 contrast ratio of two #rrggbb colours."""
    def luminance(hex_colour):
        def channel(c):
            c /= 255
            return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        r, g, b = (channel(int(hex_colour[i:i + 2], 16)) for i in (1, 3, 5))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    hi, lo = sorted((luminance(fg), luminance(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


class PageMarkup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = elements_by_id()

    def test_contrast_formula(self):
        self.assertAlmostEqual(contrast("#000000", "#ffffff"), 21.0)
        self.assertAlmostEqual(contrast("#767676", "#ffffff"), 4.54, places=2)   # the usual 4.5:1 example

    def test_text_colours_reach_4_5_to_1_on_the_sheet_and_the_page(self):
        colours = css_colours()
        for ink in ("--ink", "--ink-2", "--ink-3"):
            for background in ("--sheet", "--paper"):
                with self.subTest(ink=ink, background=background):
                    self.assertGreaterEqual(contrast(colours[ink], colours[background]), 4.5)

    def test_live_regions(self):
        # the whole match sheet must not be read out on every render; the refresh status line must be
        self.assertNotIn("aria-live", self.ids["sheet"])
        self.assertEqual(self.ids["upcomingStatus"].get("role"), "status")
        self.assertEqual(self.ids["announce"].get("role"), "status")
        self.assertIn("visually-hidden", self.ids["announce"].get("class", ""))
        self.assertRegex(read("style.css"), r"\.visually-hidden\s*\{")

    def test_tabs_control_a_labelled_tabpanel(self):
        past, upcoming = self.ids["tabPast"], self.ids["tabUpcoming"]
        self.assertEqual((past["role"], past["aria-selected"], past["tabindex"]), ("tab", "true", "0"))
        self.assertEqual((upcoming["role"], upcoming["aria-selected"], upcoming["tabindex"]), ("tab", "false", "-1"))
        panel = self.ids[past["aria-controls"]]
        self.assertEqual(upcoming["aria-controls"], past["aria-controls"])
        self.assertEqual(panel.get("role"), "tabpanel")
        self.assertEqual(panel.get("aria-labelledby"), "tabPast")


# ---------------------------------------------------------------------------- the page's JavaScript
# A fake of the few browser objects script.js uses. Markup is stored as text, not parsed, so the
# scenarios call the page's own functions (openPast, switchTab, ...) instead of clicking.
PAGE_JS = r"""
const vm = require("vm"), fs = require("fs"), path = require("path");
const WEB = __WEB__;

class FakeElement {
  constructor(id, document) {
    Object.assign(this, { id, document, innerHTML: "", textContent: "", checked: false, hidden: false,
                          disabled: false, clientWidth: 800, dataset: {}, attrs: {}, listeners: {} });
    this._value = "";
    const names = new Set();
    this.classList = {
      add: (c) => names.add(c), remove: (c) => names.delete(c), contains: (c) => names.has(c),
      toggle: (c, on = !names.has(c)) => { if (on) names.add(c); else names.delete(c); return on; },
    };
  }
  get value() { return this._value; }
  set value(v) { this._value = String(v); }
  get tabIndex() { return Number(this.attrs.tabindex ?? 0); }
  set tabIndex(v) { this.attrs.tabindex = String(v); }
  setAttribute(name, v) { this.attrs[name] = String(v); }
  getAttribute(name) { return name in this.attrs ? this.attrs[name] : null; }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  querySelectorAll() { return []; }
  focus() { this.document.activeElement = this; }
}

function makePage(routes) {
  const elements = {}, requests = [];
  const document = { activeElement: null };
  document.getElementById = (id) => elements[id] || (elements[id] = new FakeElement(id, document));
  const page = { routes, requests, document, el: document.getElementById };
  const sandbox = {
    console, setTimeout, clearTimeout, URLSearchParams, document,
    location: { protocol: "http:", search: "" },
    history: { replaceState() {} },
    window: { addEventListener() {}, matchMedia: () => ({ matches: true }) },   // reduced motion: no animation
    requestAnimationFrame: (f) => f(),
    fetch: (url, options = {}) => new Promise((resolve) => {
      const request = { url, options, answered: false };
      request.respond = (status, body) => {
        request.answered = true;
        resolve({ ok: status < 400, status, json: async () => JSON.parse(JSON.stringify(body)) });
      };
      requests.push(request);
      const answer = page.routes(url, options);        // [status, body] answers at once, null holds it
      if (answer) request.respond(...answer);
    }),
  };
  vm.createContext(sandbox);
  for (const file of ["kits.js", "script.js"]) {        // one shared global scope, as in the browser
    vm.runInContext(fs.readFileSync(path.join(WEB, file), "utf8"), sandbox, { filename: file });
  }
  page.run = (code) => vm.runInContext(code, sandbox);
  page.held = (url) => requests.find((r) => r.url === url && !r.answered);
  return page;
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
const odds = (home, draw, away) => ({ home, draw, away });
const MATCH = (id) => ({
  id, kind: "past", home: `Home${id}`, away: `Away${id}`, date: "2024-03-02", season: "2023-24",
  score: "2-1", outcome: "home", news_shift_home_pts: 0, forecast: { without_news: odds(0.5, 0.25, 0.25) },
  news: null, explanation: { groups: [], top_features: [] }, note: "Out-of-sample",
});
const FIXTURE = (home, away) => ({
  kind: "upcoming", state: "no_news", key: `${home}-${away}`, home, away, kickoff_uk: "Sat 14 Nov 15:00",
  season: "2026-27", forecast: { without_news: odds(0.4, 0.3, 0.3) }, news: null,
  explanation: { groups: [], top_features: [] }, note: "Forecast before kickoff",
});
const ROUND = {
  status: "ok", mode: "upcoming", generated_at: "2026-11-13 09:00 UK", replay: false,
  article: { title: "Predicted line-ups", published: "2026-11-12 10:00" },
  matches: [FIXTURE("Leeds", "Spurs"), FIXTURE("Fulham", "Wolves")],
};

function routes(url) {
  if (url === "/api/seasons") return [200, [{ season: 2023, label: "2023-24" }]];
  if (url === "/api/teams") return [200, ["Home11", "Home12"]];
  if (url.startsWith("/api/matches?")) return [200, [MATCH(11), MATCH(12)]];
  if (url.endsWith("/brief")) return [200, { text: "A brief.", source: "template", problems: [] }];
  if (url.startsWith("/api/match/")) return [200, MATCH(Number(url.split("/")[3]))];
  if (url === "/api/upcoming" || url === "/api/upcoming/refresh") return [200, ROUND];
  return [404, { detail: "not used in these tests" }];
}

(async () => {
  const page = makePage(routes);
  await settle();                                      // init(): seasons, teams, the first match
  const result = await (async () => { __SCENARIO__ })();
  process.stdout.write(JSON.stringify(result === undefined ? null : result));
})().catch((e) => { process.stderr.write(String((e && e.stack) || e)); process.exit(1); });
"""


def run_page(scenario):
    """Run `scenario` (the body of an async JavaScript function that can use page, settle, routes,
    MATCH and ROUND) on a fake page with kits.js and script.js loaded; returns its result."""
    script = PAGE_JS.replace("__WEB__", json.dumps(WEB)).replace("__SCENARIO__", scenario)
    out = subprocess.run([NODE, "-"], input=script, capture_output=True, encoding="utf-8", timeout=60)
    if out.returncode:
        raise AssertionError("the page's JavaScript failed:\n" + out.stderr)
    return json.loads(out.stdout)


@unittest.skipUnless(NODE, "Node.js is not installed (needed to run the page's JavaScript)")
class PageScript(unittest.TestCase):
    def test_kit_markup_escapes_names(self):
        # player names come from the LLM's reading of the news and go into innerHTML through kitSVG
        r = run_page("""
            const kitSVG = page.run("kitSVG"), evil = '<img src=x onerror="alert(1)">';
            return { team: kitSVG(evil, 24), untitled: kitSVG(evil, 24, { title: false }),
                     player: kitSVG("Arsenal", 24, { title: `O'Brien "Jr" <b> & co: injured` }) };""")
        for svg in r.values():
            self.assertNotIn("<img", svg)
            self.assertNotIn("<b>", svg)
        escaped = "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;"
        self.assertIn(f'aria-label="{escaped}"', r["team"])
        self.assertIn(f"<title>{escaped}</title>", r["team"])
        self.assertIn(f'aria-label="{escaped}"', r["untitled"])
        self.assertNotIn("<title>", r["untitled"])
        self.assertIn('aria-label="O&#39;Brien &quot;Jr&quot; &lt;b&gt; &amp; co: injured"', r["player"])

    def test_refresh_sends_the_header_the_api_requires(self):
        r = run_page("""
            await page.run("switchTab('upcoming')");
            await page.run("refreshUpcoming()");
            const request = page.requests.find((x) => x.url === "/api/upcoming/refresh");
            return { method: request.options.method, headers: request.options.headers || null };""")
        self.assertEqual(r, {"method": "POST", "headers": {"X-Requested-With": "football-app"}})

    def test_failed_refresh_keeps_the_saved_round(self):
        # live.refresh() answers 200 with status "error" (and keeps the saved file); the API can also refuse
        r = run_page("""
            await page.run("switchTab('upcoming')");
            const before = { list: page.el("matchList").innerHTML, count: page.el("listCount").textContent };
            const after = [];
            for (const answer of [[200, { status: "error", message: "Download failed: no network", matches: [] }],
                                  [403, { detail: "Refresh refused" }]]) {
              page.routes = (url, o) => url === "/api/upcoming/refresh" ? answer : routes(url, o);
              await page.run("refreshUpcoming()");
              await settle();
              const status = page.el("upcomingStatus");
              after.push({ list: page.el("matchList").innerHTML, count: page.el("listCount").textContent,
                           status: status.textContent, error: status.classList.contains("error"),
                           busy: page.el("refreshBtn").disabled, shown: page.run("state.current.home") });
            }
            return { before, after };""")
        self.assertIn('data-key="Leeds-Spurs"', r["before"]["list"])
        for after, message in zip(r["after"], ["Download failed: no network", "Refresh refused"]):
            with self.subTest(message=message):
                self.assertEqual(after["list"], r["before"]["list"])
                self.assertEqual(after["count"], r["before"]["count"])
                self.assertIn(message, after["status"])
                self.assertIn("still shows the round prepared 2026-11-13 09:00 UK", after["status"])
                self.assertTrue(after["error"])
                self.assertFalse(after["busy"])
                self.assertEqual(after["shown"], "Leeds")

    def test_failed_refresh_without_a_saved_round_does_not_claim_one(self):
        r = run_page("""
            page.routes = (url, o) => url === "/api/upcoming" ? [200, { status: "none", message: "No round yet." }]
              : url === "/api/upcoming/refresh" ? [200, { status: "error", message: "No article", matches: [] }]
              : routes(url, o);
            await page.run("switchTab('upcoming')");
            await page.run("refreshUpcoming()");
            return { status: page.el("upcomingStatus").textContent, list: page.el("matchList").innerHTML };""")
        self.assertEqual(r, {"status": "Refresh failed (No article).", "list": ""})

    def test_a_late_answer_does_not_replace_the_match_picked_since(self):
        r = run_page("""
            page.routes = (url, o) => url.startsWith("/api/match/") && !url.endsWith("/brief") ? null : routes(url, o);
            page.run("openPast(11)");
            page.run("openPast(12)");
            page.held("/api/match/12").respond(200, MATCH(12)); await settle();
            page.held("/api/match/11").respond(200, MATCH(11)); await settle();
            const pastThenPast = page.run("state.current.home");
            page.run("openPast(11)");
            await page.run("switchTab('upcoming')");             // opens the first upcoming fixture
            page.held("/api/match/11").respond(200, MATCH(11)); await settle();
            return { pastThenPast, pastThenUpcoming: page.run("state.current.home") };""")
        self.assertEqual(r, {"pastThenPast": "Home12", "pastThenUpcoming": "Leeds"})

    def test_the_upcoming_round_arriving_late_does_not_replace_past_matches(self):
        r = run_page("""
            page.routes = (url, o) => url === "/api/upcoming" ? null : routes(url, o);
            const going = page.run("switchTab('upcoming')");
            await page.run("switchTab('past')");
            page.held("/api/upcoming").respond(200, ROUND);
            await going;
            await settle();
            return { tab: page.run("state.tab"), list: page.el("matchList").innerHTML,
                     shown: page.run("state.current.home") };""")
        self.assertEqual(r["tab"], "past")
        self.assertIn('data-id="11"', r["list"])
        self.assertNotIn("data-key", r["list"])
        self.assertEqual(r["shown"], "Home11")

    def test_a_late_season_list_does_not_replace_the_season_picked_since(self):
        r = run_page("""
            page.routes = (url, o) => url.startsWith("/api/matches?") ? null : routes(url, o);
            page.el("season").value = "2022";
            const first = page.run("loadPast(true)");
            page.el("season").value = "2023";
            const second = page.run("loadPast(true)");
            page.held("/api/matches?season=2023").respond(200, [MATCH(31)]); await second;
            page.held("/api/matches?season=2022").respond(200, [MATCH(21)]); await first;
            return page.el("matchList").innerHTML;""")
        self.assertIn('data-id="31"', r)
        self.assertNotIn('data-id="21"', r)

    def test_arrow_keys_home_and_end_move_between_the_tabs(self):
        r = run_page("""
            const press = (id, key, modifiers) => {
              let prevented = false;
              for (const f of page.el(id).listeners.keydown || []) {
                f({ key, target: page.el(id), ...modifiers, preventDefault() { prevented = true; } });
              }
              return prevented;
            };
            const tabs = ["tabPast", "tabUpcoming"], steps = [];
            for (const [id, key, modifiers] of [["tabPast", "ArrowRight"], ["tabUpcoming", "ArrowRight"],
                                                ["tabPast", "ArrowLeft"], ["tabUpcoming", "Home"], ["tabPast", "End"],
                                                ["tabUpcoming", "a"], ["tabUpcoming", "ArrowLeft", { altKey: true }]]) {
              const prevented = press(id, key, modifiers);
              await settle();
              steps.push({ key, prevented, tab: page.run("state.tab"),
                           focus: page.document.activeElement && page.document.activeElement.id,
                           selected: tabs.map((t) => page.el(t).getAttribute("aria-selected")),
                           tabindex: tabs.map((t) => page.el(t).getAttribute("tabindex")),
                           panel: page.el("matchPanel").getAttribute("aria-labelledby") });
            }
            return steps;""")
        past = {"tab": "past", "focus": "tabPast", "selected": ["true", "false"], "tabindex": ["0", "-1"],
                "panel": "tabPast"}
        upcoming = {"tab": "upcoming", "focus": "tabUpcoming", "selected": ["false", "true"],
                    "tabindex": ["-1", "0"], "panel": "tabUpcoming"}
        self.assertEqual(len(r), 7)
        for step, want in zip(r, [upcoming, past, upcoming, past, upcoming, upcoming, upcoming]):
            with self.subTest(key=step["key"]):
                self.assertEqual({k: step[k] for k in want}, want)
        # other keys, and Alt+Left (the browser's Back), are left alone
        self.assertEqual([s["prevented"] for s in r], [True] * 5 + [False, False])

    def test_opening_a_match_is_announced_briefly(self):
        r = run_page("""
            const past = page.el("announce").textContent;          // init() opened match 11
            await page.run("switchTab('upcoming')");
            return { past, upcoming: page.el("announce").textContent };""")
        self.assertEqual(r, {"past": "Showing Home11 v Away11", "upcoming": "Showing Leeds v Spurs"})


if __name__ == "__main__":
    unittest.main()
