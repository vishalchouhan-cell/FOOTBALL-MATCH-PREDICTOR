// Simple shirt illustrations in club colours (no badges or official designs).
// pattern: plain | stripes | sleeves | hoops | halves.  c1 = main colour, c2 = second colour.
const TEAM_STYLE = {
  "Arsenal": { c1: "#DB0007", c2: "#FFFFFF", pattern: "sleeves", code: "ARS" },
  "Aston Villa": { c1: "#670E36", c2: "#95BFE5", pattern: "sleeves", code: "AVL" },
  "Birmingham": { c1: "#0000FF", c2: "#FFFFFF", pattern: "plain", code: "BIR" },
  "Blackburn": { c1: "#009EE0", c2: "#FFFFFF", pattern: "halves", code: "BLB" },
  "Bournemouth": { c1: "#DA291C", c2: "#111111", pattern: "stripes", code: "BOU" },
  "Brentford": { c1: "#E30613", c2: "#FFFFFF", pattern: "stripes", code: "BRE" },
  "Brighton": { c1: "#0057B8", c2: "#FFFFFF", pattern: "stripes", code: "BHA" },
  "Bristol City": { c1: "#E31B23", c2: "#FFFFFF", pattern: "plain", code: "BRC" },
  "Burnley": { c1: "#6C1D45", c2: "#99D6EA", pattern: "sleeves", code: "BUR" },
  "Cardiff": { c1: "#0070B5", c2: "#FFFFFF", pattern: "plain", code: "CAR" },
  "Charlton": { c1: "#D4021D", c2: "#FFFFFF", pattern: "plain", code: "CHA" },
  "Chelsea": { c1: "#034694", c2: "#034694", pattern: "plain", code: "CHE" },
  "Coventry": { c1: "#5BC2E7", c2: "#FFFFFF", pattern: "plain", code: "COV" },
  "Crystal Palace": { c1: "#1B458F", c2: "#C4122E", pattern: "stripes", code: "CRY" },
  "Derby": { c1: "#FFFFFF", c2: "#111111", pattern: "plain", code: "DER" },
  "Everton": { c1: "#003399", c2: "#003399", pattern: "plain", code: "EVE" },
  "Fulham": { c1: "#FFFFFF", c2: "#111111", pattern: "plain", code: "FUL" },
  "Hull": { c1: "#F5A12D", c2: "#111111", pattern: "stripes", code: "HUL" },
  "Ipswich": { c1: "#0044A9", c2: "#FFFFFF", pattern: "plain", code: "IPS" },
  "Leeds": { c1: "#FFFFFF", c2: "#1D428A", pattern: "plain", code: "LEE" },
  "Leicester": { c1: "#003090", c2: "#FDBE11", pattern: "plain", code: "LEI" },
  "Liverpool": { c1: "#C8102E", c2: "#C8102E", pattern: "plain", code: "LIV" },
  "Luton": { c1: "#F78F1E", c2: "#002D62", pattern: "plain", code: "LUT" },
  "Man City": { c1: "#6CABDD", c2: "#6CABDD", pattern: "plain", code: "MCI" },
  "Man United": { c1: "#DA291C", c2: "#DA291C", pattern: "plain", code: "MUN" },
  "Middlesbrough": { c1: "#E11B22", c2: "#FFFFFF", pattern: "plain", code: "MID" },
  "Millwall": { c1: "#001D5E", c2: "#FFFFFF", pattern: "plain", code: "MIL" },
  "Newcastle": { c1: "#241F20", c2: "#FFFFFF", pattern: "stripes", code: "NEW" },
  "Norwich": { c1: "#FFF200", c2: "#00A650", pattern: "plain", code: "NOR" },
  "Nott'm Forest": { c1: "#DD0000", c2: "#DD0000", pattern: "plain", code: "NFO" },
  "Portsmouth": { c1: "#001489", c2: "#FFFFFF", pattern: "plain", code: "POR" },
  "Preston": { c1: "#FFFFFF", c2: "#001B44", pattern: "plain", code: "PNE" },
  "QPR": { c1: "#1D5BA4", c2: "#FFFFFF", pattern: "hoops", code: "QPR" },
  "Sheffield United": { c1: "#EE2737", c2: "#FFFFFF", pattern: "stripes", code: "SHU" },
  "Sheffield Weds": { c1: "#0E00F7", c2: "#FFFFFF", pattern: "stripes", code: "SHW" },
  "Southampton": { c1: "#D71920", c2: "#FFFFFF", pattern: "stripes", code: "SOU" },
  "Stoke": { c1: "#E03A3E", c2: "#FFFFFF", pattern: "stripes", code: "STK" },
  "Sunderland": { c1: "#EB172B", c2: "#FFFFFF", pattern: "stripes", code: "SUN" },
  "Swansea": { c1: "#FFFFFF", c2: "#111111", pattern: "plain", code: "SWA" },
  "Tottenham": { c1: "#FFFFFF", c2: "#132257", pattern: "plain", code: "TOT" },
  "Watford": { c1: "#FBEE23", c2: "#111111", pattern: "plain", code: "WAT" },
  "West Brom": { c1: "#122F67", c2: "#FFFFFF", pattern: "stripes", code: "WBA" },
  "West Ham": { c1: "#7A263A", c2: "#1BB1E7", pattern: "sleeves", code: "WHU" },
  "Wolves": { c1: "#FDB913", c2: "#231F20", pattern: "plain", code: "WOL" },
  "Wrexham": { c1: "#D71920", c2: "#FFFFFF", pattern: "plain", code: "WRX" },
};

const SHIRT = {
  body: "M12 4 L16 2 Q20 5.5 24 2 L28 4 L29 15 L29 37 L11 37 L11 15 Z",
  left: "M12 4 L3 10 L7 17 L11 15 Z",
  right: "M28 4 L37 10 L33 17 L29 15 Z",
  outline: "M12 4 L16 2 Q20 5.5 24 2 L28 4 L37 10 L33 17 L29 15 L29 37 L11 37 L11 15 L7 17 L3 10 Z",
};
let kitCounter = 0;

// Names come from the API (player names from the LLM's reading of the news) and go into innerHTML, so
// escape them. Not called esc: script.js declares that name, and a second declaration would stop it loading.
const escapeMarkup = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function teamStyle(team) {
  return TEAM_STYLE[team] || { c1: "#8a948e", c2: "#FFFFFF", pattern: "plain", code: (team || "?").slice(0, 3).toUpperCase() };
}

function isLight(hex) {
  const n = parseInt(hex.slice(1), 16);
  const r = n >> 16, g = (n >> 8) & 255, b = n & 255;
  return 0.299 * r + 0.587 * g + 0.114 * b > 200;
}

// kitSVG(team, size, {missing, title}) -> inline SVG string
function kitSVG(team, size = 24, opts = {}) {
  const s = teamStyle(team);
  const id = `kit${++kitCounter}`;
  let pattern = "";
  if (s.pattern === "stripes") {
    pattern = [13.2, 17.6, 22, 26.4].map((x) => `<rect x="${x}" y="0" width="2.2" height="40" fill="${s.c2}"/>`).join("");
  } else if (s.pattern === "hoops") {
    pattern = [12, 20, 28].map((y) => `<rect x="0" y="${y}" width="40" height="4" fill="${s.c2}"/>`).join("");
  } else if (s.pattern === "halves") {
    pattern = `<rect x="20" y="0" width="20" height="40" fill="${s.c2}"/>`;
  }
  const sleeve = s.pattern === "sleeves" ? s.c2 : s.c1;
  const edge = isLight(s.c1) || isLight(sleeve) ? "#5b6660" : "rgba(0,0,0,.25)";
  const missing = opts.missing ? ` opacity="0.55"` : "";
  const dash = opts.missing ? ` stroke-dasharray="2.2 1.6" stroke="#ffffff" stroke-width="1.4"` : ` stroke="${edge}" stroke-width="0.9"`;
  const label = escapeMarkup(opts.title || team);
  const title = opts.title === false ? "" : `<title>${label}</title>`;
  return `<svg class="kit" width="${size}" height="${size}" viewBox="0 0 40 40" role="img" aria-label="${label}">${title}
    <defs><clipPath id="${id}"><path d="${SHIRT.body}"/></clipPath></defs>
    <g${missing}>
      <path d="${SHIRT.left}" fill="${sleeve}"/><path d="${SHIRT.right}" fill="${sleeve}"/>
      <path d="${SHIRT.body}" fill="${s.c1}"/>
      <g clip-path="url(#${id})">${pattern}</g>
    </g>
    <path d="${SHIRT.outline}" fill="none"${dash} stroke-linejoin="round"/>
  </svg>`;
}
