// Charts from artifact preview rows: pure scaling/layout plus an SVG builder. No libraries and no
// innerHTML: every label and value is set with textContent / setAttribute through
// createElementNS, because column names and cells come from the data (untrusted).

const SVG = "http://www.w3.org/2000/svg";
export const MAX_BAR_ROWS = 40;
export const MAX_SERIES = 4;
export const MAX_GROUPED_ROWS = 12;
const MAG_RATIO = 30; // grouped bars only when the series are within this factor of each other

// ---------- values ----------

// Number, or a plain numeric string (DECIMAL columns may arrive as strings). Else null.
export function toNumber(v) {
  if (typeof v === "number") return Number.isFinite(v) ? v : null;
  if (typeof v === "string" && /^\s*-?\d+(\.\d+)?([eE][+-]?\d+)?\s*$/.test(v)) return Number(v);
  return null;
}

const MONTHS = { jan: 1, feb: 2, mar: 3, apr: 4, may: 5, jun: 6, jul: 7, aug: 8, sep: 9, oct: 10, nov: 11, dec: 12 };

// Ordered period -> {key (sortable number), label, grain} or null. Understands ISO dates and
// timestamps, YYYY-MM, YYYY-Qn / Qn YYYY, "Jan 2017" and (only with `yearHint`) a bare year.
export function parsePeriod(v, { yearHint = false } = {}) {
  if (typeof v === "number" && yearHint && Number.isInteger(v) && v >= 1900 && v <= 2100) return { key: v * 10000, label: String(v), grain: "year" };
  if (typeof v !== "string") return null;
  const s = v.trim();
  let m;
  if ((m = /^(\d{4})-(\d{2})-(\d{2})(?:[T ].*)?$/.exec(s))) {
    const mo = Number(m[2]), d = Number(m[3]);
    if (mo < 1 || mo > 12 || d < 1 || d > 31) return null;
    return { key: Number(m[1]) * 10000 + mo * 100 + d, label: `${m[1]}-${m[2]}-${m[3]}`, grain: "day" };
  }
  if ((m = /^(\d{4})-(\d{2})$/.exec(s))) {
    const mo = Number(m[2]);
    return mo >= 1 && mo <= 12 ? { key: Number(m[1]) * 10000 + mo * 100, label: s, grain: "month" } : null;
  }
  if ((m = /^(\d{4})[-\s]?Q([1-4])$/i.exec(s)) || (m = /^Q([1-4])[-\s]?(\d{4})$/i.exec(s))) {
    const [y, q] = /^\d{4}/.test(s) ? [m[1], m[2]] : [m[2], m[1]];
    return { key: Number(y) * 10000 + Number(q) * 300, label: `${y} Q${q}`, grain: "quarter" };
  }
  if ((m = /^([A-Za-z]{3})[a-z]*\.?\s+(\d{4})$/.exec(s)) && MONTHS[m[1].toLowerCase()]) {
    const mo = MONTHS[m[1].toLowerCase()];
    return { key: Number(m[2]) * 10000 + mo * 100, label: `${m[1]} ${m[2]}`, grain: "month" };
  }
  if (yearHint && /^\d{4}$/.test(s) && Number(s) >= 1900 && Number(s) <= 2100) return { key: Number(s) * 10000, label: s, grain: "year" };
  return null;
}

const YEAR_NAME = /(^|[_\s])(year|yr|period|month|quarter|date|day|week)s?($|[_\s])/i;

// ---------- ticks ----------

// "Nice" axis: step is 1, 2 or 5 times a power of ten. Returns {min, max, step, ticks}, with min <=
// data min and max >= data max. A flat range is widened so the scale never collapses.
export function niceTicks(lo, hi, count = 5) {
  let a = Number.isFinite(lo) ? lo : 0, b = Number.isFinite(hi) ? hi : 1;
  if (a > b) [a, b] = [b, a];
  if (a === b) { const pad = Math.abs(a) > 0 ? Math.abs(a) * 0.1 : 1; a -= a === 0 ? 0 : pad; b += pad; }
  const raw = (b - a) / Math.max(1, count);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;
  const min = Math.floor(a / step + 1e-9) * step, max = Math.ceil(b / step - 1e-9) * step;
  const ticks = [];
  const decimals = Math.max(0, -Math.floor(Math.log10(step)) + 1);
  for (let v = min, i = 0; v <= max + step / 2 && i < 100; v += step, i++) ticks.push(Number(v.toFixed(decimals)));
  return { min: ticks[0], max: ticks[ticks.length - 1], step, ticks };
}

export function formatTick(v, step = 1) {
  const abs = Math.abs(v);
  if (abs >= 1e9) return `${trim(v / 1e9)}B`;
  if (abs >= 1e6) return `${trim(v / 1e6)}M`;
  if (abs >= 1e4) return `${trim(v / 1e3)}k`;
  const dec = step >= 1 ? 0 : Math.min(4, Math.ceil(-Math.log10(step)));
  return v.toLocaleString("en-US", { maximumFractionDigits: dec });
}
const trim = (n) => String(Number(n.toFixed(2)));

export function formatValue(v) {
  if (v == null) return "n/a";
  return v.toLocaleString("en-US", { maximumFractionDigits: 2 });
}

// Unit suffix inferred from the column name (`avg_days`, `share_pct`); "" when unknown.
export function unitOf(name) {
  const n = String(name ?? "").toLowerCase();
  if (/(^|_)(pct|percent|percentage)($|_)/.test(n)) return "%";
  if (/(^|_)days?($|_)/.test(n)) return "days";
  if (/(^|_)(ms|millis)($|_)/.test(n)) return "ms";
  if (/(^|_)(usd)($|_)/.test(n)) return "USD";
  if (/(^|_)(brl)($|_)/.test(n)) return "BRL";
  return "";
}

export const humanize = (name) => String(name ?? "").replace(/[_-]+/g, " ").trim();

// ---------- chart choice ----------

// Decide what to draw for a result. Returns {type: "line" | "bar" | "grouped" | "table", reason, ...model}.
// - first column is a date/period and there is a numeric column  -> line (one line per numeric column)
// - category + exactly one numeric column                        -> bar
// - category + 2..4 numeric columns of similar size, <= 12 rows  -> grouped bars
// - anything else (one row, no numbers, many rows, scatter)       -> table
export function chooseChart(columns, rows) {
  const cols = Array.isArray(columns) ? columns.map(String) : [];
  const data = Array.isArray(rows) ? rows.filter(Array.isArray) : [];
  const table = (reason) => ({ type: "table", reason });
  if (cols.length < 2) return table("needs a label column and a number column");
  if (data.length < 2) return table("one row is not worth a chart");
  const col = (i) => data.map((r) => r[i]);
  const numeric = (i) => { const vals = col(i).filter((v) => v != null); return vals.length > 0 && vals.every((v) => toNumber(v) != null); };
  const numCols = [];
  for (let i = 1; i < cols.length; i++) if (numeric(i)) numCols.push(i);
  if (!numCols.length) return table("no numeric column");
  const first = col(0);
  if (first.some((v) => v == null)) return table("the label column has gaps");

  const hint = YEAR_NAME.test(cols[0]);
  const periods = first.map((v) => parsePeriod(v, { yearHint: hint }));
  const temporal = periods.every(Boolean);
  const labelsNumeric = first.every((v) => toNumber(v) != null);
  if (temporal) {
    const series = numCols.slice(0, MAX_SERIES);
    const order = periods.map((p, i) => [p.key, i]).sort((a, b) => a[0] - b[0]).map(([, i]) => i);
    return model("line", "the first column is an ordered period", cols, data, 0, series, order, periods.map((p) => p.label));
  }
  if (labelsNumeric && numCols.length) return table("both axes are numbers: a table is clearer than a guessed scatter");
  if (data.length > MAX_BAR_ROWS) return table(`more than ${MAX_BAR_ROWS} categories`);
  const labels = first.map(String);
  if (numCols.length === 1) return model("bar", "one category column and one number column", cols, data, 0, numCols, data.map((_, i) => i), labels);
  const series = numCols.slice(0, MAX_SERIES);
  if (data.length <= MAX_GROUPED_ROWS) {
    const maxima = series.map((i) => Math.max(...col(i).map((v) => Math.abs(toNumber(v) ?? 0))));
    const pos = maxima.filter((m) => m > 0);
    if (!pos.length || Math.max(...pos) / Math.min(...pos) <= MAG_RATIO) return model("grouped", "several numbers of similar size per category", cols, data, 0, series, data.map((_, i) => i), labels);
  }
  return model("bar", "series differ too much in size to share an axis: the first number column is drawn", cols, data, 0, numCols.slice(0, 1), data.map((_, i) => i), labels);
}

function model(type, reason, cols, data, labelCol, seriesCols, order, labels) {
  return {
    type, reason, labelColumn: cols[labelCol], xLabel: humanize(cols[labelCol]),
    categories: order.map((i) => ({ label: labels[i], row: i })),
    series: seriesCols.map((c) => ({ name: cols[c], label: humanize(cols[c]), unit: unitOf(cols[c]), values: order.map((i) => toNumber(data[i][c])) })),
    yLabel: seriesCols.length === 1 ? [humanize(cols[seriesCols[0]]), unitOf(cols[seriesCols[0]])].filter(Boolean).join(" · ") : seriesCols.map((c) => humanize(cols[c])).join(", "),
  };
}

// ---------- layout (pure) ----------

const M = { top: 24, right: 20, bottom: 54, left: 8 };
const CH = 6.7; // average glyph width at 12 px, for label margins

export const clipLabel = (s, n = 22) => (String(s).length > n ? `${String(s).slice(0, n - 1)}…` : String(s));

// Geometry for a model at a given size. Bars: horizontal for long labels or many rows, else
// vertical. Returns {orient, plot, ticks, cats, marks | lines, scale}.
export function layoutChart(m, { width = 640, height = null } = {}) {
  const all = m.series.flatMap((s) => s.values).filter((v) => v != null);
  const barLike = m.type === "bar" || m.type === "grouped";
  const lo = Math.min(...all, barLike ? 0 : Infinity), hi = Math.max(...all, barLike ? 0 : -Infinity);
  const lineZero = m.type === "line" && Math.min(...all) >= 0 && Math.min(...all) <= Math.max(...all) * 0.5;
  const scale = niceTicks(lineZero ? Math.min(0, lo) : lo, hi, 5);
  const n = m.categories.length;
  const longest = Math.max(...m.categories.map((c) => clipLabel(c.label).length));
  const horizontal = barLike && (n > 8 || longest * CH > (width - 60) / Math.max(1, n) * 0.9);
  const tickW = Math.max(...scale.ticks.map((t) => formatTick(t, scale.step).length)) * CH + 10;
  const left = horizontal ? Math.min(width * 0.4, longest * CH + 14) : tickW + M.left;
  const h = height ?? (horizontal ? Math.max(180, Math.min(520, n * (m.type === "grouped" ? 18 * m.series.length + 10 : 28) + M.top + M.bottom)) : Math.round(Math.max(220, Math.min(340, width * 0.46))));
  const plot = { x: left, y: M.top, w: Math.max(40, width - left - M.right), h: h - M.top - M.bottom };
  const pos = (v) => (horizontal ? plot.x + ((v - scale.min) / (scale.max - scale.min)) * plot.w : plot.y + plot.h - ((v - scale.min) / (scale.max - scale.min)) * plot.h);
  const ticks = scale.ticks.map((t) => ({ value: t, pos: pos(t), label: formatTick(t, scale.step) }));
  const bandLen = (horizontal ? plot.h : plot.w) / n;
  const cats = m.categories.map((c, i) => ({ ...c, pos: (horizontal ? plot.y : plot.x) + bandLen * (i + 0.5), shown: clipLabel(c.label, horizontal ? Math.max(6, Math.floor((left - 14) / CH)) : 22) }));
  const out = { orient: horizontal ? "h" : "v", width, height: h, plot, ticks, cats, scale, zero: pos(Math.max(scale.min, Math.min(0, scale.max))) };
  if (barLike) {
    const k = m.series.length, gap = Math.min(10, bandLen * 0.2), inner = Math.max(2, (bandLen - gap) / k);
    const bar = Math.max(2, Math.min(inner - (k > 1 ? 2 : 0), 56));
    out.marks = [];
    m.series.forEach((s, si) => s.values.forEach((v, i) => {
      if (v == null) return;
      const start = (horizontal ? plot.y : plot.x) + bandLen * i + (bandLen - bar * k - (k > 1 ? 2 * (k - 1) : 0)) / 2 + si * (bar + 2);
      const a = out.zero, b = pos(v);
      out.marks.push(horizontal
        ? { series: si, i, row: m.categories[i].row, value: v, x: Math.min(a, b), y: start, w: Math.max(1, Math.abs(b - a)), h: bar }
        : { series: si, i, row: m.categories[i].row, value: v, x: start, y: Math.min(a, b), w: bar, h: Math.max(1, Math.abs(b - a)) });
    }));
  } else {
    // Inset so the first and last labels (centred under their points) stay inside the svg.
    const inset = Math.min(28, plot.w / 6);
    const xAt = (i) => (n === 1 ? plot.x + plot.w / 2 : plot.x + inset + ((plot.w - 2 * inset) * i) / (n - 1));
    out.lines = m.series.map((s, si) => {
      const pts = [];
      s.values.forEach((v, i) => { if (v != null) pts.push({ i, row: m.categories[i].row, value: v, x: xAt(i), y: pos(v) }); });
      return { series: si, points: pts };
    });
    out.cats = m.categories.map((c, i) => ({ ...c, pos: xAt(i), shown: clipLabel(c.label, 12) }));
  }
  return out;
}

// Which category labels to print so they do not overlap.
export function labelStride(count, room, charLen = 7) {
  const per = Math.max(1, Math.floor(room / (charLen * CH + 6)));
  return Math.max(1, Math.ceil(count / per));
}

// ---------- SVG ----------

const MARKERS = ["circle", "square", "diamond", "triangle"];

function el(doc, name, attrs = {}, text) {
  const e = doc.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, String(v));
  if (text != null) e.textContent = text;
  return e;
}

function marker(doc, kind, x, y, r, attrs) {
  if (kind === "square") return el(doc, "rect", { x: x - r, y: y - r, width: 2 * r, height: 2 * r, ...attrs });
  if (kind === "diamond") return el(doc, "path", { d: `M${x} ${y - r * 1.3}L${x + r * 1.3} ${y}L${x} ${y + r * 1.3}L${x - r * 1.3} ${y}Z`, ...attrs });
  if (kind === "triangle") return el(doc, "path", { d: `M${x} ${y - r * 1.25}L${x + r * 1.2} ${y + r}L${x - r * 1.2} ${y + r}Z`, ...attrs });
  return el(doc, "circle", { cx: x, cy: y, r, ...attrs });
}

const describe = (m) => {
  const names = m.series.map((s) => s.label).join(", ");
  const kind = m.type === "line" ? "Line chart" : m.type === "grouped" ? "Grouped bar chart" : "Bar chart";
  const first = m.categories[0]?.label, last = m.categories.at(-1)?.label;
  return `${kind} of ${names} by ${m.xLabel}, ${m.categories.length} values from ${first} to ${last}.`;
};

let uid = 0;

// Builds the <svg>. Series colours come from CSS custom properties (--chart-1..4); marks also
// differ in shape (lines) or order (bars), so colour is never the only cue.
export function buildSvg(doc, m, { width = 640, height = null } = {}) {
  const L = layoutChart(m, { width, height });
  const id = `ch${++uid}`;
  const svg = el(doc, "svg", { class: "chart__svg", viewBox: `0 0 ${L.width} ${L.height}`, width: L.width, height: L.height, role: "img", "aria-labelledby": `${id}-t ${id}-d` });
  svg.append(el(doc, "title", { id: `${id}-t` }, `${m.type === "line" ? "Line" : m.type === "grouped" ? "Grouped bar" : "Bar"} chart: ${m.yLabel} by ${m.xLabel}`));
  svg.append(el(doc, "desc", { id: `${id}-d` }, describe(m)));
  const g = (cls) => { const e = el(doc, "g", { class: cls }); svg.append(e); return e; };
  const grid = g("chart__grid"), axis = g("chart__axis"), marks = g("chart__marks");
  const { plot } = L;
  for (const t of L.ticks) {
    if (L.orient === "h") {
      grid.append(el(doc, "line", { x1: t.pos, x2: t.pos, y1: plot.y, y2: plot.y + plot.h, class: t.value === 0 ? "chart__zero" : null }));
      axis.append(el(doc, "text", { x: t.pos, y: plot.y + plot.h + 16, "text-anchor": "middle" }, t.label));
    } else {
      grid.append(el(doc, "line", { x1: plot.x, x2: plot.x + plot.w, y1: t.pos, y2: t.pos, class: t.value === 0 ? "chart__zero" : null }));
      axis.append(el(doc, "text", { x: plot.x - 6, y: t.pos + 4, "text-anchor": "end" }, t.label));
    }
  }
  const stride = L.orient === "h" ? 1 : labelStride(L.cats.length, plot.w, Math.max(...L.cats.map((c) => c.shown.length)));
  L.cats.forEach((c, i) => {
    if (i % stride) return;
    const t = L.orient === "h"
      ? el(doc, "text", { x: plot.x - 8, y: c.pos + 4, "text-anchor": "end" }, c.shown)
      : el(doc, "text", { x: c.pos, y: plot.y + plot.h + 16, "text-anchor": "middle" }, c.shown);
    if (c.shown !== c.label) t.append(el(doc, "title", {}, c.label));
    axis.append(t);
  });
  // Axis titles: the value axis carries the series name (and unit), the other one the label column.
  const valueTitle = m.yLabel, catTitle = m.xLabel;
  axis.append(el(doc, "text", { class: "chart__axis-title", x: 4, y: 12, "text-anchor": "start" }, L.orient === "h" ? catTitle : valueTitle));
  axis.append(el(doc, "text", { class: "chart__axis-title", x: plot.x + plot.w / 2, y: L.height - 6, "text-anchor": "middle" }, L.orient === "h" ? valueTitle : catTitle));
  const tip = (si, i, v) => `${m.categories[i].label}: ${formatValue(v)}${m.series[si].unit ? ` ${m.series[si].unit}` : ""}${m.series.length > 1 ? ` (${m.series[si].label})` : ""}`;
  if (L.marks) {
    for (const k of L.marks) {
      const r = el(doc, "rect", { x: k.x, y: k.y, width: k.w, height: k.h, rx: 2, class: `chart__bar s${k.series + 1}`, "data-row": k.row, "data-series": k.series });
      r.append(el(doc, "title", {}, tip(k.series, k.i, k.value)));
      marks.append(r);
    }
  } else {
    for (const ln of L.lines) {
      if (ln.points.length > 1) marks.append(el(doc, "path", { d: ln.points.map((p, j) => `${j ? "L" : "M"}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(""), class: `chart__line s${ln.series + 1}`, fill: "none" }));
      for (const p of ln.points) {
        const dot = marker(doc, MARKERS[ln.series % MARKERS.length], p.x, p.y, L.cats.length > 24 ? 2.2 : 3.6, { class: `chart__dot s${ln.series + 1}`, "data-row": p.row, "data-series": ln.series });
        dot.append(el(doc, "title", {}, tip(ln.series, p.i, p.value)));
        marks.append(dot);
      }
    }
  }
  return svg;
}

// Axis titles as HTML around the svg keep them selectable and out of the viewBox math.
// Returns a <div class="chart"> with a header (title, legend, view-as-table toggle), the svg, and
// the optional table (from `makeTable()`) shown instead when the toggle is on. No caption below.
export function renderChart(doc, m, { width = 640, makeTable = null, title = "", extra = null } = {}) {
  const root = doc.createElement("div");
  root.className = `chart chart--${m.type}`;
  const head = doc.createElement("div");
  head.className = "chart__head";
  const h = doc.createElement("p");
  h.className = "chart__title";
  h.textContent = title || `${m.yLabel} by ${m.xLabel}`;
  head.append(h);
  if (extra) head.append(extra);
  const view = doc.createElement("div");
  view.className = "chart__view";
  view.append(buildSvg(doc, m, { width }));
  if (m.series.length > 1) {
    const lg = doc.createElement("ul");
    lg.className = "chart__legend";
    lg.setAttribute("aria-label", "Series");
    m.series.forEach((s, i) => {
      const li = doc.createElement("li");
      const sw = doc.createElementNS(SVG, "svg");
      sw.setAttribute("width", "14"); sw.setAttribute("height", "14"); sw.setAttribute("viewBox", "0 0 14 14"); sw.setAttribute("aria-hidden", "true");
      sw.append(m.type === "line" ? marker(doc, MARKERS[i % MARKERS.length], 7, 7, 4.2, { class: `chart__dot s${i + 1}` }) : el(doc, "rect", { x: 1, y: 1, width: 12, height: 12, rx: 3, class: `chart__bar s${i + 1}` }));
      li.append(sw, doc.createTextNode(s.label + (s.unit ? ` (${s.unit})` : "")));
      lg.append(li);
    });
    head.append(lg);
  }
  if (makeTable) {
    const btn = doc.createElement("button");
    btn.type = "button";
    btn.className = "btn btn--secondary btn--sm chart__toggle";
    btn.setAttribute("aria-pressed", "false");
    btn.textContent = "Data table";
    const tableBox = doc.createElement("div");
    tableBox.className = "chart__table";
    tableBox.hidden = true;
    btn.addEventListener("click", () => {
      const on = btn.getAttribute("aria-pressed") !== "true";
      btn.setAttribute("aria-pressed", String(on));
      if (on && !tableBox.firstChild) tableBox.append(makeTable());
      tableBox.hidden = !on;
      view.hidden = on;
    });
    head.append(btn);
    root.append(head, view, tableBox);
  } else root.append(head, view);
  return root;
}

// Marks (and table rows) of the rows in `rows` get the `is-evidence` class; all others lose it.
export function highlightRows(root, rows) {
  const want = new Set([...rows].map(String));
  root.querySelectorAll("[data-row]").forEach((n) => n.classList.toggle("is-evidence", want.has(n.getAttribute("data-row"))));
}
