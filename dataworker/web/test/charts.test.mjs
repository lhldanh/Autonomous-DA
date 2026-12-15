import test from "node:test";
import assert from "node:assert/strict";
import { toNumber, parsePeriod, niceTicks, formatTick, chooseChart, layoutChart, buildSvg, renderChart, highlightRows, unitOf, labelStride } from "../charts.js";
import { doc, inspect } from "./fakedom.mjs";

const ALLOWED_SVG = new Set(["svg", "title", "desc", "g", "line", "text", "rect", "path", "circle", "div", "p", "ul", "li", "button"]);

test("toNumber accepts numbers and plain numeric strings only", () => {
  assert.equal(toNumber(4.5), 4.5);
  assert.equal(toNumber("12.50"), 12.5);
  assert.equal(toNumber(" -3 "), -3);
  assert.equal(toNumber("1e3"), 1000);
  for (const v of ["", "abc", "1,000", "12abc", null, undefined, NaN, Infinity, true, {}, []]) assert.equal(toNumber(v), null, String(v));
});

test("parsePeriod reads dates, months, quarters and (with a hint) years", () => {
  assert.equal(parsePeriod("2017-03-05T10:00:00Z").grain, "day");
  assert.equal(parsePeriod("2017-03").grain, "month");
  assert.equal(parsePeriod("2017-Q2").label, "2017 Q2");
  assert.equal(parsePeriod("Q3 2017").label, "2017 Q3");
  assert.equal(parsePeriod("Mar 2017").grain, "month");
  assert.equal(parsePeriod(2017), null);
  assert.equal(parsePeriod(2017, { yearHint: true }).grain, "year");
  assert.equal(parsePeriod("2017", { yearHint: true }).grain, "year");
  assert.equal(parsePeriod("2017"), null);
  for (const bad of ["2017-13", "2017-02-31x", "delivered", "", "Q5 2017", null, {}]) assert.equal(parsePeriod(bad), null, String(bad));
  assert.ok(parsePeriod("2017-02").key < parsePeriod("2017-10").key);
  assert.ok(parsePeriod("2017-Q4").key > parsePeriod("2017-Q1").key);
});

test("niceTicks: round steps that cover the data", () => {
  const t = niceTicks(0, 7544, 5);
  assert.deepEqual(t.ticks, [0, 2000, 4000, 6000, 8000]);
  assert.equal(t.step, 2000);
  assert.ok(t.min <= 0 && t.max >= 7544);
  const frac = niceTicks(2.28, 4.29, 5);
  assert.ok(frac.min <= 2.28 && frac.max >= 4.29);
  assert.ok(frac.ticks.every((v, i, a) => i === 0 || Math.abs(v - a[i - 1] - frac.step) < 1e-9));
  const neg = niceTicks(-30, 120, 5);
  assert.ok(neg.ticks.includes(0) && neg.min <= -30 && neg.max >= 120);
  const flat = niceTicks(5, 5);
  assert.ok(flat.min < 5 && flat.max > 5 && flat.ticks.length >= 2);
  const zero = niceTicks(0, 0);
  assert.ok(zero.max > zero.min);
  assert.ok(niceTicks(1e9, 3e9).ticks.length <= 12);
  assert.deepEqual(niceTicks(0, 1, 5).ticks, [0, 0.2, 0.4, 0.6, 0.8, 1]);
});

test("tick labels are compact and unit hints come from names", () => {
  assert.equal(formatTick(2000000), "2M");
  assert.equal(formatTick(15000), "15k");
  assert.equal(formatTick(0.5, 0.1), "0.5");
  assert.equal(formatTick(800), "800");
  assert.equal(unitOf("avg_days"), "days");
  assert.equal(unitOf("share_pct"), "%");
  assert.equal(unitOf("orders"), "");
});

const monthly = [["2017-01", 800], ["2017-02", 1780], ["2017-03", 2682]];

test("chart type: ordered period first column -> line (sorted by period)", () => {
  const m = chooseChart(["month", "orders"], [["2017-03", 3], ["2017-01", 1], ["2017-02", 2]]);
  assert.equal(m.type, "line");
  assert.deepEqual(m.categories.map((c) => c.label), ["2017-01", "2017-02", "2017-03"]);
  assert.deepEqual(m.series[0].values, [1, 2, 3]);
  assert.deepEqual(m.categories.map((c) => c.row), [1, 2, 0]); // keeps the source row for evidence
  assert.equal(chooseChart(["order_date", "n"], [["2017-01-01", 1], ["2017-01-02", 2]]).type, "line");
  assert.equal(chooseChart(["quarter", "rev"], [["2017-Q1", 1], ["2017-Q2", 2]]).type, "line");
  assert.equal(chooseChart(["year", "rev"], [[2016, 1], [2017, 2]]).type, "line");
  assert.equal(chooseChart(["id", "rev"], [[2016, 1], [2017, 2]]).type, "table", "bare numbers without a period name are not a time axis");
  const multi = chooseChart(["month", "a", "b"], [["2017-01", 1, 2], ["2017-02", 2, 3]]);
  assert.equal(multi.type, "line");
  assert.equal(multi.series.length, 2);
});

test("chart type: category + one number -> bar; numeric strings count as numbers", () => {
  const m = chooseChart(["status", "orders"], [["delivered", "38400.5"], ["shipped", 520]]);
  assert.equal(m.type, "bar");
  assert.deepEqual(m.series[0].values, [38400.5, 520]);
  assert.equal(m.xLabel, "status");
});

test("chart type: small multi-series of similar size -> grouped; very different sizes -> bar of the first", () => {
  const g = chooseChart(["category", "orders_2016", "orders_2017"], [["a", 233, 3598], ["b", 156, 3128]]);
  assert.equal(g.type, "grouped");
  assert.equal(g.series.length, 2);
  const mixed = chooseChart(["delivery", "orders", "avg_score"], [["late", 7800, 2.57], ["on_time", 88000, 4.29]]);
  assert.equal(mixed.type, "bar");
  assert.equal(mixed.series.length, 1);
  assert.equal(mixed.series[0].name, "orders");
  const wide = Array.from({ length: 13 }, (_, i) => [`c${i}`, i + 1, i + 2]);
  assert.equal(chooseChart(["c", "x", "y"], wide).type, "bar", "more than 12 categories is not grouped");
});

test("chart type: falls back to a table", () => {
  assert.equal(chooseChart(["x"], [[1], [2]]).type, "table");
  assert.equal(chooseChart(["a", "b"], [["x", 1]]).type, "table", "one row");
  assert.equal(chooseChart(["a", "b"], []).type, "table");
  assert.equal(chooseChart(["a", "b"], [["x", "y"], ["z", "w"]]).type, "table", "no numeric column");
  assert.equal(chooseChart(["a", "b"], [[1, 2], [3, 4]]).type, "table", "number vs number");
  assert.equal(chooseChart(["a", "b"], [[null, 2], ["x", 4]]).type, "table", "gaps in labels");
  assert.equal(chooseChart(["a", "b"], Array.from({ length: 41 }, (_, i) => [`c${i}`, i])).type, "table", "too many bars");
  assert.equal(chooseChart(null, null).type, "table");
  assert.ok(chooseChart(["a", "b"], [["x", "y"], ["z", "w"]]).reason);
});

test("layout: bars start at zero and stay inside the plot; longer values are longer", () => {
  const m = chooseChart(["status", "orders"], [["delivered", 38400], ["shipped", 520], ["canceled", 330]]);
  const L = layoutChart(m, { width: 640 });
  assert.equal(L.marks.length, 3);
  for (const k of L.marks) {
    assert.ok(k.x >= L.plot.x - 0.01 && k.x + k.w <= L.plot.x + L.plot.w + 0.01, "x in plot");
    assert.ok(k.y >= L.plot.y - 0.01 && k.y + k.h <= L.plot.y + L.plot.h + 0.01, "y in plot");
  }
  const byRow = Object.fromEntries(L.marks.map((k) => [k.row, k]));
  const size = L.orient === "h" ? (k) => k.w : (k) => k.h;
  assert.ok(size(byRow[0]) > size(byRow[1]) && size(byRow[1]) > size(byRow[2]));
  assert.ok(L.ticks[0].value <= 0 && L.ticks.at(-1).value >= 38400);
});

test("layout: long labels or many rows use horizontal bars; negatives straddle the zero line", () => {
  const many = chooseChart(["c", "n"], Array.from({ length: 12 }, (_, i) => [`category number ${i}`, i + 1]));
  assert.equal(layoutChart(many, { width: 640 }).orient, "h");
  const few = chooseChart(["c", "n"], [["a", 1], ["b", 2], ["c", 3]]);
  assert.equal(layoutChart(few, { width: 640 }).orient, "v");
  const neg = chooseChart(["c", "n"], [["up", 50], ["down", -20]]);
  const L = layoutChart(neg, { width: 640 });
  const [up, down] = [L.marks.find((k) => k.row === 0), L.marks.find((k) => k.row === 1)];
  assert.ok(up.y + up.h <= L.zero + 0.01 && down.y >= L.zero - 0.01);
});

test("layout: line points are ordered left to right inside the plot; one point does not divide by zero", () => {
  const m = chooseChart(["month", "orders"], monthly);
  const L = layoutChart(m, { width: 500 });
  const pts = L.lines[0].points;
  assert.equal(pts.length, 3);
  assert.ok(pts[0].x < pts[1].x && pts[1].x < pts[2].x);
  assert.ok(pts[2].y < pts[0].y, "larger values are higher up");
  for (const p of pts) assert.ok(Number.isFinite(p.x) && Number.isFinite(p.y));
  const one = layoutChart({ ...m, categories: [m.categories[0]], series: [{ ...m.series[0], values: [5] }] }, { width: 500 });
  assert.ok(Number.isFinite(one.lines[0].points[0].x));
  assert.ok(labelStride(12, 400, 7) >= 1);
});

test("svg: accessible title/desc, tooltips, only svg tags, no scripts", () => {
  const m = chooseChart(["month", "orders"], monthly);
  const svg = buildSvg(doc, m, { width: 520 });
  assert.equal(svg.tag, "svg");
  assert.equal(svg.attrs.role, "img");
  const [t, d] = svg.children;
  assert.equal(t.tag, "title"); assert.equal(d.tag, "desc");
  assert.equal(svg.attrs["aria-labelledby"], `${t.attrs.id} ${d.attrs.id}`);
  assert.match(t.textContent, /Line chart: orders by month/);
  assert.match(d.textContent, /3 values from 2017-01 to 2017-03/);
  const tips = svg.find((n) => n.tag === "title" && n !== t).map((n) => n.textContent);
  assert.ok(tips.includes("2017-02: 1,780"));
  assert.ok(inspect(svg).tags.has("path"));
});

test("xss: <script> and onerror in labels, series names and cells stay text", () => {
  const evil = `<script>alert(1)</script>`;
  const img = `<img src=x onerror=alert(1)>`;
  const m = chooseChart([img, `n"><script>`], [[evil, 3], [`"><svg onload=alert(1)>`, 5], [img, 9]]);
  assert.equal(m.type, "bar");
  const el = renderChart(doc, m, { width: 480, makeTable: () => doc.createElement("table"), title: evil, extra: null });
  const seen = inspect(el);
  for (const t of seen.tags) assert.ok(ALLOWED_SVG.has(t), `unexpected element <${t}>`);
  assert.ok(![...seen.attrNames].some((a) => /^on/i.test(a)), "no event-handler attributes");
  assert.ok(seen.text.includes("<script>alert(1)</script>"), "the hostile text is shown as text");
  assert.ok(seen.text.includes("onerror=alert(1)"));
  // attribute values that carry data (aria-label/titles) never leak into a tag name or style
  assert.ok(![...seen.attrNames].includes("style"));
});

test("xss: a hostile period or number column cannot become markup either", () => {
  const m = chooseChart(["month", "n"], [["2017-01", 1], ["2017-02", "<b>x</b>"]]);
  assert.equal(m.type, "table", "a non-numeric cell disqualifies the column");
  const g = chooseChart(["<img onerror=1>", "a", "b"], [["x", 1, 2], ["y", 2, 3]]);
  const el = renderChart(doc, g, { width: 400 });
  const seen = inspect(el);
  assert.ok(seen.text.includes("<img onerror=1>"));
  for (const t of seen.tags) assert.ok(ALLOWED_SVG.has(t));
});

test("legend and data-table toggle exist for multi-series; chart has no caption element", () => {
  const g = chooseChart(["category", "a", "b"], [["x", 1, 2], ["y", 2, 3]]);
  const el = renderChart(doc, g, { width: 400, makeTable: () => doc.createElement("table") });
  const seen = inspect(el);
  assert.ok(seen.tags.has("ul") && seen.tags.has("button"));
  assert.ok(!seen.tags.has("figcaption") && !seen.tags.has("caption"));
  const btn = el.find((n) => n.tag === "button")[0];
  assert.equal(btn.attrs["aria-pressed"], "false");
});

test("highlightRows toggles is-evidence by data-row", () => {
  const calls = [];
  const node = (row) => ({ getAttribute: () => row, classList: { toggle: (c, on) => calls.push([row, c, on]) } });
  const root = { querySelectorAll: () => [node("0"), node("1"), node("2")] };
  highlightRows(root, [1, "2"]);
  assert.deepEqual(calls, [["0", "is-evidence", false], ["1", "is-evidence", true], ["2", "is-evidence", true]]);
});
