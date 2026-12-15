import test from "node:test";
import assert from "node:assert/strict";
import { splitSentences, citationsOf, numbersOf, matchRows, figureMatches, coverageOf, stepArtifactsOf } from "../evidence.js";
import { parseInline, markdownToDOM } from "../render.js";
import { doc, inspect, El } from "./fakedom.mjs";

const nodes = (s) => parseInline(s);
const A = "art-5f0a1c7e2b9d4a63";
const B = "art-8d21e6c04b7f1a95";

test("splitSentences keeps decimals and code spans whole", () => {
  const segs = splitSentences(nodes(`Scores are 4.29 and 2.57 (\`${A}\`). Late orders are fewer. See e.g. the table.`));
  assert.equal(segs.length, 3);
  assert.deepEqual(citationsOf(segs[0]), [A]);
  assert.deepEqual(citationsOf(segs[1]), []);
  assert.equal(splitSentences(nodes("one sentence only")).length, 1);
  assert.deepEqual(splitSentences([]), []);
});

test("citationsOf: art ids in code spans, artifact: links, and step ids via the map", () => {
  const segs = splitSentences(nodes(`Total is 5 ([the result](artifact:${B})) and more (\`${A}\`) plus step \`s1\` and \`s9\`.`));
  assert.deepEqual(citationsOf(segs[0], { s1: "art-aaaaaa1111" }), [B, A, "art-aaaaaa1111"]);
  assert.deepEqual(citationsOf(nodes("`art-short`"), {}), []);
  assert.deepEqual(citationsOf(nodes("`constructor` `__proto__`"), {}), [], "object prototype keys are not step ids");
});

test("numbersOf: formats, percent, suffixes; ignores ids, years and tiny integers", () => {
  const fig = (s) => numbersOf(nodes(s));
  assert.deepEqual(fig("revenue was R$ 6,921,000.").map((f) => f.value), [6921000]);
  assert.deepEqual(fig("average 4.29 vs 2.57").map((f) => [f.value, f.decimals]), [[4.29, 2], [2.57, 2]]);
  assert.equal(fig("share was 12.5%")[0].percent, true);
  assert.equal(fig("about 6.9M orders")[0].value, 6900000);
  assert.deepEqual(fig(`in 2017 over 3 days for step 1 (\`${A}\`)`), [], "years, small ints and code spans are not figures");
  assert.equal(fig("10 orders")[0].value, 10);
  assert.equal(fig("**88,000** orders")[0].value, 88000);
  assert.deepEqual(fig("a [link](artifact:art-123456abcdef) 99"), [{ value: 99, decimals: 0, percent: false, scale: 1, raw: "99" }]);
});

test("figureMatches: rounding, percent as fraction, suffix tolerance, numeric strings", () => {
  const f = (s) => numbersOf(nodes(s))[0];
  assert.ok(figureMatches(4.2931, f("4.29")));
  assert.ok(!figureMatches(4.31, f("4.29")));
  assert.ok(figureMatches(0.125, f("12.5%")));
  assert.ok(figureMatches(12.5, f("12.5%")));
  assert.ok(figureMatches(6921000, f("6.9M")));
  assert.ok(!figureMatches(7500000, f("6.9M")));
  assert.ok(figureMatches("88000", f("88,000")));
  assert.ok(!figureMatches("late", f("88,000")));
  assert.ok(!figureMatches(null, f("88,000")));
});

test("matchRows returns the rows and cells holding the figures", () => {
  const cols = ["delivery", "orders", "avg_score"];
  const rows = [["late", 7800, 2.57], ["on_time", 88000, 4.29]];
  const figs = numbersOf(nodes("Late orders average 2.57 against 4.29."));
  const m = matchRows(cols, rows, figs);
  assert.deepEqual(m.rows, [0, 1]);
  assert.deepEqual(m.cells, [[0, 2], [1, 2]]);
  assert.deepEqual(matchRows(cols, rows, numbersOf(nodes("Only 88,000 on time."))).rows, [1]);
  assert.deepEqual(matchRows(cols, rows, numbersOf(nodes("Total 95,800 orders."))).rows, [], "a derived number matches no cell");
  assert.deepEqual(matchRows(cols, rows, []).rows, []);
  assert.deepEqual(matchRows(cols, [{ delivery: "x", orders: 7800 }], numbersOf(nodes("7,800 late"))).rows, [0], "object rows work too");
  assert.deepEqual(matchRows(null, null, figs).rows, []);
});

test("coverageOf reads the verification audit line", () => {
  const md = "## Run\n\n- plan revision 1\n- claim coverage: 5/6 quantitative statements trace to a stored result (83%)\n";
  assert.deepEqual(coverageOf(md), { supported: 5, total: 6, pct: 83 });
  assert.equal(coverageOf("# Report\nno audit here"), null);
  assert.equal(coverageOf("claim coverage: 9/6 trace (150%)"), null);
  assert.equal(coverageOf(null), null);
});

test("stepArtifactsOf maps plan steps to their latest successful artifact", () => {
  const rows = [
    { resultPayload: { tool: "run_sql", step_id: "s1", status: "error" } },
    { resultPayload: { tool: "run_sql", step_id: "s1", status: "ok", artifact_id: "art-111111aa" } },
    { resultPayload: { tool: "run_sql", step_id: "s1", status: "ok", artifact_id: "art-222222bb" } },
    { payload: { tool: "run_sql", step_id: "s2", status: "ok", artifact_id: "art-333333cc" } },
    { resultPayload: { tool: "other" } },
  ];
  assert.deepEqual(stepArtifactsOf(rows), { s1: "art-222222bb", s2: "art-333333cc" });
});

test("markdownToDOM wraps cited sentences as claims and links step ids", () => {
  const md = `Late orders average 2.57 against 4.29 (\`${A}\`). Nothing cited here.\n\n1. **Count** - 88,000 on time (\`s1\`)`;
  const root = markdownToDOM(doc, md, { evidence: true, stepArtifacts: { s1: B } });
  const claims = root.find((n) => n.tag === "span" && n.className === "claim");
  assert.equal(claims.length, 2);
  assert.equal(claims[0].dataset.artifacts, A);
  assert.deepEqual(JSON.parse(claims[0].dataset.figures).map((f) => f.value), [2.57, 4.29]);
  assert.equal(claims[1].dataset.artifacts, B);
  const anchors = root.find((n) => n.tag === "a");
  assert.deepEqual(anchors.map((a) => a.dataset.artifact), [A, B]);
  assert.equal(root.find((n) => n.tag === "span").length, 2, "uncited sentences are not wrapped");
  const plain = markdownToDOM(doc, md, {});
  assert.equal(plain.find((n) => n.tag === "span").length, 0);
});

test("xss: hostile report text and hostile data attributes stay inert", () => {
  const md = `<script>alert(1)</script> says 4.29 \`${A}\` <img src=x onerror=alert(1)>. [x](javascript:alert(1)) 5,000 [ok](artifact:${B}).`;
  const root = markdownToDOM(doc, md, { evidence: true });
  const seen = inspect(root);
  for (const t of seen.tags) assert.ok(["div", "p", "span", "a", "em", "strong"].includes(t), `unexpected <${t}>`);
  assert.ok(![...seen.attrNames].some((a) => /^on/i.test(a)));
  assert.ok(seen.text.includes("<script>alert(1)</script>"));
  assert.ok(!seen.attrValues.some((v) => /javascript:/i.test(v)));
  // figures are JSON of numbers only
  for (const c of root.find((n) => n.className === "claim")) for (const f of JSON.parse(c.dataset.figures)) assert.equal(typeof f.value, "number");
  assert.ok(root instanceof El);
});
