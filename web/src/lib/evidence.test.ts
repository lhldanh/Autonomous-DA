import { describe, expect, test } from "vitest";
import { citationsOf, coverageOf, figureMatches, matchRows, numbersOf, splitSentences, stepArtifactsOf } from "./evidence";
import { parseInline } from "./markdown";
import type { Loose } from "./loose";

const nodes = (s: string) => parseInline(s);
const A = "art-5f0a1c7e2b9d4a63";
const B = "art-8d21e6c04b7f1a95";

describe("evidence", () => {
  test("splitSentences keeps decimals and code spans whole", () => {
    const segs = splitSentences(nodes(`Scores are 4.29 and 2.57 (\`${A}\`). Late orders are fewer. See e.g. the table.`));
    expect(segs).toHaveLength(3);
    expect(citationsOf(segs[0])).toEqual([A]);
    expect(citationsOf(segs[1])).toEqual([]);
    expect(splitSentences(nodes("one sentence only"))).toHaveLength(1);
    expect(splitSentences([])).toEqual([]);
  });

  test("citationsOf: art ids in code spans, artifact: links, and step ids via the map", () => {
    const segs = splitSentences(nodes(`Total is 5 ([the result](artifact:${B})) and more (\`${A}\`) plus step \`s1\` and \`s9\`.`));
    expect(citationsOf(segs[0], { s1: "art-aaaaaa1111" })).toEqual([B, A, "art-aaaaaa1111"]);
    expect(citationsOf(nodes("`art-short`"), {})).toEqual([]);
    expect(citationsOf(nodes("`constructor` `__proto__`"), {})).toEqual([]);
  });

  test("numbersOf: formats, percent, suffixes; ignores ids, years and tiny integers", () => {
    const fig = (s: string) => numbersOf(nodes(s));
    expect(fig("revenue was R$ 6,921,000.").map((f) => f.value)).toEqual([6921000]);
    expect(fig("average 4.29 vs 2.57").map((f) => [f.value, f.decimals])).toEqual([[4.29, 2], [2.57, 2]]);
    expect(fig("share was 12.5%")[0].percent).toBe(true);
    expect(fig("about 6.9M orders")[0].value).toBe(6900000);
    expect(fig(`in 2017 over 3 days for step 1 (\`${A}\`)`)).toEqual([]);
    expect(fig("10 orders")[0].value).toBe(10);
    expect(fig("**88,000** orders")[0].value).toBe(88000);
    expect(fig("a [link](artifact:art-123456abcdef) 99")).toEqual([{ value: 99, decimals: 0, percent: false, scale: 1, raw: "99" }]);
  });

  test("figureMatches: rounding, percent as fraction, suffix tolerance, numeric strings", () => {
    const f = (s: string) => numbersOf(nodes(s))[0];
    expect(figureMatches(4.2931, f("4.29"))).toBe(true);
    expect(figureMatches(4.31, f("4.29"))).toBe(false);
    expect(figureMatches(0.125, f("12.5%"))).toBe(true);
    expect(figureMatches(12.5, f("12.5%"))).toBe(true);
    expect(figureMatches(6921000, f("6.9M"))).toBe(true);
    expect(figureMatches(7500000, f("6.9M"))).toBe(false);
    expect(figureMatches("88000", f("88,000"))).toBe(true);
    expect(figureMatches("late", f("88,000"))).toBe(false);
    expect(figureMatches(null, f("88,000"))).toBe(false);
  });

  test("matchRows returns the rows and cells holding the figures", () => {
    const cols = ["delivery", "orders", "avg_score"];
    const rows = [["late", 7800, 2.57], ["on_time", 88000, 4.29]];
    const m = matchRows(cols, rows, numbersOf(nodes("Late orders average 2.57 against 4.29.")));
    expect(m.rows).toEqual([0, 1]);
    expect(m.cells).toEqual([[0, 2], [1, 2]]);
    expect(matchRows(cols, rows, numbersOf(nodes("Only 88,000 on time."))).rows).toEqual([1]);
    expect(matchRows(cols, rows, numbersOf(nodes("Total 95,800 orders."))).rows).toEqual([]);
    expect(matchRows(cols, rows, []).rows).toEqual([]);
    expect(matchRows(cols, [{ delivery: "x", orders: 7800 }], numbersOf(nodes("7,800 late"))).rows).toEqual([0]);
    expect(matchRows(undefined, undefined, numbersOf(nodes("2.57 and 4.29"))).rows).toEqual([]);
  });

  test("coverageOf reads the verification audit line", () => {
    const md = "## Run\n\n- plan revision 1\n- claim coverage: 5/6 quantitative statements trace to a stored result (83%)\n";
    expect(coverageOf(md)).toEqual({ supported: 5, total: 6, pct: 83 });
    expect(coverageOf("# Report\nno audit here")).toBeNull();
    expect(coverageOf("claim coverage: 9/6 trace (150%)")).toBeNull();
    expect(coverageOf(null)).toBeNull();
  });

  test("stepArtifactsOf maps plan steps to their latest successful artifact", () => {
    const rows = [
      { resultPayload: { tool: "run_sql", step_id: "s1", status: "error" } },
      { resultPayload: { tool: "run_sql", step_id: "s1", status: "ok", artifact_id: "art-111111aa" } },
      { resultPayload: { tool: "run_sql", step_id: "s1", status: "ok", artifact_id: "art-222222bb" } },
      { payload: { tool: "run_sql", step_id: "s2", status: "ok", artifact_id: "art-333333cc" } },
      { resultPayload: { tool: "other" } },
    ] as Loose[];
    expect(stepArtifactsOf(rows)).toEqual({ s1: "art-222222bb", s2: "art-333333cc" });
  });
});
