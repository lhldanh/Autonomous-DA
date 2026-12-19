import { describe, expect, test } from "vitest";
import { chooseChart, formatTick, labelStride, layoutChart, niceTicks, parsePeriod, toNumber, unitOf, type ChartModel } from "./charts";

const model = (c: ReturnType<typeof chooseChart>): ChartModel => {
  if (c.type === "table") throw new Error(`table: ${c.reason}`);
  return c;
};
const monthly = [["2017-01", 800], ["2017-02", 1780], ["2017-03", 2682]];

describe("chart logic", () => {
  test("toNumber accepts numbers and plain numeric strings only", () => {
    expect(toNumber(4.5)).toBe(4.5);
    expect(toNumber("12.50")).toBe(12.5);
    expect(toNumber(" -3 ")).toBe(-3);
    expect(toNumber("1e3")).toBe(1000);
    for (const v of ["", "abc", "1,000", "12abc", null, undefined, NaN, Infinity, true, {}, []]) expect(toNumber(v), String(v)).toBeNull();
  });

  test("parsePeriod reads dates, months, quarters and (with a hint) years", () => {
    expect(parsePeriod("2017-03-05T10:00:00Z")!.grain).toBe("day");
    expect(parsePeriod("2017-03")!.grain).toBe("month");
    expect(parsePeriod("2017-Q2")!.label).toBe("2017 Q2");
    expect(parsePeriod("Q3 2017")!.label).toBe("2017 Q3");
    expect(parsePeriod("Mar 2017")!.grain).toBe("month");
    expect(parsePeriod(2017)).toBeNull();
    expect(parsePeriod(2017, { yearHint: true })!.grain).toBe("year");
    expect(parsePeriod("2017", { yearHint: true })!.grain).toBe("year");
    expect(parsePeriod("2017")).toBeNull();
    for (const bad of ["2017-13", "2017-02-31x", "delivered", "", "Q5 2017", null, {}]) expect(parsePeriod(bad), String(bad)).toBeNull();
    expect(parsePeriod("2017-02")!.key).toBeLessThan(parsePeriod("2017-10")!.key);
    expect(parsePeriod("2017-Q4")!.key).toBeGreaterThan(parsePeriod("2017-Q1")!.key);
  });

  test("niceTicks: round steps that cover the data", () => {
    const t = niceTicks(0, 7544, 5);
    expect(t.ticks).toEqual([0, 2000, 4000, 6000, 8000]);
    expect(t.step).toBe(2000);
    const frac = niceTicks(2.28, 4.29, 5);
    expect(frac.min <= 2.28 && frac.max >= 4.29).toBe(true);
    const neg = niceTicks(-30, 120, 5);
    expect(neg.ticks.includes(0) && neg.min <= -30 && neg.max >= 120).toBe(true);
    const flat = niceTicks(5, 5);
    expect(flat.min < 5 && flat.max > 5 && flat.ticks.length >= 2).toBe(true);
    const zero = niceTicks(0, 0);
    expect(zero.max).toBeGreaterThan(zero.min);
    expect(niceTicks(1e9, 3e9).ticks.length).toBeLessThanOrEqual(12);
    expect(niceTicks(0, 1, 5).ticks).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
  });

  test("tick labels are compact and unit hints come from names", () => {
    expect(formatTick(2000000)).toBe("2M");
    expect(formatTick(15000)).toBe("15k");
    expect(formatTick(0.5, 0.1)).toBe("0.5");
    expect(formatTick(800)).toBe("800");
    expect(unitOf("avg_days")).toBe("days");
    expect(unitOf("share_pct")).toBe("%");
    expect(unitOf("orders")).toBe("");
  });

  test("ordered period first column -> line (sorted by period)", () => {
    const m = model(chooseChart(["month", "orders"], [["2017-03", 3], ["2017-01", 1], ["2017-02", 2]]));
    expect(m.type).toBe("line");
    expect(m.categories.map((c) => c.label)).toEqual(["2017-01", "2017-02", "2017-03"]);
    expect(m.series[0].values).toEqual([1, 2, 3]);
    expect(m.categories.map((c) => c.row)).toEqual([1, 2, 0]);
    expect(chooseChart(["order_date", "n"], [["2017-01-01", 1], ["2017-01-02", 2]]).type).toBe("line");
    expect(chooseChart(["quarter", "rev"], [["2017-Q1", 1], ["2017-Q2", 2]]).type).toBe("line");
    expect(chooseChart(["year", "rev"], [[2016, 1], [2017, 2]]).type).toBe("line");
    expect(chooseChart(["id", "rev"], [[2016, 1], [2017, 2]]).type).toBe("table");
    const multi = model(chooseChart(["month", "a", "b"], [["2017-01", 1, 2], ["2017-02", 2, 3]]));
    expect(multi.type).toBe("line");
    expect(multi.series).toHaveLength(2);
  });

  test("category + one number -> bar; numeric strings count as numbers", () => {
    const m = model(chooseChart(["status", "orders"], [["delivered", "38400.5"], ["shipped", 520]]));
    expect(m.type).toBe("bar");
    expect(m.series[0].values).toEqual([38400.5, 520]);
    expect(m.xLabel).toBe("status");
  });

  test("small multi-series of similar size -> grouped; very different sizes -> bar of the first", () => {
    const g = model(chooseChart(["category", "orders_2016", "orders_2017"], [["a", 233, 3598], ["b", 156, 3128]]));
    expect(g.type).toBe("grouped");
    expect(g.series).toHaveLength(2);
    const mixed = model(chooseChart(["delivery", "orders", "avg_score"], [["late", 7800, 2.57], ["on_time", 88000, 4.29]]));
    expect(mixed.type).toBe("bar");
    expect(mixed.series).toHaveLength(1);
    expect(mixed.series[0].name).toBe("orders");
    const wide = Array.from({ length: 13 }, (_, i) => [`c${i}`, i + 1, i + 2]);
    expect(chooseChart(["c", "x", "y"], wide).type).toBe("bar");
  });

  test("falls back to a table", () => {
    expect(chooseChart(["x"], [[1], [2]]).type).toBe("table");
    expect(chooseChart(["a", "b"], [["x", 1]]).type).toBe("table");
    expect(chooseChart(["a", "b"], []).type).toBe("table");
    expect(chooseChart(["a", "b"], [["x", "y"], ["z", "w"]]).type).toBe("table");
    expect(chooseChart(["a", "b"], [[1, 2], [3, 4]]).type).toBe("table");
    expect(chooseChart(["a", "b"], [[null, 2], ["x", 4]]).type).toBe("table");
    expect(chooseChart(["a", "b"], Array.from({ length: 41 }, (_, i) => [`c${i}`, i])).type).toBe("table");
    expect(chooseChart(null, null).type).toBe("table");
    const t = chooseChart(["a", "b"], [["x", "y"], ["z", "w"]]);
    expect(t.type === "table" && t.reason).toBeTruthy();
  });

  test("layout: bars start at zero and stay inside the plot; longer values are longer", () => {
    const m = model(chooseChart(["status", "orders"], [["delivered", 38400], ["shipped", 520], ["canceled", 330]]));
    const L = layoutChart(m, { width: 640 });
    expect(L.marks!).toHaveLength(3);
    for (const k of L.marks!) {
      expect(k.x).toBeGreaterThanOrEqual(L.plot.x - 0.01);
      expect(k.x + k.w).toBeLessThanOrEqual(L.plot.x + L.plot.w + 0.01);
      expect(k.y).toBeGreaterThanOrEqual(L.plot.y - 0.01);
      expect(k.y + k.h).toBeLessThanOrEqual(L.plot.y + L.plot.h + 0.01);
    }
    const byRow = Object.fromEntries(L.marks!.map((k) => [k.row, k]));
    const size = L.orient === "h" ? (k: { w: number; h: number }) => k.w : (k: { w: number; h: number }) => k.h;
    expect(size(byRow[0])).toBeGreaterThan(size(byRow[1]));
    expect(size(byRow[1])).toBeGreaterThan(size(byRow[2]));
    expect(L.ticks[0].value).toBeLessThanOrEqual(0);
    expect(L.ticks.at(-1)!.value).toBeGreaterThanOrEqual(38400);
  });

  test("layout: long labels or many rows use horizontal bars; negatives straddle the zero line", () => {
    const many = model(chooseChart(["c", "n"], Array.from({ length: 12 }, (_, i) => [`category number ${i}`, i + 1])));
    expect(layoutChart(many, { width: 640 }).orient).toBe("h");
    const few = model(chooseChart(["c", "n"], [["a", 1], ["b", 2], ["c", 3]]));
    expect(layoutChart(few, { width: 640 }).orient).toBe("v");
    const neg = model(chooseChart(["c", "n"], [["up", 50], ["down", -20]]));
    const L = layoutChart(neg, { width: 640 });
    const up = L.marks!.find((k) => k.row === 0)!;
    const down = L.marks!.find((k) => k.row === 1)!;
    expect(up.y + up.h).toBeLessThanOrEqual(L.zero + 0.01);
    expect(down.y).toBeGreaterThanOrEqual(L.zero - 0.01);
  });

  test("layout: line points are ordered left to right; one point does not divide by zero", () => {
    const m = model(chooseChart(["month", "orders"], monthly));
    const L = layoutChart(m, { width: 500 });
    const pts = L.lines![0].points;
    expect(pts).toHaveLength(3);
    expect(pts[0].x < pts[1].x && pts[1].x < pts[2].x).toBe(true);
    expect(pts[2].y).toBeLessThan(pts[0].y);
    for (const p of pts) { expect(Number.isFinite(p.x)).toBe(true); expect(Number.isFinite(p.y)).toBe(true); }
    const one = layoutChart({ ...m, categories: [m.categories[0]], series: [{ ...m.series[0], values: [5] }] }, { width: 500 });
    expect(Number.isFinite(one.lines![0].points[0].x)).toBe(true);
    expect(labelStride(12, 400, 7)).toBeGreaterThanOrEqual(1);
  });
});
