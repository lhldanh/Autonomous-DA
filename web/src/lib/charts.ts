// Chart model and layout from artifact preview rows: pure scaling and geometry. The SVG itself is
// drawn by components/Chart.tsx (React SVG elements, every label rendered as text).
import type { Loose } from "./loose";

export const MAX_BAR_ROWS = 40;
export const MAX_SERIES = 4;
export const MAX_GROUPED_ROWS = 12;
const MAG_RATIO = 30; // grouped bars only when the series are within this factor of each other

// ---------- values ----------

// Number, or a plain numeric string (DECIMAL columns may arrive as strings). Else null.
export function toNumber(v: unknown): number | null {
  if (typeof v === "number") return Number.isFinite(v) ? v : null;
  if (typeof v === "string" && /^\s*-?\d+(\.\d+)?([eE][+-]?\d+)?\s*$/.test(v)) return Number(v);
  return null;
}

const MONTHS: Record<string, number> = { jan: 1, feb: 2, mar: 3, apr: 4, may: 5, jun: 6, jul: 7, aug: 8, sep: 9, oct: 10, nov: 11, dec: 12 };

export interface Period {
  key: number;
  label: string;
  grain: string;
}

// Ordered period -> {key (sortable number), label, grain} or null. Understands ISO dates and
// timestamps, YYYY-MM, YYYY-Qn / Qn YYYY, "Jan 2017" and (only with `yearHint`) a bare year.
export function parsePeriod(v: unknown, { yearHint = false } = {}): Period | null {
  if (typeof v === "number" && yearHint && Number.isInteger(v) && v >= 1900 && v <= 2100) return { key: v * 10000, label: String(v), grain: "year" };
  if (typeof v !== "string") return null;
  const s = v.trim();
  let m: RegExpExecArray | null;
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

export interface Scale {
  min: number;
  max: number;
  step: number;
  ticks: number[];
}

// "Nice" axis: step is 1, 2 or 5 times a power of ten. min <= data min and max >= data max. A flat
// range is widened so the scale never collapses.
export function niceTicks(lo: number, hi: number, count = 5): Scale {
  let a = Number.isFinite(lo) ? lo : 0, b = Number.isFinite(hi) ? hi : 1;
  if (a > b) [a, b] = [b, a];
  if (a === b) { const pad = Math.abs(a) > 0 ? Math.abs(a) * 0.1 : 1; a -= a === 0 ? 0 : pad; b += pad; }
  const raw = (b - a) / Math.max(1, count);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;
  const min = Math.floor(a / step + 1e-9) * step, max = Math.ceil(b / step - 1e-9) * step;
  const ticks: number[] = [];
  const decimals = Math.max(0, -Math.floor(Math.log10(step)) + 1);
  for (let v = min, i = 0; v <= max + step / 2 && i < 100; v += step, i++) ticks.push(Number(v.toFixed(decimals)));
  return { min: ticks[0], max: ticks[ticks.length - 1], step, ticks };
}

const trim = (n: number): string => String(Number(n.toFixed(2)));

export function formatTick(v: number, step = 1): string {
  const abs = Math.abs(v);
  if (abs >= 1e9) return `${trim(v / 1e9)}B`;
  if (abs >= 1e6) return `${trim(v / 1e6)}M`;
  if (abs >= 1e4) return `${trim(v / 1e3)}k`;
  const dec = step >= 1 ? 0 : Math.min(4, Math.ceil(-Math.log10(step)));
  return v.toLocaleString("en-US", { maximumFractionDigits: dec });
}

export function formatValue(v: number | null | undefined): string {
  if (v == null) return "n/a";
  return v.toLocaleString("en-US", { maximumFractionDigits: 2 });
}

// Unit suffix inferred from the column name (`avg_days`, `share_pct`); "" when unknown.
export function unitOf(name: unknown): string {
  const n = String(name ?? "").toLowerCase();
  if (/(^|_)(pct|percent|percentage)($|_)/.test(n)) return "%";
  if (/(^|_)days?($|_)/.test(n)) return "days";
  if (/(^|_)(ms|millis)($|_)/.test(n)) return "ms";
  if (/(^|_)(usd)($|_)/.test(n)) return "USD";
  if (/(^|_)(brl)($|_)/.test(n)) return "BRL";
  return "";
}

export const humanize = (name: unknown): string => String(name ?? "").replace(/[_-]+/g, " ").trim();

// ---------- chart choice ----------

export type ChartType = "line" | "bar" | "grouped";

export interface ChartModel {
  type: ChartType;
  reason: string;
  labelColumn: string;
  xLabel: string;
  categories: Array<{ label: string; row: number }>;
  series: Array<{ name: string; label: string; unit: string; values: Array<number | null> }>;
  yLabel: string;
}
export type ChartChoice = ChartModel | { type: "table"; reason: string };

// Decide what to draw for a result.
// - first column is a date/period and there is a numeric column  -> line (one line per numeric column)
// - category + exactly one numeric column                        -> bar
// - category + 2..4 numeric columns of similar size, <= 12 rows  -> grouped bars
// - anything else (one row, no numbers, many rows, scatter)       -> table
export function chooseChart(columns: unknown, rows: unknown): ChartChoice {
  const cols = Array.isArray(columns) ? columns.map(String) : [];
  const data: Loose[][] = Array.isArray(rows) ? rows.filter(Array.isArray) : [];
  const table = (reason: string): ChartChoice => ({ type: "table", reason });
  if (cols.length < 2) return table("needs a label column and a number column");
  if (data.length < 2) return table("one row is not worth a chart");
  const col = (i: number): Loose[] => data.map((r) => r[i]);
  const numeric = (i: number): boolean => { const vals = col(i).filter((v) => v != null); return vals.length > 0 && vals.every((v) => toNumber(v) != null); };
  const numCols: number[] = [];
  for (let i = 1; i < cols.length; i++) if (numeric(i)) numCols.push(i);
  if (!numCols.length) return table("no numeric column");
  const first = col(0);
  if (first.some((v) => v == null)) return table("the label column has gaps");

  const hint = YEAR_NAME.test(cols[0]);
  const periods = first.map((v) => parsePeriod(v, { yearHint: hint }));
  const labelsNumeric = first.every((v) => toNumber(v) != null);
  if (periods.every((p): p is Period => p !== null)) {
    const ps = periods as Period[];
    const series = numCols.slice(0, MAX_SERIES);
    const order = ps.map((p, i) => [p.key, i] as const).sort((a, b) => a[0] - b[0]).map(([, i]) => i);
    return model("line", "the first column is an ordered period", cols, data, 0, series, order, ps.map((p) => p.label));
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

function model(type: ChartType, reason: string, cols: string[], data: Loose[][], labelCol: number, seriesCols: number[], order: number[], labels: string[]): ChartModel {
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

export const clipLabel = (s: unknown, n = 22): string => (String(s).length > n ? `${String(s).slice(0, n - 1)}…` : String(s));

export interface BarMark {
  series: number; i: number; row: number; value: number; x: number; y: number; w: number; h: number;
}
export interface LinePoint {
  i: number; row: number; value: number; x: number; y: number;
}
export interface Layout {
  orient: "h" | "v";
  width: number;
  height: number;
  plot: { x: number; y: number; w: number; h: number };
  ticks: Array<{ value: number; pos: number; label: string }>;
  cats: Array<{ label: string; row: number; pos: number; shown: string }>;
  scale: Scale;
  zero: number;
  marks?: BarMark[];
  lines?: Array<{ series: number; points: LinePoint[] }>;
}

// Geometry for a model at a given size. Bars: horizontal for long labels or many rows, else vertical.
export function layoutChart(m: ChartModel, { width = 640, height = null }: { width?: number; height?: number | null } = {}): Layout {
  const all = m.series.flatMap((s) => s.values).filter((v): v is number => v != null);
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
  const pos = (v: number): number => (horizontal ? plot.x + ((v - scale.min) / (scale.max - scale.min)) * plot.w : plot.y + plot.h - ((v - scale.min) / (scale.max - scale.min)) * plot.h);
  const ticks = scale.ticks.map((t) => ({ value: t, pos: pos(t), label: formatTick(t, scale.step) }));
  const bandLen = (horizontal ? plot.h : plot.w) / n;
  const cats = m.categories.map((c, i) => ({ ...c, pos: (horizontal ? plot.y : plot.x) + bandLen * (i + 0.5), shown: clipLabel(c.label, horizontal ? Math.max(6, Math.floor((left - 14) / CH)) : 22) }));
  const out: Layout = { orient: horizontal ? "h" : "v", width, height: h, plot, ticks, cats, scale, zero: pos(Math.max(scale.min, Math.min(0, scale.max))) };
  if (barLike) {
    const k = m.series.length, gap = Math.min(10, bandLen * 0.2), inner = Math.max(2, (bandLen - gap) / k);
    const bar = Math.max(2, Math.min(inner - (k > 1 ? 2 : 0), 56));
    const marks: BarMark[] = [];
    m.series.forEach((s, si) => s.values.forEach((v, i) => {
      if (v == null) return;
      const start = (horizontal ? plot.y : plot.x) + bandLen * i + (bandLen - bar * k - (k > 1 ? 2 * (k - 1) : 0)) / 2 + si * (bar + 2);
      const a = out.zero, b = pos(v);
      const row = m.categories[i].row;
      marks.push(horizontal
        ? { series: si, i, row, value: v, x: Math.min(a, b), y: start, w: Math.max(1, Math.abs(b - a)), h: bar }
        : { series: si, i, row, value: v, x: start, y: Math.min(a, b), w: bar, h: Math.max(1, Math.abs(b - a)) });
    }));
    out.marks = marks;
  } else {
    // Inset so the first and last labels (centred under their points) stay inside the svg.
    const inset = Math.min(28, plot.w / 6);
    const xAt = (i: number): number => (n === 1 ? plot.x + plot.w / 2 : plot.x + inset + ((plot.w - 2 * inset) * i) / (n - 1));
    out.lines = m.series.map((s, si) => {
      const pts: LinePoint[] = [];
      s.values.forEach((v, i) => { if (v != null) pts.push({ i, row: m.categories[i].row, value: v, x: xAt(i), y: pos(v) }); });
      return { series: si, points: pts };
    });
    out.cats = m.categories.map((c, i) => ({ ...c, pos: xAt(i), shown: clipLabel(c.label, 12) }));
  }
  return out;
}

// Which category labels to print so they do not overlap.
export function labelStride(count: number, room: number, charLen = 7): number {
  const per = Math.max(1, Math.floor(room / (charLen * CH + 6)));
  return Math.max(1, Math.ceil(count / per));
}
