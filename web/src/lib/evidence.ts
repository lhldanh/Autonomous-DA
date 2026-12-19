// Evidence links: which sentences of a report cite artifacts, which numbers they state, and which
// preview rows hold those numbers. Pure functions over the inline AST of markdown.ts.
import { toNumber } from "./charts";
import type { Row } from "./events";
import type { Loose } from "./loose";
import type { Inline } from "./markdown";

export const ART_ID = /^art-[a-z0-9]{6,}$/;

// ---------- sentences ----------

// Splits inline AST nodes into sentences. A boundary is . ! or ? followed by whitespace and then
// a capital letter, digit, quote or bracket, found only in top-level text (so "4.29" and
// "e.g. x" inside code or bold text never split). Blanks are dropped.
export function splitSentences(nodes: Inline[] | undefined): Inline[][] {
  const out: Inline[][] = [];
  let cur: Inline[] = [];
  const flush = (): void => { if (cur.some((n) => n.t !== "text" || n.v.trim())) out.push(cur); cur = []; };
  for (const n of nodes ?? []) {
    if (n.t !== "text") { cur.push(n); continue; }
    let rest = n.v;
    for (;;) {
      const m = /[.!?](\s+)(?=[A-Z0-9"'([`*_])/.exec(rest);
      if (!m) break;
      const cut = m.index + 1;
      cur.push({ t: "text", v: rest.slice(0, cut) });
      flush();
      rest = rest.slice(cut + m[1].length);
    }
    if (rest) cur.push({ t: "text", v: rest });
  }
  flush();
  return out;
}

// ---------- citations ----------

const walk = (nodes: Inline[] | undefined, fn: (n: Inline) => void): void => {
  for (const n of nodes ?? []) {
    fn(n);
    if ("c" in n) walk(n.c, fn);
  }
};

// Artifact ids a sentence cites: `art-…` code spans, artifact: links, and (via `stepArtifacts`, a
// map of plan step id -> artifact id) code spans like `s1`, which is how generated reports cite.
export function citationsOf(nodes: Inline[], stepArtifacts: Record<string, string> = {}): string[] {
  const ids: string[] = [];
  const add = (id: string | undefined): void => { if (id && !ids.includes(id)) ids.push(id); };
  walk(nodes, (n) => {
    if (n.t === "code") {
      if (ART_ID.test(n.v)) add(n.v);
      else if (Object.hasOwn(stepArtifacts, n.v)) add(stepArtifacts[n.v]);
    } else if (n.t === "link" && n.href.startsWith("artifact:") && ART_ID.test(n.href.slice(9))) add(n.href.slice(9));
  });
  return ids;
}

// ---------- numbers ----------

export interface Figure {
  value: number;
  decimals: number;
  percent: boolean;
  scale: number;
  raw: string;
}

const SUFFIX: Record<string, number> = { k: 1e3, thousand: 1e3, m: 1e6, mm: 1e6, million: 1e6, bn: 1e9, b: 1e9, billion: 1e9 };
const NUM = /(?<![\w.])(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)(\s?%|\s?(?:thousand|million|billion|bn|mm|k|m|b)\b)?/gi;

// Figures a sentence states. Text inside code spans and artifact links is ignored (ids contain
// digits). Ignored as not being a claim: whole numbers below 10 (step numbers, "3 days") unless
// they are percentages, and bare years.
export function numbersOf(nodes: Inline[]): Figure[] {
  let text = "";
  const collect = (list: Inline[] | undefined): void => {
    for (const n of list ?? []) {
      if (n.t === "text") text += n.v;
      else if (n.t === "code") text += " ";
      else if (n.t === "link" && n.href.startsWith("artifact:")) text += " ";
      else if ("c" in n) collect(n.c);
    }
  };
  collect(nodes);
  const out: Figure[] = [];
  for (const m of text.matchAll(NUM)) {
    const digits = m[1];
    const value = Number(digits.replaceAll(",", ""));
    if (!Number.isFinite(value)) continue;
    const suffix = (m[2] ?? "").trim().toLowerCase();
    const percent = suffix === "%";
    const scale = SUFFIX[suffix] ?? 1;
    const decimals = (digits.split(".")[1] ?? "").length;
    const whole = decimals === 0 && !digits.includes(",");
    if (whole && !percent && scale === 1 && Math.abs(value) < 10) continue;
    if (whole && !percent && scale === 1 && Number.isInteger(value) && value >= 1900 && value <= 2100) continue;
    out.push({ value: value * scale, decimals, percent, scale, raw: m[0].trim() });
  }
  return out;
}

// ---------- rows ----------

// Does a stated figure equal the cell, allowing for the rounding the sentence used? A percentage
// also matches a fraction (12% vs 0.12).
export function figureMatches(cell: unknown, fig: Figure): boolean {
  const c = toNumber(cell);
  if (c == null) return false;
  const half = 0.5 * 10 ** -fig.decimals * fig.scale;
  const eps = 1e-9 * Math.max(1, Math.abs(fig.value));
  if (Math.abs(c - fig.value) <= half + eps) return true;
  return fig.percent && Math.abs(c - fig.value / 100) <= half / 100 + eps;
}

// Rows of a preview whose cells hold any of the figures.
export function matchRows(columns: string[] | undefined, rows: Loose[] | undefined, figures: Figure[]): { rows: number[]; cells: Array<[number, number]> } {
  const hit = new Set<number>();
  const cells: Array<[number, number]> = [];
  (rows ?? []).forEach((r, ri) => {
    const arr: Loose[] = Array.isArray(r) ? r : (columns ?? []).map((c) => r?.[c]);
    arr.forEach((cell, ci) => {
      if (figures.some((f) => figureMatches(cell, f))) { hit.add(ri); cells.push([ri, ci]); }
    });
  });
  return { rows: [...hit], cells };
}

// ---------- claim coverage ----------

export interface Coverage {
  supported: number;
  total: number;
  pct: number;
}

// The verification audit line of a report ("claim coverage: 5/6 quantitative statements trace to
// a stored result (83%)"), or null when the report does not carry one.
export function coverageOf(markdown: unknown): Coverage | null {
  const m = /claim coverage:\s*(\d+)\s*\/\s*(\d+)[^\n(]*\((\d+)\s*%\)/i.exec(String(markdown ?? ""));
  if (!m) return null;
  const supported = Number(m[1]), total = Number(m[2]);
  if (total < 0 || supported > total) return null;
  return { supported, total, pct: total ? Math.round((supported / total) * 100) : 100 };
}

// plan step id -> artifact id, from the run's SQL result rows. The newest successful attempt wins.
export function stepArtifactsOf(rows: Row[] | undefined): Record<string, string> {
  const map: Record<string, string> = {};
  for (const r of rows ?? []) {
    const p = r.resultPayload ?? r.payload;
    if (p?.tool === "run_sql" && p.status === "ok" && p.step_id && typeof p.artifact_id === "string") map[String(p.step_id)] = p.artifact_id;
  }
  return map;
}
