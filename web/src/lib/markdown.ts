// A small markdown parser for run reports: text -> AST. The AST is rendered by React components
// (components/Markdown.tsx) as text nodes and elements from a fixed set; raw HTML in the source
// stays literal text. Link targets are filtered through `safeHref` at render time and here.
import { safeHref } from "./urls";

export type Inline =
  | { t: "text"; v: string }
  | { t: "code"; v: string }
  | { t: "strong"; c: Inline[] }
  | { t: "em"; c: Inline[] }
  | { t: "link"; href: string; c: Inline[] };

export type Block =
  | { t: "h"; n: number; c: Inline[] }
  | { t: "p"; c: Inline[] }
  | { t: "hr" }
  | { t: "quote"; c: Inline[] }
  | { t: "list"; ordered: boolean; items: Inline[][] }
  | { t: "code"; lang: string; v: string }
  | { t: "table"; head: Inline[][]; align: string[]; rows: Inline[][][] };

// Links: http(s) targets and `artifact:<id>` (which opens the result preview, never navigates).
export function linkTarget(raw: string): string | null {
  const t = String(raw).trim();
  if (/^artifact:/i.test(t)) return t;
  return safeHref(t);
}

const INLINE = /(`[^`\n]+`)|(\*\*[^*\n]+\*\*)|(__[^_\n]+__)|(\*[^*\s][^*\n]*\*)|(\[[^\]\n]+\]\([^)\s]+\))/g;

export function parseInline(text: string): Inline[] {
  const out: Inline[] = [];
  let last = 0;
  for (const m of String(text).matchAll(INLINE)) {
    const at = m.index ?? 0;
    if (at > last) out.push({ t: "text", v: text.slice(last, at) });
    const s = m[0];
    if (m[1]) out.push({ t: "code", v: s.slice(1, -1) });
    else if (m[2] || m[3]) out.push({ t: "strong", c: parseInline(s.slice(2, -2)) });
    else if (m[4]) out.push({ t: "em", c: parseInline(s.slice(1, -1)) });
    else {
      const k = s.indexOf("](");
      const href = linkTarget(s.slice(k + 2, -1));
      const kids = parseInline(s.slice(1, k));
      out.push(href ? { t: "link", href, c: kids } : { t: "em", c: kids });
    }
    last = at + s.length;
  }
  if (last < text.length) out.push({ t: "text", v: text.slice(last) });
  return out;
}

const splitRow = (l: string): string[] => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
const isDivider = (l: string): boolean => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(l);

export function parseMarkdown(md: unknown): Block[] {
  const lines = String(md ?? "").replace(/\r\n?/g, "\n").split("\n");
  const blocks: Block[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    const fence = line.match(/^```\s*([\w-]*)/);
    if (fence) {
      const buf: string[] = [];
      i++;
      while (i < lines.length && !/^```/.test(lines[i])) buf.push(lines[i++]);
      i++;
      blocks.push({ t: "code", lang: fence[1], v: buf.join("\n") });
      continue;
    }
    const h = line.match(/^(#{1,4})\s+(.*)$/);
    if (h) { blocks.push({ t: "h", n: h[1].length, c: parseInline(h[2]) }); i++; continue; }
    if (/^\s*([-*_])\s*\1\s*\1[\s\-*_]*$/.test(line)) { blocks.push({ t: "hr" }); i++; continue; }
    if (line.includes("|") && i + 1 < lines.length && isDivider(lines[i + 1])) {
      const head = splitRow(line);
      const align = splitRow(lines[i + 1]).map((c) => (/^:-+:$/.test(c) ? "center" : /-:$/.test(c) ? "right" : "left"));
      const rows: string[][] = [];
      i += 2;
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) rows.push(splitRow(lines[i++]));
      blocks.push({ t: "table", head: head.map(parseInline), align, rows: rows.map((r) => r.map(parseInline)) });
      continue;
    }
    if (/^\s*>/.test(line)) {
      const buf: string[] = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) buf.push(lines[i++].replace(/^\s*>\s?/, ""));
      blocks.push({ t: "quote", c: parseInline(buf.join(" ")) });
      continue;
    }
    const li = line.match(/^\s*([-*+]|\d+[.)])\s+(.*)$/);
    if (li) {
      const ordered = /\d/.test(li[1]);
      const items: Inline[][] = [];
      while (i < lines.length) {
        const m = lines[i].match(/^\s*([-*+]|\d+[.)])\s+(.*)$/);
        if (!m) break;
        items.push(parseInline(m[2]));
        i++;
      }
      blocks.push({ t: "list", ordered, items });
      continue;
    }
    const buf: string[] = [];
    while (i < lines.length && lines[i].trim() && !/^(#{1,4}\s|```|\s*>|\s*([-*+]|\d+[.)])\s)/.test(lines[i])
      && !(lines[i].includes("|") && i + 1 < lines.length && isDivider(lines[i + 1]))) buf.push(lines[i++]);
    blocks.push({ t: "p", c: parseInline(buf.join(" ")) });
  }
  return blocks;
}

// ---------- SQL highlighting (token list; components wrap spans as React text) ----------

const SQL_KW = new Set(("select from where group by order having limit join left right inner outer full cross on as and or not in is null " +
  "case when then else end distinct union all with over partition between like ilike asc desc count sum avg min max round cast date_trunc extract interval").split(" "));

export type SqlToken = [cls: "c" | "s" | "n" | "k" | "", text: string];

export function tokenizeSql(sql: unknown): SqlToken[] {
  const out: SqlToken[] = [];
  const re = /(--[^\n]*)|('(?:[^']|'')*')|(\b\d+(?:\.\d+)?\b)|([A-Za-z_][A-Za-z0-9_]*)|(\s+)|(.)/gs;
  for (const m of String(sql).matchAll(re)) {
    if (m[1]) out.push(["c", m[1]]);
    else if (m[2]) out.push(["s", m[2]]);
    else if (m[3]) out.push(["n", m[3]]);
    else if (m[4]) out.push([SQL_KW.has(m[4].toLowerCase()) ? "k" : "", m[4]]);
    else out.push(["", m[0]]);
  }
  return out;
}
