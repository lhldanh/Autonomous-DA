import type { Loose } from "./loose";

export function fmtDuration(ms: number | null | undefined): string {
  if (ms == null || Number.isNaN(Number(ms))) return "";
  const n = Number(ms);
  if (n < 1000) return `${Math.round(n)} ms`;
  if (n < 60000) return `${(n / 1000).toFixed(n < 10000 ? 1 : 0)} s`;
  return `${Math.floor(n / 60000)} m ${Math.round((n % 60000) / 1000)} s`;
}

export function fmtNumber(n: unknown): string {
  if (typeof n !== "number" || !Number.isFinite(n)) return String(n ?? "");
  return n.toLocaleString("en-US", { maximumFractionDigits: 2 });
}

export interface TokenCount {
  in: number;
  out: number;
}

export function fmtTokens(t: Partial<TokenCount> | null | undefined): string {
  if (!t || (t.in == null && t.out == null)) return "";
  return `${fmtNumber(t.in ?? 0)} in / ${fmtNumber(t.out ?? 0)} out`;
}

export function clip(s: unknown, n = 160): string {
  const t = String(s ?? "").replace(/\s+/g, " ").trim();
  return t.length > n ? `${t.slice(0, n - 1)}…` : t;
}

// Defence in depth: the server redacts, the client masks again before showing a payload.
const SECRET_KEY =
  /(api[_-]?key|passw(or)?d|passwd|secret|authorization|bearer|credential|private[_-]?key|(access|auth|refresh|session)[_-]?token|^token$)/i;
const SECRET_VALUE = /(sk-[A-Za-z0-9_-]{16,}|Bearer\s+[A-Za-z0-9._~+/=-]{16,})/g;

export function redact(value: Loose): Loose {
  if (Array.isArray(value)) return value.map(redact);
  if (value && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) out[k] = SECRET_KEY.test(k) ? "[REDACTED]" : redact(v);
    return out;
  }
  if (typeof value === "string") return value.replace(SECRET_VALUE, "[REDACTED]");
  return value;
}
