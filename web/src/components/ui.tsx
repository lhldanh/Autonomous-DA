// Small presentational pieces shared by the pages. Every string prop is rendered as React text.
import { useEffect, useRef, useState, type ReactNode } from "react";
import { fmtNumber } from "../lib/format";
import type { Loose } from "../lib/loose";
import { tokenizeSql } from "../lib/markdown";
import { Icon } from "./Icon";

export type ChipStatus = "ok" | "error" | "retry" | "running" | "plain" | "";

const STATUS_LABEL: Record<string, string> = { ok: "OK", error: "Failed", retry: "Attention", running: "Running" };

export function Chip({ status, text, className = "", title, ariaLabel, children }: { status?: ChipStatus; text?: string; className?: string; title?: string; ariaLabel?: string; children?: ReactNode }) {
  const tone = status || "plain";
  return (
    <span className={`chip chip--${tone}${className ? ` ${className}` : ""}`} title={title} aria-label={ariaLabel}>
      {status === "running" ? <i className="pulse" aria-hidden="true" /> : null}
      {children ?? text ?? STATUS_LABEL[status ?? ""] ?? ""}
    </span>
  );
}

export const RUN_STATUS: Record<string, [ChipStatus, string]> = {
  pending: ["running", "Queued"], running: ["running", "Running"], cancelling: ["retry", "Cancelling"], cancelled: ["error", "Cancelled"],
  succeeded: ["ok", "Succeeded"], failed: ["error", "Failed"], partial: ["retry", "Partial"],
  paused: ["retry", "Needs your answer"],
};

export function RunChip({ status }: { status: string }) {
  const [tone, text] = RUN_STATUS[status] ?? ["plain", String(status || "Unknown")];
  return <Chip status={tone} text={text} />;
}

export async function copyText(text: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const t = document.createElement("textarea");
    t.className = "sr-only";
    t.setAttribute("aria-hidden", "true");
    t.value = text;
    document.body.append(t);
    t.select();
    try { document.execCommand("copy"); } catch { /* ignore */ }
    t.remove();
  }
}

export function CopyButton({ text, label = "Copy" }: { text: string | (() => string); label?: string }) {
  const [done, setDone] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => () => clearTimeout(timer.current), []);
  return (
    <button
      type="button"
      className={`btn btn--ghost btn--sm${done ? " is-done" : ""}`}
      aria-label={`${label} to clipboard`}
      onClick={async () => {
        await copyText(typeof text === "function" ? text() : text);
        setDone(true);
        clearTimeout(timer.current);
        timer.current = setTimeout(() => setDone(false), 1400);
      }}
    >
      <Icon name={done ? "check" : "copy"} size={14} />
      <span>{done ? "Copied" : label}</span>
    </button>
  );
}

export function SqlBlock({ sql, label = "SQL" }: { sql: string; label?: string }) {
  return (
    <div className="code">
      <div className="code__bar"><span className="code__lang">{label}</span><CopyButton text={sql} /></div>
      <pre className="code__pre" tabIndex={0} aria-label={`${label} code`}>
        <code>
          {tokenizeSql(sql).map(([cls, text], i) => (cls ? <span key={i} className={`t-${cls}`}>{text}</span> : text))}
        </code>
      </pre>
    </div>
  );
}

const cell = (v: unknown): string => (v == null ? "null" : typeof v === "number" ? fmtNumber(v) : typeof v === "object" ? JSON.stringify(v) : String(v));

export function DataTable({ columns, rows, limit = 50, highlight = null }: { columns: string[] | undefined; rows: Loose[] | undefined; limit?: number; highlight?: Set<number> | null }) {
  const shown = (rows ?? []).slice(0, limit);
  return (
    <div>
      <div className="table-wrap" tabIndex={0} role="region" aria-label="Result preview">
        <table>
          <thead><tr>{(columns ?? []).map((c, i) => <th key={i} scope="col">{String(c)}</th>)}</tr></thead>
          <tbody>
            {shown.map((r, ri) => (
              <tr key={ri} data-row={ri} className={highlight?.has(ri) ? "is-evidence" : undefined}>
                {(Array.isArray(r) ? r : (columns ?? []).map((c) => r[c])).map((v: unknown, ci: number) => (
                  <td key={ci} className={typeof v === "number" ? "num" : v == null ? "nil" : ""}>{cell(v)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {(rows ?? []).length > limit ? <p className="muted small">{`Showing the first ${limit} rows.`}</p> : null}
    </div>
  );
}

export function EmptyState({ title, text, action }: { title: string; text: string; action?: ReactNode }) {
  return (
    <div className="empty">
      <span className="empty__ic"><Icon name="database" size={22} /></span>
      <h2>{title}</h2>
      <p className="muted">{text}</p>
      {action}
    </div>
  );
}

export function ErrorState({ title, text, onRetry }: { title: string; text: string; onRetry?: (() => void) | null }) {
  return (
    <div className="empty empty--error" role="alert">
      <span className="empty__ic"><Icon name="circle-alert" size={22} /></span>
      <h2>{title}</h2>
      <p className="muted">{text}</p>
      <div className="btn-row">
        {onRetry ? <button className="btn btn--primary" type="button" onClick={onRetry}>Try again</button> : null}
        <a className="btn btn--secondary" href="#/">New run</a>
      </div>
    </div>
  );
}
