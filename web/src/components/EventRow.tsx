import { useState } from "react";
import { agentLabel, shortId, type AgentTree } from "../lib/agents";
import type { Row } from "../lib/events";
import { fmtDuration, fmtTokens, redact } from "../lib/format";
import { Icon, type IconName } from "./Icon";
import { Chip, DataTable, SqlBlock } from "./ui";

const GLYPH: Record<string, IconName> = {
  node: "chevron-down", llm: "search", sql: "database", tool: "search", plan: "list-checks", repair: "flask-conical", verify: "shield-check",
  report: "file-text", clarify: "help", cancel: "x", error: "circle-alert", info: "check", agent: "tree", unknown: "clock",
};

function PayloadBlock({ row }: { row: Row }) {
  const [open, setOpen] = useState(false);
  const raw = row.resultPayload ? { call: row.payload, result: row.resultPayload } : row.payload;
  if (!raw || (typeof raw === "object" && !Object.keys(raw).length)) return null;
  return (
    <details className="payload" onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary><Icon name="chevron-down" size={12} /><span>{`Payload · event ${row.seq}`}</span></summary>
      {open ? <pre className="payload__pre" tabIndex={0}><code>{JSON.stringify(redact(raw), null, 2)}</code></pre> : null}
    </details>
  );
}

function StatusChip({ row }: { row: Row }) {
  if (row.status && row.kind !== "node" && row.kind !== "info") {
    if (row.status === "retry" && (row.kind === "clarify" || row.kind === "repair")) return <Chip status="retry" text={row.kind === "repair" ? "Retry" : "Waiting"} />;
    return <Chip status={row.status} />;
  }
  return row.status === "running" ? <Chip status="running" /> : null;
}

export function EventRow({ row, tree, inStream = false }: { row: Row; tree?: AgentTree; inStream?: boolean }) {
  const agent = row.agentRunId && !inStream ? tree?.byId.get(row.agentRunId) : undefined;
  return (
    <li className={`row row--${row.kind} is-${row.status || "none"}${inStream ? " no-enter" : ""}`} data-id={row.id}>
      <span className="row__rail" aria-hidden="true"><span className="row__ic"><Icon name={GLYPH[row.kind] ?? "check"} size={14} /></span></span>
      <div className="row__body">
        <div className="row__top">
          <p className="row__title">{row.title}</p>
          <span className="row__chips">
            {row.agentRunId && !inStream ? (
              <span className="meta meta--agent" title={`Agent ${row.agentRunId}`}><Icon name="tree" size={12} />{agent ? agentLabel(agent) : shortId(row.agentRunId)}</span>
            ) : null}
            {row.durationMs != null ? <span className="meta" title="Duration"><Icon name="clock" size={12} />{fmtDuration(row.durationMs)}</span> : null}
            {row.tokens ? <span className="meta meta--tok" title="Tokens">{fmtTokens(row.tokens)}</span> : null}
            <StatusChip row={row} />
          </span>
        </div>
        {row.detail ? <p className={`row__detail${row.status === "error" ? " is-error" : ""}`}>{row.detail}</p> : null}
        {row.sql ? <SqlBlock sql={row.sql} /> : null}
        {row.head && row.columns ? (
          <details className="peek">
            <summary>{`Result preview (${row.head.length} row${row.head.length === 1 ? "" : "s"})`}</summary>
            <DataTable columns={row.columns} rows={row.head} limit={5} />
          </details>
        ) : null}
        <PayloadBlock row={row} />
      </div>
    </li>
  );
}

