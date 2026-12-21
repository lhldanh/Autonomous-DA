// Trace tab: stats, gantt strip (parallel agents visibly overlap) and the agent tree with
// keyboard navigation (Up/Down/Home/End, Right expands or opens events, Left collapses or goes to
// the parent, Enter/Space toggles the agent's own event stream).
import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { AGENT_STATUS, type Tone, agentLabel, axisTicks, budgetBars, fmtOffset, timelineBars, totals, visibleNodes, type AgentNode, type AgentTree } from "../lib/agents";
import type { RunState } from "../lib/events";
import { clip, fmtDuration, fmtNumber } from "../lib/format";
import { EventRow } from "./EventRow";
import { Icon } from "./Icon";
import { Chip, EmptyState } from "./ui";

const tone = (s: string): [Tone, string] => AGENT_STATUS[s] ?? ["plain", String(s ?? "Unknown")];
const short = (n: number): string => (n >= 10000 ? `${fmtNumber(Math.round(n / 100) / 10)}k` : fmtNumber(n));
const Stat = ({ k, v }: { k: string; v: string }) => <div className="stat"><dt>{k}</dt><dd>{v}</dd></div>;

interface Ui {
  sel: string | null;
  open: Set<string>;
  collapsed: Set<string>;
}

export function TracePanel({ tree, agentStates }: { tree: AgentTree; agentStates: Map<string, RunState> }) {
  const [ui, setUi] = useState<Ui>({ sel: null, open: new Set(), collapsed: new Set() });
  const focusId = useRef<string | null>(null); // the tree item to focus after the next render
  const sel = ui.sel && tree.byId.has(ui.sel) ? ui.sel : tree.list[0]?.id ?? null;

  useEffect(() => {
    const want = focusId.current;
    if (!want) return;
    focusId.current = null;
    [...document.querySelectorAll<HTMLElement>('[role="treeitem"]')].find((n) => n.dataset.agent === want)?.focus();
  });

  if (!tree.list.length) {
    return <EmptyState title="No agent tree for this run" text="Investigators appear here when a run fans out into parallel agents. This run used a single agent; the Activity tab has every step." />;
  }

  const select = (id: string, { open = false } = {}): void => {
    setUi((u) => ({ ...u, sel: id, open: open ? new Set(u.open).add(id) : u.open }));
    focusId.current = id;
  };
  const toggleStream = (id: string): void => {
    setUi((u) => { const o = new Set(u.open); if (o.has(id)) o.delete(id); else o.add(id); return { ...u, sel: id, open: o }; });
    focusId.current = id;
  };
  const toggleFold = (id: string, fold?: boolean): void => {
    setUi((u) => {
      const c = new Set(u.collapsed);
      if (fold == null ? !c.has(id) : fold) c.add(id); else c.delete(id);
      return { ...u, sel: id, collapsed: c };
    });
    focusId.current = id;
  };

  const onTreeKey = (e: KeyboardEvent<HTMLUListElement>): void => {
    const item = (e.target as HTMLElement).closest?.('[role="treeitem"]') as HTMLElement | null;
    if (!item || e.target !== item) return; // keys inside an event stream belong to its own controls
    const node = tree.byId.get(item.dataset.agent ?? "");
    if (!node) return;
    const vis = visibleNodes(tree.roots, ui.collapsed);
    const i = vis.indexOf(node);
    const go = (n: AgentNode | undefined): void => { if (n) { e.preventDefault(); select(n.id); } };
    switch (e.key) {
      case "ArrowDown": go(vis[i + 1]); break;
      case "ArrowUp": go(vis[i - 1]); break;
      case "Home": go(vis[0]); break;
      case "End": go(vis.at(-1)); break;
      case "ArrowRight":
        e.preventDefault();
        if (node.children.length && ui.collapsed.has(node.id)) toggleFold(node.id, false);
        else if (node.children.length) go(node.children[0]);
        else if (!ui.open.has(node.id)) toggleStream(node.id);
        break;
      case "ArrowLeft":
        e.preventDefault();
        if (node.children.length && !ui.collapsed.has(node.id)) toggleFold(node.id, true);
        else if (ui.open.has(node.id)) toggleStream(node.id);
        else go(node.parentId != null ? tree.byId.get(node.parentId) : undefined);
        break;
      case "Enter": case " ": e.preventDefault(); toggleStream(node.id); break;
      default:
    }
  };

  const tot = totals(tree);
  const bars = timelineBars(tree);
  const span = (tree.endMs ?? 0) - (tree.startMs ?? 0);
  const ticks = axisTicks(span, typeof window !== "undefined" && window.innerWidth < 600 ? 2 : 4);

  const renderItem = (node: AgentNode, level: number): ReactNode => {
    const [tn, label] = tone(node.status);
    const hasKids = node.children.length > 0;
    const expanded = hasKids && !ui.collapsed.has(node.id);
    const streamOpen = ui.open.has(node.id);
    const name = agentLabel(node);
    const dur = node.durationMs != null ? fmtDuration(node.durationMs) : "";
    const budgets = budgetBars(node);
    const st = agentStates.get(node.id);
    const summary = `${name}, ${label}${dur ? `, ${dur}` : ""}, ${fmtNumber(node.usage.tokens)} tokens${node.error ? `, error: ${clip(node.error, 80)}` : ""}`;
    return (
      <li
        key={node.id}
        role="treeitem"
        className={`agent agent--${node.status}${sel === node.id ? " is-sel" : ""}${streamOpen ? " is-open" : ""}`}
        aria-level={level}
        aria-selected={sel === node.id}
        aria-expanded={hasKids ? expanded : undefined}
        aria-label={summary}
        aria-controls={streamOpen ? `stream-${node.id}` : undefined}
        tabIndex={sel === node.id ? 0 : -1}
        data-agent={node.id}
      >
        <div className="agent__row" onClick={(e) => { if ((e.target as HTMLElement).closest(".agent__fold")) return; toggleStream(node.id); }}>
          {hasKids
            ? <button type="button" className="agent__fold" tabIndex={-1} aria-hidden="true" title={expanded ? "Collapse children" : "Expand children"} onClick={() => toggleFold(node.id)}><Icon name="chevron-down" size={14} /></button>
            : <span className="agent__fold agent__fold--none" aria-hidden="true" />}
          <span className="agent__ic" aria-hidden="true"><Icon name={node.role === "orchestrator" ? "tree" : "database"} size={16} /></span>
          <div className="agent__main">
            <div className="agent__top">
              <b className="agent__name">{name}</b>
              <Chip status={tn} text={label} />
              {node.retryOf ? <Chip status="retry" text="Retry" /> : null}
              {node.retriedBy && node.status === "failed" ? <span className="muted small">retried</span> : null}
              {node.orphan ? <span className="muted small">parent unknown</span> : null}
              <span className="agent__meta">
                {dur ? <span className="meta" title="Duration"><Icon name="clock" size={12} />{dur}</span> : null}
                <span className="meta meta--tok" title="Tokens used">{`${fmtNumber(node.usage.tokens)} tok`}</span>
                {node.role !== "orchestrator" ? <span className="meta" title="Findings returned">{`${node.findings} finding${node.findings === 1 ? "" : "s"}`}</span> : null}
              </span>
            </div>
            {node.brief && !/^Plan step /.test(node.brief) ? <p className="agent__brief">{clip(node.brief, 200)}</p> : null}
            {node.result ? <p className="agent__brief">{clip(node.result, 240)}</p> : null}
            {budgets.length ? (
              <div className="budgets">
                {budgets.map((b) => (
                  <div key={b.key} className={`budget${b.over ? " is-full" : b.frac >= 0.8 ? " is-high" : ""}`} role="meter" aria-label={`${b.label}: ${fmtNumber(b.used)} of ${fmtNumber(b.max)}`} aria-valuemin={0} aria-valuemax={b.max} aria-valuenow={Math.min(b.used, b.max)}>
                    <span className="budget__label">{b.label}</span>
                    <span className="budget__track"><i className="budget__fill" style={{ width: `${Math.round(b.frac * 100)}%` }} /></span>
                    <span className="budget__val">{`${short(b.used)} / ${short(b.max)}`}</span>
                  </div>
                ))}
              </div>
            ) : null}
            {node.error ? <p className="agent__error"><Icon name="circle-alert" size={14} /><span>{clip(node.error, 300)}</span></p> : null}
          </div>
          <span className="agent__chev" aria-hidden="true" title={streamOpen ? "Hide events" : "Show events"}><Icon name="chevron-down" size={14} /></span>
        </div>
        {streamOpen ? (
          <div className="agent__stream" id={`stream-${node.id}`} role="region" aria-label={`Events of ${name}`}>
            {st && st.rows.length
              ? <ol className="timeline timeline--agent">{st.rows.map((r) => <EventRow key={r.id} row={r} inStream />)}</ol>
              : <p className="muted small">No events recorded for this agent yet.</p>}
          </div>
        ) : null}
        {hasKids && expanded ? <ul role="group" className="agent__kids">{node.children.map((c) => renderItem(c, level + 1))}</ul> : null}
      </li>
    );
  };

  return (
    <div className="trace">
      <dl className="stats">
        <Stat k="Agents" v={String(tot.agents)} />
        <Stat k="In parallel (max)" v={String(tree.maxParallel)} />
        <Stat k="Tokens" v={fmtNumber(tot.tokens)} />
        <Stat k="Failed" v={String(tot.failed)} />
        <Stat k="Findings" v={String(tot.findings)} />
      </dl>
      {bars.length ? (
        <section className="card trace__card" aria-labelledby="gantt-h">
          <h2 id="gantt-h" className="h-sm">Timeline</h2>
          <ol className="gantt" aria-label="Agent timeline: each bar spans the time an agent ran; overlapping bars ran in parallel">
            <li className="gantt__row gantt__axis" aria-hidden="true">
              <span className="gantt__name" />
              <span className="gantt__track">
                {ticks.map((tk, i) => <span key={i} className={`gantt__tick${tk.pct >= 100 ? " is-end" : ""}`} style={{ left: `${tk.pct}%` }}>{tk.label}</span>)}
              </span>
            </li>
            {bars.map((b) => {
              const [, label] = tone(b.status);
              return (
                <li key={b.id} className="gantt__row">
                  <span className="gantt__name" title={b.label} style={{ paddingLeft: `${Math.min(b.depth, 3) * 12}px` }}>{b.short}</span>
                  <span className="gantt__track">
                    <button
                      type="button"
                      className={`gantt__bar gantt__bar--${b.status}${b.running ? " is-running" : ""}${sel === b.id ? " is-sel" : ""}`}
                      style={{ left: `${b.left}%`, width: `${b.width}%` }}
                      title={`${b.label}: ${label}, ${fmtDuration(b.endMs - b.startMs)}`}
                      aria-label={`${b.label}, ${label}, from ${fmtOffset(b.startMs - (tree.startMs ?? 0))} to ${fmtOffset(b.endMs - (tree.startMs ?? 0))}${b.running ? ", still running" : ""}. Show in tree`}
                      onClick={() => select(b.id)}
                    />
                  </span>
                </li>
              );
            })}
          </ol>
        </section>
      ) : null}
      <section className="card trace__card" aria-labelledby="tree-h">
        <div className="section__head"><h2 id="tree-h" className="h-sm">Agents</h2><p className="muted small keys">Arrow keys move, Enter shows events</p></div>
        <ul role="tree" className="agent-tree" aria-label="Agents" onKeyDown={onTreeKey}>{tree.roots.map((r) => renderItem(r, 1))}</ul>
      </section>
    </div>
  );
}
