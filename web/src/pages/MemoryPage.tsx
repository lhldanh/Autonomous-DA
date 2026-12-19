// Memory review: list, filter by status and kind, provenance, approve / reject / edit / delete.
// Everything from the API is rendered as text. `X-Memory-Admin-Token` is kept for this tab only.
import { useEffect, useRef, useState, type FormEvent } from "react";
import { useApp } from "../app/context";
import { EmptyState } from "../components/ui";
import { MEMORY_KINDS, MEMORY_OFF, MEMORY_STATUSES, actionsFor, listQuery, memoryErrorText, provenance, statusLabel, type MemoryItem, type MemoryPage as Page } from "../lib/memory";
import { runHref } from "../lib/urls";

interface Filters { status: string; kind: string; text: string; offset: number }

function MemoryCard({ m, highlight, onAct }: { m: MemoryItem; highlight: boolean; onAct: (fn: () => Promise<unknown>) => void }) {
  const { client } = useApp();
  const mem = client.memory!;
  const pv = provenance(m);
  const a = actionsFor(m.status);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(m.content);
  const ref = useRef<HTMLLIElement>(null);
  useEffect(() => { if (highlight) ref.current?.scrollIntoView?.({ block: "center" }); }, [highlight]);
  const tone = m.status === "approved" ? "ok" : m.status === "rejected" || m.status === "stale" ? "retry" : "plain";
  return (
    <li ref={ref} className={`card memcard${highlight ? " is-hit" : ""}`} id={`mem-${m.id}`} data-status={m.status}>
      <div className="memcard__head">
        <b>{m.key}</b>
        <span className={`chip chip--${tone}`}>{statusLabel(m.status)}</span>
        <span className="muted small">{`${m.kind.replaceAll("_", " ")} · v${m.version} · confidence ${Number(m.confidence).toFixed(2)} · used ${m.hit_count}×`}</span>
      </div>
      <p className="memcard__text">{m.content}</p>
      {editing ? <textarea className="field" rows={3} maxLength={1000} aria-label={`Edit ${m.key}`} value={draft} onChange={(e) => setDraft(e.target.value)} /> : null}
      <p className="muted small memcard__prov">
        {"Source: "}
        {pv.runId ? <a className="link" href={runHref(pv.runId)}>{`run ${pv.runId}`}</a> : "unknown run"}
        {pv.agentRunId ? ` · agent ${pv.agentRunId}` : ""}
        {pv.evidence.length ? ` · ${pv.evidence.length} evidence ref${pv.evidence.length === 1 ? "" : "s"}` : ""}
        {m.status_reason ? ` · ${m.status_reason}` : ""}
      </p>
      <div className="btn-row">
        {a.approve ? <button className="btn btn--primary btn--sm" type="button" onClick={() => onAct(() => mem.approve(m.id))}>{m.status === "stale" ? "Re-approve" : "Approve"}</button> : null}
        {a.reject ? <button className="btn btn--secondary btn--sm" type="button" onClick={() => onAct(() => mem.reject(m.id))}>Reject</button> : null}
        {a.edit && !editing ? <button className="btn btn--secondary btn--sm" type="button" onClick={() => setEditing(true)}>Edit</button> : null}
        {a.edit && editing ? <button className="btn btn--primary btn--sm" type="button" onClick={() => onAct(() => mem.edit(m.id, draft.trim()))}>Save</button> : null}
        <button className="btn btn--ghost btn--sm" type="button" onClick={() => { if (window.confirm(`Delete "${m.key}" and every version of it? This cannot be undone.`)) onAct(() => mem.remove(m.id)); }}>Delete</button>
      </div>
    </li>
  );
}

export function MemoryPage({ openId }: { openId: string | null }) {
  const { client } = useApp();
  const mem = client.memory;
  const [filters, setFilters] = useState<Filters>({ status: "", kind: "", text: "", offset: 0 });
  const [search, setSearch] = useState("");
  const [token, setToken] = useState("");
  const [hasToken, setHasToken] = useState(() => mem?.hasToken() ?? false);
  const [result, setResult] = useState<{ key: string; page: Page | null; failure: unknown }>({ key: "", page: null, failure: null });
  const [reload, setReload] = useState(0);
  const [note, setNote] = useState("");
  const alive = useRef(true);
  useEffect(() => { alive.current = true; document.title = "Memory · DataWorker"; return () => { alive.current = false; }; }, []);

  const key = JSON.stringify([filters, reload]);
  useEffect(() => {
    if (!mem) return;
    let live = true;
    mem.list(listQuery({ status: filters.status, kind: filters.kind, text: filters.text, offset: filters.offset })).then(
      (page) => { if (live) setResult({ key, page, failure: null }); },
      (failure: unknown) => { if (live) setResult({ key, page: null, failure }); },
    );
    return () => { live = false; };
  }, [mem, filters, key]);

  const busy = result.key !== key;
  const page = result.page;
  const failure = result.failure as { code?: string; message?: string } | null;
  const off = failure?.code && MEMORY_OFF.has(failure.code) ? memoryErrorText(failure.code) ?? failure.message ?? "" : null;
  const listNote = failure && off === null ? memoryErrorText(failure.code ?? "") || failure.message || "Request failed" : "";

  if (!mem) {
    return <div className="page"><h1>Memory</h1><EmptyState title="Memory review is unavailable" text="The mock backend has no memory store. Open the console against a real API." /></div>;
  }

  const act = async (fn: () => Promise<unknown>): Promise<void> => {
    setNote("");
    try { await fn(); } catch (e) {
      const ex = e as { code?: string; message?: string };
      setNote(memoryErrorText(ex.code ?? "") || ex.message || "Request failed");
    }
    if (alive.current) setReload((n) => n + 1);
  };
  const set = (patch: Partial<Filters>): void => setFilters((f) => ({ ...f, offset: 0, ...patch }));

  return (
    <div className="page">
      <header className="page__head"><h1>Memory</h1></header>
      <p className="muted">Notes the agents saved from earlier runs. Only approved memories are served to later runs.</p>
      <form className="memfilters" onSubmit={(e: FormEvent) => { e.preventDefault(); set({ text: search }); }}>
        <select className="field field--select" aria-label="Statuses" value={filters.status} onChange={(e) => set({ status: e.target.value })}>
          <option value="">All statuses</option>
          {MEMORY_STATUSES.map((o) => <option key={o} value={o}>{statusLabel(o)}</option>)}
        </select>
        <select className="field field--select" aria-label="Kinds" value={filters.kind} onChange={(e) => set({ kind: e.target.value })}>
          <option value="">All kinds</option>
          {MEMORY_KINDS.map((o) => <option key={o} value={o}>{o.replaceAll("_", " ")}</option>)}
        </select>
        <input className="field" type="search" placeholder="Search key or text" aria-label="Search memories" value={search} onChange={(e) => setSearch(e.target.value)} />
        <button className="btn btn--secondary btn--sm" type="submit">Search</button>
      </form>
      <form className="source__token" onSubmit={(e: FormEvent) => { e.preventDefault(); mem.setToken(token.trim()); setToken(""); setHasToken(mem.hasToken()); setReload((n) => n + 1); }}>
        <input className="field" type="password" placeholder="Memory admin token" autoComplete="off" aria-label="Memory admin token" value={token} onChange={(e) => setToken(e.target.value)} />
        <button className="btn btn--secondary btn--sm" type="submit">{hasToken ? "Replace token" : "Unlock"}</button>
      </form>
      {note || listNote ? <p className="form-error" role="alert">{note || listNote}</p> : null}
      <div className="memlist" aria-live="polite" aria-busy={busy ? "true" : undefined}>
        {off !== null ? <EmptyState title="Memory review is unavailable" text={off} /> : page ? (
          <>
            {page.items.length
              ? <ul className="memcards">{page.items.map((m) => <MemoryCard key={`${m.id}:${m.status}:${m.version}`} m={m} highlight={openId === m.id} onAct={(fn) => void act(fn)} />)}</ul>
              : <EmptyState title="No memories" text="Nothing matches these filters." />}
            <p className="muted small">{`${page.total} memor${page.total === 1 ? "y" : "ies"}`}</p>
            {page.total > page.offset + page.limit ? <button className="btn btn--secondary btn--sm" type="button" onClick={() => setFilters((f) => ({ ...f, offset: f.offset + page.limit }))}>Next page</button> : null}
          </>
        ) : null}
      </div>
    </div>
  );
}
