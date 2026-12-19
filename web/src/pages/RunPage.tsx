import { useEffect, useMemo, useRef, useState, useSyncExternalStore, type KeyboardEvent, type ReactNode } from "react";
import { useApp } from "../app/context";
import { useSetConn } from "../app/conn";
import { Clarification } from "../components/Clarification";
import { EventRow } from "../components/EventRow";
import { Icon } from "../components/Icon";
import { ReportPanel, type Highlight } from "../components/ReportPanel";
import { TracePanel } from "../components/TracePanel";
import { CopyButton, ErrorState, RunChip } from "../components/ui";
import { PAUSED, TERMINAL, phaseStates } from "../lib/events";
import { clip, fmtDuration, fmtTokens } from "../lib/format";
import { memoryHref, traceHref } from "../lib/urls";
import { RunController, type RunSnapshot } from "../run/controller";

type Tab = "activity" | "trace" | "report";
const TABS: Tab[] = ["activity", "trace", "report"];

function Skeleton() {
  return (
    <div className="skeleton" aria-busy="true" aria-label="Loading run">
      <i className="sk sk--title" /><i className="sk sk--line" /><i className="sk sk--card" /><i className="sk sk--card" />
    </div>
  );
}

function elapsedText(snap: RunSnapshot, now: number): string {
  const start = snap.st.startedTs ? Date.parse(snap.st.startedTs) : null;
  if (!start) return "";
  const end = TERMINAL.includes(snap.status) && snap.st.lastTs ? Date.parse(snap.st.lastTs) : now;
  return fmtDuration(Math.max(0, end - start));
}

function ConnBanner({ snap, onRetry }: { snap: RunSnapshot; onRetry: () => void }) {
  const live = !TERMINAL.includes(snap.status);
  if (snap.cancelError) return <div className="banner banner--error" role="alert"><Icon name="circle-alert" size={16} /><p>{snap.cancelError}</p></div>;
  if (live && snap.conn === "disconnected") {
    return (
      <div className="banner banner--error" role="alert">
        <Icon name="wifi-off" size={16} />
        <p><b>Disconnected. </b>The API is not answering. The run may still be going; this view retries automatically.</p>
        <button className="btn btn--secondary btn--sm" type="button" onClick={onRetry}>Retry now</button>
      </div>
    );
  }
  if (live && snap.conn === "reconnecting") return <div className="banner banner--warn" role="status"><Icon name="clock" size={16} /><p><b>Reconnecting. </b>Resuming the event stream from the last event.</p></div>;
  if (live && snap.conn === "polling") return <div className="banner banner--info" role="status"><Icon name="clock" size={16} /><p><b>Polling. </b>The live stream is unavailable, so events arrive every 1.5 seconds.</p></div>;
  return null;
}

export function RunPage({ id }: { id: string }) {
  const { client, store } = useApp();
  const ctl = useMemo(() => {
    const known = store.all().find((r) => r.id === id);
    return new RunController(client, id, {
      objective: known?.objective ?? "",
      auto: Boolean(known?.auto),
      onStatus: (status, objective) => store.upsert(objective ? { id, status, objective } : { id, status }),
    });
  }, [client, store, id]);

  useEffect(() => {
    ctl.start();
    return () => ctl.stop();
  }, [ctl]);

  const snap = useSyncExternalStore(ctl.subscribe, ctl.getSnapshot);
  const setConn = useSetConn();
  const settled = TERMINAL.includes(snap.status);
  useEffect(() => { setConn(settled ? "idle" : snap.conn); }, [snap.conn, settled, setConn]);
  useEffect(() => () => setConn("idle"), [setConn]);
  const [tab, setTab] = useState<Tab>("activity");
  const [userTab, setUserTab] = useState(false);
  const [now, setNow] = useState(() => Date.now());
  const [openArtifacts, setOpenArtifacts] = useState<Set<string>>(new Set());
  const [highlight, setHighlight] = useState<Highlight | null>(null);
  const [viewerPaused, setViewerPaused] = useState(false);

  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  // keep the newest row in view while the reader is at the bottom of the page
  const nearBottom = useRef(true);
  useEffect(() => {
    const onScroll = (): void => { nearBottom.current = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 160; };
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);
  const rowCount = snap.st.rows.length;
  const pausedNow = PAUSED.includes(snap.status) || (snap.st.clarification != null && !TERMINAL.includes(snap.status));
  useEffect(() => {
    if (nearBottom.current && rowCount && !pausedNow) document.querySelector<HTMLElement>("#panel-activity .timeline > li:last-child")?.scrollIntoView?.({ block: "nearest" });
  }, [rowCount, pausedNow]);
  useEffect(() => { document.title = `${clip(snap.objective, 50) || "Run"} · DataWorker`; }, [snap.objective]);

  if (snap.loading) return <div className="page page--run"><Skeleton /></div>;
  if (snap.loadError) {
    const notFound = snap.loadError.code === "run_not_found";
    return <div className="page"><ErrorState title={notFound ? "Run not found" : "Could not load this run"} text={snap.loadError.message} onRetry={notFound ? null : () => void ctl.retryLoad()} /></div>;
  }

  const { st, run, status } = snap;
  const finished = TERMINAL.includes(status);
  const hasReport = Boolean(run?.report || st.report);
  const current: Tab = finished && hasReport && !userTab ? "report" : tab;
  const pick = (t: Tab): void => { setTab(t); setUserTab(true); };
  const paused = PAUSED.includes(status) || (st.clarification != null && !finished);
  const questions = paused ? ctl.questions() : null;
  const live = !finished;
  const nAgents = snap.tree.list.length;
  const trace = traceHref(run?.trace_url);
  const elapsed = elapsedText(snap, now);
  const tokens = fmtTokens(st.tokens.in || st.tokens.out ? st.tokens : null);
  const meta = [elapsed ? `Elapsed ${elapsed}` : null, `${st.sqlCount} quer${st.sqlCount === 1 ? "y" : "ies"}`, `${st.llmCalls} model call${st.llmCalls === 1 ? "" : "s"}`, tokens ? `${tokens} tokens` : null].filter(Boolean).join(" · ");
  const exportCmd = `uv run python -m dataworker.cli export-fixture ${id} --out demo.json`;
  const isReplay = id.startsWith("rp_") && Boolean(client.demo);

  const onTabKey = (e: KeyboardEvent): void => {
    const i = TABS.indexOf(current);
    const to = e.key === "ArrowRight" ? TABS[(i + 1) % TABS.length] : e.key === "ArrowLeft" ? TABS[(i + TABS.length - 1) % TABS.length] : e.key === "Home" ? TABS[0] : e.key === "End" ? TABS.at(-1) : null;
    if (to) { e.preventDefault(); pick(to); requestAnimationFrame(() => document.getElementById(`tab-${to}`)?.focus()); }
  };
  const tabBtn = (tid: Tab, text: string, badge: ReactNode) => (
    <button key={tid} type="button" role="tab" id={`tab-${tid}`} className="tab" aria-selected={current === tid} aria-controls={`panel-${tid}`} tabIndex={current === tid ? 0 : -1} onClick={() => pick(tid)} onKeyDown={onTabKey}>
      {text}{badge}
    </button>
  );

  const states = phaseStates(st, paused ? "paused" : status);
  const near = (n: number): string => String(n);

  return (
    <div className="page page--run">
      <header className="run__head">
        <a className="back link" href="#/">New run</a>
        <h1 className="run__title">{snap.objective || "Run"}</h1>
        <div className="run__row">
          <span className="run__status"><RunChip status={paused ? "paused" : status} /></span>
          <p className="run__meta muted">{meta}</p>
        </div>
        <div className="run__actions">
          <code className="id">{id}</code>
          <CopyButton text={id} label="Copy run id" />
          {trace ? <span className="run__trace"><a className="btn btn--secondary btn--sm" href={trace} target="_blank" rel="noopener noreferrer">Open trace in Langfuse</a></span> : null}
          <details className="menu">
            <summary className="btn btn--secondary btn--sm"><Icon name="download" size={14} /><span>Export fixture</span></summary>
            <div className="menu__panel">
              <p className="small">Save this run as a replay fixture for demos and tests. Run in the repo:</p>
              <pre className="cmd"><code>{exportCmd}</code></pre>
              <CopyButton text={exportCmd} label="Copy command" />
            </div>
          </details>
          {isReplay && live ? (
            <button type="button" className="btn btn--secondary btn--sm" onClick={async () => {
              try { await (viewerPaused ? client.demo?.resume(id) : client.demo?.pause(id)); setViewerPaused((v) => !v); } catch { /* the banner reports connection loss */ }
            }}>{viewerPaused ? "Resume replay" : "Pause replay"}</button>
          ) : null}
          {(status === "failed" || status === "partial") && !isReplay ? (
            <button type="button" className="btn btn--secondary btn--sm" disabled={snap.resumeBusy} onClick={() => void ctl.resume()}><span>Resume run</span></button>
          ) : null}
          {live ? (
            <button type="button" className="btn btn--secondary btn--sm" disabled={snap.cancelBusy || status === "cancelling"} onClick={() => void ctl.cancel()}><Icon name="square" size={14} /><span>Cancel run</span></button>
          ) : null}
        </div>
      </header>
      <div className="banner-slot"><ConnBanner snap={snap} onRetry={() => ctl.retryNow()} /></div>
      {st.memories.length ? (
        <section className="card memused" aria-labelledby="memused-h">
          <h2 id="memused-h" className="h-sm">{`Memories used (${st.memories.length})`}</h2>
          <ul className="memused__list">
            {st.memories.map((m) => (
              <li key={m.id}><a className="link" href={memoryHref(m.id)}>{m.key || m.id}</a><span className="muted small">{` ${m.kind}${m.version ? ` · v${m.version}` : ""}`}</span></li>
            ))}
          </ul>
        </section>
      ) : null}
      <section className="card stepper-card" aria-label="Progress">
        <ol className="stepper" aria-label="Run phases">
          {states.map((p, i) => (
            <li key={p.id} className={`step step--${p.state}`} aria-current={p.state === "active" || p.state === "paused" ? "step" : undefined}>
              <span className="step__dot" aria-hidden="true">{p.state === "done" ? <Icon name="check" size={12} /> : p.state === "failed" ? <Icon name="x" size={12} /> : <b>{String(i + 1)}</b>}</span>
              <span className="step__label">{p.label}</span>
              <span className="sr-only">{` ${p.state}`}</span>
            </li>
          ))}
        </ol>
      </section>
      <div className="tabs" role="tablist" aria-label="Run views">
        {tabBtn("activity", "Activity", <span className="tab__n">{near(st.rows.length)}</span>)}
        {tabBtn("trace", "Trace", nAgents ? <span className="tab__n">{String(nAgents)}</span> : null)}
        {tabBtn("report", "Report", hasReport ? <i className="dot dot--ok" title="Report ready" /> : null)}
      </div>
      <section id="panel-activity" role="tabpanel" aria-labelledby="tab-activity" className="panel" hidden={current !== "activity"}>
        <div className="clar-slot">
          {questions ? <Clarification key={JSON.stringify(questions)} questions={questions} answering={snap.answering} error={snap.answerError} onAnswer={(a) => void ctl.answer(a)} /> : null}
        </div>
        {st.rows.length === 0 ? (
          <div className="empty empty--inline"><span className="spinner" aria-hidden="true" /><p className="muted">Waiting for the first event…</p></div>
        ) : null}
        <ol className="timeline" aria-label="Event timeline">
          {st.rows.map((r) => <EventRow key={r.id} row={r} tree={snap.tree} />)}
        </ol>
      </section>
      <section id="panel-trace" role="tabpanel" aria-labelledby="tab-trace" className="panel" hidden={current !== "trace"}>
        {current === "trace" ? <TracePanel tree={snap.tree} agentStates={snap.agentStates} /> : null}
      </section>
      <section id="panel-report" role="tabpanel" aria-labelledby="tab-report" className="panel" hidden={current !== "report"}>
        {current === "report" ? <ReportPanel snap={snap} ctl={ctl} ui={{ open: openArtifacts, setOpen: (fn) => setOpenArtifacts(fn), highlight, setHighlight }} elapsed={elapsed} /> : null}
      </section>
    </div>
  );
}

