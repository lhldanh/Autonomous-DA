import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { createClient } from "../api/client";
import type { Client, ConnState } from "../api/types";
import { IconSlot } from "../components/Icon";
import { RUN_STATUS } from "../components/ui";
import { clip } from "../lib/format";
import { runHref } from "../lib/urls";
import { Composer, EXAMPLES } from "../pages/Composer";
import { MemoryPage } from "../pages/MemoryPage";
import { RunPage } from "../pages/RunPage";
import { RunsPage } from "../pages/RunsPage";
import { ConnContext, useSetConn } from "./conn";
import { AppContext, parseConfig, useApp, type AppConfig } from "./context";
import { RecentStore } from "./recent";
import { navigate, useRoute } from "./router";
import { useRecent } from "./useRecent";

function Sidebar({ conn }: { conn: ConnState }) {
  const { client, store, config } = useApp();
  const route = useRoute();
  const [showGuide, setShowGuide] = useState(false);
  const recent = useRecent(store).slice(0, 6);
  const label = ({ live: "Live", polling: "Polling", reconnecting: "Reconnecting", disconnected: "Disconnected", idle: "Idle" } as const)[conn];
  const kind = config.mock ? "Mock backend" : client.label.replace(/^https?:\/\//, "");
  const dot = conn === "live" ? "ok" : conn === "idle" ? "plain" : conn === "disconnected" ? "error" : "retry";
  const cur = (name: string): "page" | undefined => (route.name === name || (name === "runs" && route.name === "run") ? "page" : undefined);
  return (
    <aside className="side" aria-label="Console navigation">
      <a className="brand" href="#/" aria-label="DataWorker, new run">
        <b>DataWorker</b>
      </a>
      <nav className="side__nav" aria-label="Primary">
        <a className="nav-item" href="#/" data-nav="new" aria-current={cur("new")}><IconSlot name="plus" /><span>New run</span></a>
        <a className="nav-item" href="#/runs" data-nav="runs" aria-current={cur("runs")}><IconSlot name="history" /><span>Run history</span></a>
        <a className="nav-item" href="#/memory" data-nav="memory" aria-current={cur("memory")}><IconSlot name="database" /><span>Memory</span></a>
      </nav>
      <section className="side__recent" aria-labelledby="recent-h">
        <h2 id="recent-h" className="label">Recent runs</h2>
        <ul id="recent" className="recent">
          {recent.length ? recent.map((r) => (
            <li key={r.id}>
              <a href={runHref(r.id)} className="recent__item" title={r.objective}>
                <i className={`dot dot--${(RUN_STATUS[r.status ?? ""] ?? ["plain"])[0]}`} aria-hidden="true" />
                <span>{clip(r.objective ?? r.id, 60)}</span>
              </a>
            </li>
          )) : <li className="recent__empty">No runs yet.</li>}
        </ul>
      </section>
      <div className="side__foot">
        <button className="nav-item" title="Quick guide" onClick={() => setShowGuide(true)}><IconSlot name="book" /><span>Quick guide</span></button>
        <div id="conn" className="conn" role="status" aria-live="polite">
          <span className="conn__icon"><IconSlot name="server" /><i className={`dot dot--${dot}`} aria-hidden="true" /></span>
          <span className="conn__text"><b>{kind}</b><small>{config.mock ? `Scripted sample data · ${label}` : label}</small></span>
        </div>
      </div>
      {showGuide && <QuickGuide onClose={() => setShowGuide(false)} />}
    </aside>
  );
}

function QuickGuide({ onClose }: { onClose: () => void }) {
  const guide = useRef<HTMLDialogElement>(null);
  useEffect(() => { guide.current?.showModal(); }, []);
  return (
    <dialog ref={guide} aria-labelledby="guide-title" onClose={onClose}>
      <form method="dialog"><button className="tool" aria-label="Close guide"><IconSlot name="x" /></button></form>
      <h2 id="guide-title">Quick guide</h2>
      <h3>Ask a question</h3>
      <p>Include a metric and a time range. Pick an example to edit it, then press Ctrl or ⌘ + Enter to start a run.</p>
      <h3>Follow the analysis</h3>
      <p>Check Activity for progress and questions. Turn on auto-answer before starting to accept suggested answers automatically. Open Trace to see individual agents at work.</p>
      <h3>Check the results</h3>
      <p>Open Report and select a citation to inspect the data and SQL behind it. Return to earlier runs from Run history.</p>
    </dialog>
  );
}

function Routes() {
  const route = useRoute();
  const setConn = useSetConn();
  const main = useRef<HTMLElement>(null);
  const key = route.name === "run" ? `run:${route.id}` : route.name === "memory" ? `memory:${route.id ?? ""}` : route.name;
  useEffect(() => {
    setConn("idle");
    window.scrollTo?.(0, 0);
    main.current?.focus({ preventScroll: true });
  }, [key, setConn]);
  let page: ReactNode;
  if (route.name === "run") page = <RunPage key={route.id} id={route.id} />;
  else if (route.name === "memory") page = <MemoryPage key={route.id ?? "list"} openId={route.id} />;
  else if (route.name === "runs") page = <RunsPage />;
  else page = <Composer />;
  return <main id="main" className="main" tabIndex={-1} ref={main}>{page}</main>;
}

// `?mock=1&seed=revenue|late|fanout` starts that scripted run on load, handy for demos.
function useSeed(): void {
  const { client, store, config } = useApp();
  const done = useRef(false);
  useEffect(() => {
    if (done.current || !config.seed || window.location.hash) return;
    done.current = true;
    const objective = EXAMPLES[config.seed === "revenue" ? 0 : config.seed === "fanout" ? 1 : 2].question;
    void client.createRun(objective).then(({ run_id: id }) => {
      store.upsert({ id, objective, ts: Date.now(), status: "running", auto: config.auto });
      navigate(runHref(id));
    });
  }, [client, store, config]);
}

function ThemeToggle() {
  const [dark, setDark] = useState(() => {
    try {
      const pref = localStorage.getItem("dw.theme");
      if (pref) return pref === "dark";
    } catch { /* storage may be blocked */ }
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false;
  });
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    return () => { delete document.documentElement.dataset.theme; };
  }, [dark]);
  function toggle() {
    setDark(!dark);
    try { localStorage.setItem("dw.theme", dark ? "light" : "dark"); } catch { /* tab only */ }
  }
  const label = dark ? "Use light mode" : "Use dark mode";
  return <button className="tool" id="theme" aria-label={label} title={label} onClick={toggle}><IconSlot name={dark ? "sun" : "moon"} /></button>;
}

function Shell() {
  const { config } = useApp();
  const route = useRoute();
  const title = { new: "New run", run: "Run details", runs: "Run history", memory: "Memory" }[route.name];
  const [compact, setCompact] = useState(false);
  const [conn, setConn] = useState<ConnState>("idle");
  useSeed();
  return (
    <ConnContext.Provider value={setConn}>
      <a className="skip-link" href="#main">Skip to content</a>
      <div className={compact ? "shell compact" : "shell"}>
        <Sidebar conn={conn} />
        <div className="workspace">
          <header className="bar">
            <button className="tool" id="sidebar" aria-label="Toggle sidebar" title="Toggle sidebar" aria-expanded={!compact} onClick={() => setCompact(!compact)}>
              <IconSlot name="panel" />
            </button>
            <div className="crumb"><a href="#/">Workspace</a><IconSlot name="right" /><b>{title}</b></div>
            {config.mock && <span id="demo"><IconSlot name="flask-conical" />Demo mode</span>}
            <ThemeToggle />
          </header>
          <Routes />
        </div>
      </div>
    </ConnContext.Provider>
  );
}

// `client` replaces the HTTP/mock client (tests drive the whole app with a scripted one).
export function App({ search = window.location.search, client: injected }: { search?: string; client?: Client }) {
  const config: AppConfig = useMemo(() => parseConfig(search), [search]);
  const value = useMemo(() => {
    const client = injected ?? createClient({ base: config.api, mock: config.mock, speed: config.speed });
    return { client, store: new RecentStore(client.label, config.mock), config };
  }, [config, injected]);
  return <AppContext.Provider value={value}><Shell /></AppContext.Provider>;
}
