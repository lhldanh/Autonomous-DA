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
  const recent = useRecent(store).slice(0, 6);
  const label = ({ live: "Live", polling: "Polling", reconnecting: "Reconnecting", disconnected: "Disconnected", idle: "Idle" } as const)[conn];
  const kind = config.mock ? "Mock backend" : client.label.replace(/^https?:\/\//, "");
  const dot = conn === "live" ? "ok" : conn === "idle" ? "plain" : conn === "disconnected" ? "error" : "retry";
  const cur = (name: string): "page" | undefined => (route.name === name || (name === "runs" && route.name === "run") ? "page" : undefined);
  return (
    <aside className="side" aria-label="Console navigation">
      <a className="brand" href="#/" aria-label="DataWorker, new run">
        <span className="mark" aria-hidden="true" />
        <span className="brand__text"><b>DataWorker</b><small>Run console</small></span>
      </a>
      <nav className="side__nav" aria-label="Primary">
        <a className="nav-item" href="#/" data-nav="new" aria-current={cur("new")}><IconSlot name="play" /><span>New run</span></a>
        <a className="nav-item" href="#/runs" data-nav="runs" aria-current={cur("runs")}><IconSlot name="list-checks" /><span>Runs</span></a>
        <a className="nav-item" href="#/memory" data-nav="memory" aria-current={cur("memory")}><IconSlot name="database" /><span>Memory</span></a>
      </nav>
      <section className="side__recent" aria-labelledby="recent-h">
        <h2 id="recent-h" className="label">Recent</h2>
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
        <div id="conn" className="conn" role="status" aria-live="polite">
          <i className={`dot dot--${dot}`} aria-hidden="true" />
          <span className="conn__text"><b>{kind}</b><small>{config.mock ? `Scripted sample data · ${label}` : label}</small></span>
        </div>
      </div>
    </aside>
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
    const objective = config.seed === "revenue" ? EXAMPLES[0] : config.seed === "fanout" ? EXAMPLES[4] : EXAMPLES[1];
    void client.createRun(objective).then(({ run_id: id }) => {
      store.upsert({ id, objective, ts: Date.now(), status: "running", auto: config.auto });
      navigate(runHref(id));
    });
  }, [client, store, config]);
}

function Shell() {
  const [conn, setConn] = useState<ConnState>("idle");
  useSeed();
  return (
    <ConnContext.Provider value={setConn}>
      <a className="skip-link" href="#main">Skip to content</a>
      <div className="shell">
        <Sidebar conn={conn} />
        <Routes />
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
