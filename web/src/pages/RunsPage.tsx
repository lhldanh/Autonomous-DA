import { useEffect } from "react";
import { useApp } from "../app/context";
import { useRecent } from "../app/useRecent";
import { EmptyState } from "../components/ui";
import { RunList } from "../components/RunList";
import { TERMINAL } from "../lib/events";

export function RunsPage() {
  const { client, store, config } = useApp();
  const list = useRecent(store);
  useEffect(() => { document.title = "Run history · DataWorker"; }, []);
  // refresh the status of runs that were not finished when this browser last saw them
  useEffect(() => {
    if (config.mock) return;
    let alive = true;
    store.all().filter((r) => !r.status || !TERMINAL.includes(r.status)).slice(0, 8).forEach(async (r) => {
      try { const d = await client.getRun(r.id); if (alive && d.status !== r.status) store.upsert({ id: r.id, status: d.status }); } catch { /* offline */ }
    });
    return () => { alive = false; };
  }, [client, store, config.mock]);
  return (
    <div className="page">
      <header className="page__head">
        <h1>Run history</h1>
        {list.length ? <button type="button" className="btn btn--secondary btn--sm" onClick={() => store.clear()}>Clear list</button> : null}
      </header>
      {list.length ? <RunList list={list} /> : (
        <EmptyState title="No runs yet" text={config.mock ? "Runs you start in this tab show up here until you reload." : "Runs you start from this browser show up here."} action={<a className="btn btn--primary" href="#/">New run</a>} />
      )}
      {list.length ? <p className="muted small">{config.mock ? "Mock runs are kept in memory only." : "Stored in this browser only (localStorage). Open one to reload it from the API."}</p> : null}
    </div>
  );
}
