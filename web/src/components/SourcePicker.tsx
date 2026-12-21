// Data source picker: the built-in dataset, an uploaded file or a live read-only database. Hidden
// when the server has the feature off (404) or on a mock backend; asks for the token when the
// server wants one (403).
import { useEffect, useRef, useState, type FormEvent } from "react";
import { useApp } from "../app/context";
import type { Datasource, Relationship } from "../api/types";
import { Icon } from "./Icon";

type Fail = { message: string; status?: number };

function Joins({ id }: { id: string }) {
  const ds = useApp().client.datasources!;
  const [items, setItems] = useState<Relationship[]>([]);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let live = true;
    ds.relationships(id).then((page) => { if (live) setItems(page.items ?? []); }, () => { if (live) setItems([]); });
    return () => { live = false; };
  }, [ds, id, tick]);
  if (!items.length) return null;
  const decide = async (v: Relationship, decision: string): Promise<void> => {
    await ds.decide(id, v.key, v.status === decision ? null : decision);
    setTick((t) => t + 1);
  };
  return (
    <div className="source__joins" aria-live="polite">
      <p className="label">Inferred joins</p>
      <ul className="joinlist">
        {items.map((v) => (
          <li className="join" key={v.key}>
            <span className="join__pair">{`${v.left} → ${v.right}`}</span>
            <span className="muted small">{`${Math.round(v.confidence * 100)}% · ${v.cardinality.replace(/_/g, " ")}${v.status === "suggested" ? (v.used ? " · in use" : " · not used") : ` · ${v.status}`}`}</span>
            <button type="button" className="btn btn--ghost" onClick={() => void decide(v, "accepted")}>{v.status === "accepted" ? "Undo" : "Accept"}</button>
            <button type="button" className="btn btn--ghost" onClick={() => void decide(v, "rejected")}>{v.status === "rejected" ? "Undo" : "Reject"}</button>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function SourcePicker({ onChange }: { onChange: (src: Datasource | null) => void }) {
  const { client } = useApp();
  const ds = client.datasources;
  const [shown, setShown] = useState(false);
  const [needsToken, setNeedsToken] = useState(false);
  const [liveEnabled, setLiveEnabled] = useState(false);
  const [sources, setSources] = useState<Datasource[]>([]);
  const [selected, setSelected] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [token, setToken] = useState("");
  const [live, setLive] = useState({ dialect: "postgresql", name: "", host: "", port: "", db: "", user: "", pw: "" });
  const [liveOpen, setLiveOpen] = useState(false);
  const [liveError, setLiveError] = useState("");
  const file = useRef<HTMLInputElement>(null);

  const [reload, setReload] = useState(0);
  useEffect(() => {
    if (!ds) return;
    let live = true;
    ds.list().then((page) => {
      if (!live) return;
      setSources(page.items ?? []);
      setLiveEnabled(Boolean(page.live_enabled));
      setNeedsToken(false); setError("");
      setShown(true);
    }, (e: Fail) => {
      if (!live) return;
      if (e.status === 403) { setShown(true); setNeedsToken(true); setError(reload ? e.message : ""); }
      else if (e.status !== 404) { setShown(true); setError(e.message); }
    });
    return () => { live = false; };
  }, [ds, reload]);

  const current = sources.find((s) => s.id === selected) ?? null;
  useEffect(() => { onChange(current); }, [current, onChange]);

  if (!ds || !shown) return null;

  const upload = async (f: File): Promise<void> => {
    setError(""); setBusy(true);
    try { const made = await ds.upload(f); setSources((s) => [made, ...s]); setSelected(made.id); }
    catch (ex) { setError((ex as Error).message); }
    finally { setBusy(false); }
  };
  const remove = async (): Promise<void> => {
    if (!selected) return;
    try { await ds.remove(selected); setSources((s) => s.filter((x) => x.id !== selected)); setSelected(""); } catch (ex) { setError((ex as Error).message); }
  };
  const connect = async (e: FormEvent): Promise<void> => {
    e.preventDefault(); setLiveError(""); setBusy(true);
    try {
      const made = await ds.connectLive(live.name.trim() || live.db.trim(), {
        dialect: live.dialect, host: live.host.trim(), port: live.port ? Number(live.port) : null,
        database: live.db.trim(), user: live.user.trim(), password: live.pw,
      });
      setLive((l) => ({ ...l, pw: "" }));
      setSources((s) => [made, ...s]); setSelected(made.id); setLiveOpen(false);
    } catch (ex) { setLiveError((ex as Error).message); }
    finally { setBusy(false); }
  };
  const field = (key: keyof typeof live, ph: string, type = "text") => (
    <input className="field" type={type} placeholder={ph} aria-label={ph} autoComplete="off" value={live[key]} onChange={(e) => setLive((l) => ({ ...l, [key]: e.target.value }))} />
  );

  return (
    <section className="source" aria-label="Data source selection">
      <div className="source__row">
        <label id="source-h" htmlFor="source-select">
          <Icon name="database" /><span className="sr-only">Data source</span>
          <select aria-label="Data source" id="source-select" className="field field--select" disabled={needsToken} value={selected} onChange={(e) => setSelected(e.target.value)}>
            <option value="">Olist dataset</option>
            {sources.map((s) => <option key={s.id} value={s.id}>{`${s.name} (${s.tables.length} table${s.tables.length === 1 ? "" : "s"})`}</option>)}
          </select>
          <Icon name="chevron-down" size={14} />
        </label>
        <button type="button" aria-describedby="upload-hint" title="Upload SQLite, CSV, TSV or Excel data" className="btn btn--ghost" disabled={busy || needsToken} aria-busy={busy ? "true" : undefined} onClick={() => file.current?.click()}>
          <Icon name="upload" size={16} />Upload file
        </button>
        {current ? <button type="button" className="btn btn--ghost" onClick={() => void remove()}>Remove</button> : null}
        <input ref={file} type="file" id="source-file" hidden accept=".sqlite,.sqlite3,.db,.csv,.tsv,.xlsx" onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) void upload(f); }} />
      </div>
      <p className="sr-only" id="upload-hint">Upload a .sqlite/.db, .csv or .xlsx file. It is read as data only; SQL scripts are refused and nothing in the file is executed.</p>
      <div className="source__tables muted small" aria-live="polite">
        {current ? current.tables.map((t) => (t.rows == null ? t.name : `${t.name} (${t.rows.toLocaleString()} rows)`)).join(", ") : ""}
      </div>
      {current ? <Joins id={current.id} /> : null}
      {liveEnabled ? (
        <details className="source__live" open={liveOpen} onToggle={(e) => setLiveOpen(e.currentTarget.open)}>
          <summary>Connect a database</summary>
          <form className="source__form" onSubmit={(e) => void connect(e)}>
            <select className="field field--select" aria-label="Database type" value={live.dialect} onChange={(e) => setLive((l) => ({ ...l, dialect: e.target.value }))}>
              <option value="postgresql">PostgreSQL</option>
              <option value="mysql">MySQL</option>
            </select>
            {field("name", "Name")}{field("host", "Host")}{field("port", "Port", "number")}{field("db", "Database")}{field("user", "Read-only user")}{field("pw", "Password", "password")}
            <button type="submit" className="btn btn--secondary btn--sm" disabled={busy}>Connect</button>
            {liveError ? <p className="form-error" role="alert">{liveError}</p> : null}
          </form>
          <p className="muted small">Use a read-only role. A role that can write is refused. The password is stored encrypted and never shown again.</p>
        </details>
      ) : null}
      {needsToken ? (
        <form className="source__token" onSubmit={(e) => { e.preventDefault(); ds.setToken(token.trim()); setToken(""); setReload((n) => n + 1); }}>
          <input className="field" type="password" placeholder="Data source token" autoComplete="off" aria-label="Data source token" value={token} onChange={(e) => setToken(e.target.value)} />
          <button className="btn btn--secondary btn--sm" type="submit">Unlock</button>
        </form>
      ) : null}
      {error ? <p className="form-error" role="alert">{error}</p> : null}
    </section>
  );
}
