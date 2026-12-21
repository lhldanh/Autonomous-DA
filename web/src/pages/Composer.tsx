import { useEffect, useRef, useState, type FormEvent } from "react";
import { useApp } from "../app/context";
import { DataWave } from "../components/DataWave";
import { Icon } from "../components/Icon";
import { RunList } from "../components/RunList";
import { SourcePicker } from "../components/SourcePicker";
import type { Datasource, DemoFixture, ReplaySpeed, RunOptions } from "../api/types";
import { useRecent } from "../app/useRecent";
import { navigate } from "../app/router";
import { runHref } from "../lib/urls";

const stamp = (): number => Date.now();

export const EXAMPLES = [
  { title: "Revenue", chart: "trend", question: "What was the total revenue in 2017?" },
  { title: "Order volume", chart: "bars", question: "How did monthly order volume change in 2017?" },
  { title: "Delivery impact", chart: "curves", question: "Do late deliveries lead to lower review scores?" },
  { title: "Top categories", chart: "bars", question: "Which product categories had the highest revenue in 2017?" },
  { title: "Order status", chart: "curves", question: "Which order statuses are most common?" },
  { title: "Growth drivers", chart: "trend", question: "Which categories drove monthly order growth in 2017?" },
];

function Suggestions({ onPick }: { onPick: (question: string) => void }) {
  const [start, setStart] = useState(0);
  return (
    <section className="section examples" aria-labelledby="examples-h">
      <div className="section__head">
        <h2 id="examples-h">Try an example</h2>
        <button className="btn btn--ghost" onClick={() => setStart((start + 3) % EXAMPLES.length)}>
          <Icon name="refresh" size={14} />More examples
        </button>
      </div>
      <div className="examples__grid" aria-live="polite">
        {EXAMPLES.slice(start, start + 3).map(({ title, chart, question }) => (
          <button key={title} className={`example example--${chart}`} aria-label={question} onClick={() => onPick(question)}>
            <span className="example__title">{title}<Icon name="diagonal" /></span>
            {question}
          </button>
        ))}
      </div>
    </section>
  );
}

const LIMITS: Array<[keyof RunOptions, string, string]> = [
  ["max_steps", "Max steps", "e.g. 12"],
  ["max_tokens", "Max tokens", "e.g. 60000"],
  ["max_seconds", "Max seconds", "e.g. 300"],
];

// Replay-only servers (DEMO_REPLAY_ONLY=1) answer GET /demo/runs with a curated catalog: the page
// shows it instead of a free-text box. Any other answer means a normal server.
function useReplayCatalog(): DemoFixture[] | null {
  const { client } = useApp();
  const [catalog, setCatalog] = useState<DemoFixture[] | null>(null);
  useEffect(() => {
    let alive = true;
    client.demo?.catalog().then((c) => { if (alive && Array.isArray(c?.fixtures)) setCatalog(c.fixtures); }, () => {});
    return () => { alive = false; };
  }, [client]);
  return catalog;
}

function ReplayPicker({ fixtures }: { fixtures: DemoFixture[] }) {
  const { client, store } = useApp();
  const [speed, setSpeed] = useState<ReplaySpeed>("4x");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState("");
  const start = async (f: DemoFixture): Promise<void> => {
    setError(""); setBusy(f.id);
    try {
      const { run_id: id } = await client.demo!.start(f.id, speed);
      store.upsert({ id, objective: f.objective, ts: stamp(), status: "running" });
      navigate(runHref(id));
    } catch (ex) {
      setError((ex as Error).message); setBusy(null);
    }
  };
  return (
    <div className="card composer replay">
      <div className="banner banner--info" role="note">
        <Icon name="flask-conical" size={16} />
        <p><b>Replay demo. </b>Pick a recorded run and watch it replay. Nothing is computed here: no model and no database, and nothing you type reaches an engine.</p>
      </div>
      <div className="source__row">
        <label className="label" htmlFor="replay-speed">Replay speed</label>
        <select id="replay-speed" className="field field--select" value={speed} onChange={(e) => setSpeed(e.target.value as ReplaySpeed)}>
          <option value="1x">1x (as recorded)</option>
          <option value="4x">4x</option>
          <option value="instant">Instant</option>
        </select>
      </div>
      <ul className="runlist" aria-label="Recorded runs">
        {fixtures.map((f) => (
          <li key={f.id}>
            <button type="button" className="runlist__item card card--link" disabled={busy !== null} aria-busy={busy === f.id ? "true" : undefined} onClick={() => void start(f)}>
              <span className="runlist__obj">{f.title}</span>
              <span className="muted small">{f.objective}</span>
              {f.description ? <span className="muted small">{f.description}</span> : null}
              <span className="runlist__meta muted small">{`${f.event_count} events${f.has_clarification ? " · asks a question" : ""}${f.outcome ? ` · ${f.outcome}` : ""}`}</span>
            </button>
          </li>
        ))}
      </ul>
      {error ? <p className="form-error" role="alert">{error}</p> : null}
    </div>
  );
}

export function Composer() {
  const { client, store, config } = useApp();
  const recent = useRecent(store).slice(0, 3);
  const catalog = useReplayCatalog();
  const [objective, setObjective] = useState("");
  const [auto, setAuto] = useState(false);
  const [source, setSource] = useState<Datasource | null>(null);
  const [limits, setLimits] = useState<Record<string, string>>({});
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const area = useRef<HTMLTextAreaElement>(null);
  useEffect(() => { document.title = "New run · DataWorker"; }, []);

  const edit = (value: string) => { setObjective(value); setError(""); };

  const submit = async (e?: FormEvent): Promise<void> => {
    e?.preventDefault();
    if (busy) return;
    const text = objective.trim();
    if (!text) { setError("Write a question first."); area.current?.focus(); return; }
    setError(""); setBusy(true);
    try {
      const options: Record<string, number | string> = {};
      for (const [key] of LIMITS) {
        const n = Number(limits[key]);
        if (limits[key] && Number.isFinite(n) && n > 0) options[key] = Math.floor(n);
      }
      if (source) options.datasource_id = source.id;
      const { run_id: id } = await client.createRun(text, options as RunOptions);
      store.upsert({ id, objective: text, ts: stamp(), status: "running", auto });
      navigate(runHref(id));
    } catch (ex) {
      setError((ex as Error).message);
      setBusy(false);
    }
  };

  return (
    <div className="page page--compose">
      <header className="hero">
        <DataWave />
        <h1>{catalog ? "Explore a recorded analysis" : "What would you like to analyze?"}</h1>
        {!catalog && <p className="lead">Ask a question and get a report with the results and the SQL behind them.</p>}
      </header>
      {catalog ? <ReplayPicker fixtures={catalog} /> : (
        <>
          <div className="composer">
            <form id="run-form" onSubmit={submit} noValidate>
              <label className="sr-only" htmlFor="objective">Objective</label>
              <textarea
                ref={area}
                id="objective"
                className="field field--area"
                rows={3}
                maxLength={2000}
                placeholder="Ask a question about your data…"
                aria-describedby="objective-hint"
                required
                value={objective}
                onChange={(e) => edit(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
                    e.preventDefault();
                    void submit();
                  }
                }}
              />
            </form>
            <div className="composer__foot">
              <div className="composer__source">
                <SourcePicker onChange={setSource} />
                <span className="dataset"><Icon name="database" />{config.mock ? "Sample dataset" : "Default dataset"}</span>
              </div>
              <label className="switch" htmlFor="opt-auto" title="Accept suggested answers to clarification questions automatically">
                <input type="checkbox" id="opt-auto" role="switch" checked={auto} onChange={(e) => setAuto(e.target.checked)} />
                <i className="switch__ui" aria-hidden="true" />
                <span>Auto-answer<span className="sr-only"> clarifications with the suggested option</span></span>
              </label>
              <button type="submit" form="run-form" className="btn btn--primary" disabled={busy} aria-busy={busy || undefined}>
                Start run<Icon name="arrow" size={17} />
              </button>
            </div>
            {error ? <p className="form-error" role="alert">{error}</p> : null}
          </div>
          <div className="composer__hint" id="objective-hint">
            <span role="note">
              <Icon name={config.mock ? "flask-conical" : "shield-check"} size={14} />
              {config.mock ? "Scripted sample runs. Nothing is sent to a server." : "Read-only SQL. Runs use model tokens."}
            </span>
            <span><kbd>{/Mac|iPhone|iPad/.test(navigator.platform) ? "⌘" : "Ctrl"}</kbd><kbd>Enter</kbd>to start</span>
          </div>
          <details className="source__live limits">
            <summary>Run limits</summary>
            <div className="source__form">
              {LIMITS.map(([key, label, ph]) => (
                <input key={key} className="field" type="number" min={1} inputMode="numeric" placeholder={`${label}, ${ph}`} aria-label={label} value={limits[key] ?? ""} onChange={(e) => setLimits((l) => ({ ...l, [key]: e.target.value }))} />
              ))}
            </div>
            <p className="muted small">Optional caps for this run. The server applies its own limits when a field is empty.</p>
          </details>
          {!source && <Suggestions onPick={(text) => { edit(text); area.current?.focus(); }} />}
        </>
      )}
      {recent.length ? (
        <section aria-labelledby="rc-h" className="section">
          <div className="section__head"><h2 id="rc-h">Recent runs</h2><a className="link" href="#/runs">All runs</a></div>
          <RunList list={recent} />
        </section>
      ) : null}
    </div>
  );
}
