// Report tab: the markdown report (claims that cite results are clickable), claim coverage, charts
// drawn from the result previews, and the stored results with their SQL.
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { chooseChart } from "../lib/charts";
import { TERMINAL } from "../lib/events";
import { coverageOf, matchRows, stepArtifactsOf, type Figure } from "../lib/evidence";
import { fmtNumber } from "../lib/format";
import type { RunController, RunSnapshot } from "../run/controller";
import { Chart } from "./Chart";
import { Icon } from "./Icon";
import { Markdown, type ClaimInfo } from "./Markdown";
import { Chip, CopyButton, DataTable, EmptyState, SqlBlock } from "./ui";

export interface Highlight {
  key: string;
  claim: number;
  ids: string[];
  figures: Figure[];
}

export interface ReportUi {
  open: Set<string>;
  setOpen: (fn: (s: Set<string>) => Set<string>) => void;
  highlight: Highlight | null;
  setHighlight: (h: Highlight | null) => void;
}

// Rows of artifact `aid` that hold the figures of the statement picked in the report.
function evidenceRows(snap: RunSnapshot, hl: Highlight | null, aid: string): Set<number> | null {
  const d = snap.loaded[aid];
  if (!hl || !hl.ids.includes(aid) || !d || !("preview" in d)) return null;
  return new Set(matchRows(d.preview.columns, d.preview.rows, hl.figures).rows);
}

const findArtifactEl = (aid: string): HTMLElement | undefined => [...document.querySelectorAll<HTMLElement>(".artifact")].find((el) => el.dataset.artifactId === aid);

export function ReportPanel({ snap, ctl, ui, elapsed }: { snap: RunSnapshot; ctl: RunController; ui: ReportUi; elapsed: string }) {
  const { st, run, status } = snap;
  const rep = run?.report ? { kind: run.report_kind ?? "full", markdown: run.report, truncated: false } : st.report;
  const root = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(900);

  useLayoutEffect(() => {
    const measure = (): void => { if (root.current?.clientWidth) setWidth(root.current.clientWidth); };
    measure();
    let t: ReturnType<typeof setTimeout> | undefined;
    const onResize = (): void => { clearTimeout(t); t = setTimeout(measure, 160); };
    window.addEventListener("resize", onResize);
    return () => { clearTimeout(t); window.removeEventListener("resize", onResize); };
  }, []);

  const hasReport = Boolean(rep);
  useEffect(() => { if (hasReport) void ctl.loadArtifacts(); }, [hasReport, ctl]);

  const stepArtifacts = stepArtifactsOf(st.rows);
  const openArtifact = useCallback((aid: string, open: boolean): void => {
    ui.setOpen((s) => { const n = new Set(s); if (open) n.add(aid); else n.delete(aid); return n; });
    if (open) {
      void ctl.loadArtifact(aid).then(() => findArtifactEl(aid)?.scrollIntoView?.({ block: "nearest" }));
    }
  }, [ctl, ui]);

  const showEvidence = useCallback((claim: ClaimInfo, preferred: string | null): void => {
    void preferred;
    ui.setHighlight({ key: String(Date.now()), claim: claim.index, ids: claim.ids, figures: claim.figures });
    ui.setOpen((s) => new Set([...s, ...claim.ids]));
    void Promise.all(claim.ids.map((a) => ctl.loadArtifact(a))).then(() => {
      const first = document.querySelector<HTMLElement>(".artifact .is-evidence") ?? findArtifactEl(claim.ids[0]);
      first?.scrollIntoView?.({ block: "center" });
    });
  }, [ctl, ui]);

  if (!rep) {
    if (TERMINAL.includes(status)) {
      const lastErr = [...st.rows].reverse().find((r) => r.kind === "error");
      return <EmptyState title={status === "cancelled" ? "Run cancelled" : "No report was produced"} text={run?.error || (lastErr ? lastErr.detail || lastErr.title : "The run ended before it wrote a report. The activity tab shows what happened.")} />;
    }
    return (
      <div className="empty">
        <span className="spinner" aria-hidden="true" />
        <h2>The report is not ready yet</h2>
        <p className="muted">It appears here when the run finishes. The activity tab shows progress.</p>
      </div>
    );
  }

  const cov = coverageOf(rep.markdown);
  const budgets = run?.budgets_used ? Object.entries(run.budgets_used).filter(([, v]) => ["number", "string"].includes(typeof v)) : [];
  const stat = (k: string, v: string): ReactNode => <div className="stat" key={k}><dt>{k}</dt><dd>{v}</dd></div>;
  const partial = rep.kind === "partial";
  const w = Math.max(300, Math.min(760, width - 64));

  const charts: ReactNode[] = [];
  for (const a of (snap.artifacts ?? []).slice(0, 8)) {
    const d = snap.loaded[a.artifact_id];
    if (!d || !("preview" in d)) continue;
    const m = chooseChart(d.preview.columns, d.preview.rows);
    if (m.type === "table") continue;
    const hl = evidenceRows(snap, ui.highlight, a.artifact_id);
    charts.push(
      <li className="card chart-card" key={a.artifact_id}>
        <Chart
          model={m}
          width={w}
          highlight={hl}
          makeTable={() => <DataTable columns={d.preview.columns} rows={d.preview.rows} limit={100} highlight={hl} />}
          extra={<button type="button" className="btn btn--ghost btn--sm" onClick={() => openArtifact(a.artifact_id, true)}><Icon name="file-text" size={14} /><span>{a.artifact_id}</span></button>}
        />
      </li>,
    );
  }

  return (
    <div className="report" ref={root}>
      <div className="report__bar">
        <div className="report__tags">
          <Chip status={partial ? "retry" : "ok"} text={partial ? "Partial report" : "Full report"} />
          {status === "partial" || partial ? <span className="muted small">Budgets ran out or some steps failed; read the caveats.</span> : null}
          {cov ? (
            <Chip
              status={cov.supported === cov.total ? "ok" : "retry"}
              className="chip--coverage"
              title="Verification audit: statements with figures that trace to a stored result"
              ariaLabel={`Claim coverage: ${cov.supported} of ${cov.total} quantitative statements trace to a stored result, ${cov.pct} percent`}
            >
              <Icon name="shield-check" size={14} />{`Claim coverage ${cov.supported}/${cov.total} · ${cov.pct}%`}
            </Chip>
          ) : null}
        </div>
        <CopyButton text={rep.markdown} label="Copy markdown" />
      </div>
      {partial ? (
        <div className="banner banner--warn" role="note"><Icon name="circle-alert" size={16} /><p><b>Partial report. </b>Some steps did not finish, so parts of the question may be unanswered. The caveats list what is missing.</p></div>
      ) : null}
      {rep.truncated ? (
        <div className="banner banner--warn"><Icon name="circle-alert" size={16} /><p>This report was clipped inside the event stream. Open the run from the API for the full text.</p></div>
      ) : null}
      <dl className="stats">
        {stat("SQL queries", String(st.sqlCount))}
        {stat("Model calls", String(st.llmCalls))}
        {stat("Tokens", fmtNumber(st.tokens.in + st.tokens.out))}
        {stat("Elapsed", elapsed || "n/a")}
        {budgets.filter(([k]) => !/token|^elapsed_s$/i.test(k)).slice(0, 4).map(([k, v]) => stat(k === "retries_total" ? "Retries" : k[0].toUpperCase() + k.slice(1).replace(/_/g, " "), typeof v === "number" ? fmtNumber(v) : String(v)))}
      </dl>
      <article className="card report__body">
        <Markdown markdown={rep.markdown} evidence stepArtifacts={stepArtifacts} activeClaim={ui.highlight?.claim ?? null} onArtifact={(aid) => openArtifact(aid, true)} onClaim={showEvidence} />
      </article>
      {charts.length ? (
        <section className="section" aria-labelledby="charts-h">
          <div className="section__head"><h2 id="charts-h">Charts</h2></div>
          <ul className="artifacts charts">{charts}</ul>
        </section>
      ) : null}
      <section className="section" aria-labelledby="art-h">
        <div className="section__head"><h2 id="art-h">Artifacts</h2></div>
        <Artifacts snap={snap} ui={ui} onToggle={openArtifact} />
      </section>
    </div>
  );
}

function Artifacts({ snap, ui, onToggle }: { snap: RunSnapshot; ui: ReportUi; onToggle: (aid: string, open: boolean) => void }) {
  const list = snap.artifacts;
  if (list == null) return <p className="muted">Loading artifacts…</p>;
  if (!list.length) return <p className="muted">{snap.artifactsError ? `Could not load artifacts: ${snap.artifactsError}` : "This run stored no artifacts."}</p>;
  return (
    <ul className="artifacts">
      {list.map((a) => {
        const aid = a.artifact_id;
        const open = ui.open.has(aid);
        const data = snap.loaded[aid];
        const hl = evidenceRows(snap, ui.highlight, aid);
        const meta = [(a.tables ?? []).length ? `tables ${a.tables.join(", ")}` : null, a.row_count != null ? `${fmtNumber(a.row_count)} rows${a.truncated ? " (capped)" : ""}` : null].filter(Boolean).join(" · ");
        return (
          <li className={`card artifact${hl ? " is-cited" : ""}`} id={`art-${aid}`} data-artifact-id={aid} key={aid}>
            <div className="artifact__top">
              <span className="artifact__ic"><Icon name="file-text" size={16} /></span>
              <div className="artifact__name"><b>{aid}</b><small className="muted">{meta}</small></div>
              <button type="button" className="btn btn--secondary btn--sm" aria-expanded={open} onClick={() => onToggle(aid, !open)}><span>{open ? "Hide preview" : "Preview"}</span></button>
            </div>
            {open ? (
              data && "error" in data ? <p className="form-error" role="alert">{data.error}</p>
                : data ? (
                  <div>
                    {hl ? (
                      <p className={`evidence-note small${hl.size ? "" : " is-none"}`} role="status">
                        {hl.size ? `${hl.size} row${hl.size === 1 ? "" : "s"} hold the figures from the statement you picked.` : ui.highlight?.figures.length ? "No cell in this preview holds the figures from that statement; it may be a derived number or sit beyond the preview rows." : "That statement cites this result but states no figure to locate."}
                      </p>
                    ) : null}
                    <DataTable columns={data.preview.columns} rows={data.preview.rows} limit={100} highlight={hl} />
                    {data.preview.preview_truncated ? <p className="muted small">{`Showing the first ${data.preview.preview_rows} of ${fmtNumber(data.row_count)} rows.`}</p> : null}
                    {data.sql ? <SqlBlock sql={data.sql} label={`SQL · ${data.elapsed_ms} ms`} /> : null}
                  </div>
                ) : <p className="muted">Loading preview…</p>
            ) : null}
          </li>
        );
      })}
    </ul>
  );
}
