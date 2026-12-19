// Line, bar and grouped-bar charts as React SVG. No library: geometry comes from lib/charts.ts and
// every label, tooltip and title is a React text child (column names and cells are untrusted data).
// Series colours come from CSS custom properties (--chart-1..4); marks also differ in shape (lines)
// or order (bars), so colour is never the only cue.
import { useId, useState, type ReactNode } from "react";
import { formatValue, labelStride, layoutChart, type ChartModel } from "../lib/charts";

const MARKERS = ["circle", "square", "diamond", "triangle"] as const;

function Marker({ kind, x, y, r, className, row, series, children }: { kind: (typeof MARKERS)[number]; x: number; y: number; r: number; className: string; row?: number; series?: number; children?: ReactNode }) {
  const data = { "data-row": row, "data-series": series };
  if (kind === "square") return <rect x={x - r} y={y - r} width={2 * r} height={2 * r} className={className} {...data}>{children}</rect>;
  if (kind === "diamond") return <path d={`M${x} ${y - r * 1.3}L${x + r * 1.3} ${y}L${x} ${y + r * 1.3}L${x - r * 1.3} ${y}Z`} className={className} {...data}>{children}</path>;
  if (kind === "triangle") return <path d={`M${x} ${y - r * 1.25}L${x + r * 1.2} ${y + r}L${x - r * 1.2} ${y + r}Z`} className={className} {...data}>{children}</path>;
  return <circle cx={x} cy={y} r={r} className={className} {...data}>{children}</circle>;
}

const describe = (m: ChartModel): string => {
  const names = m.series.map((s) => s.label).join(", ");
  const kind = m.type === "line" ? "Line chart" : m.type === "grouped" ? "Grouped bar chart" : "Bar chart";
  const first = m.categories[0]?.label, last = m.categories.at(-1)?.label;
  return `${kind} of ${names} by ${m.xLabel}, ${m.categories.length} values from ${first} to ${last}.`;
};

export function ChartSvg({ model: m, width = 640, highlight = null }: { model: ChartModel; width?: number; highlight?: Set<number> | null }) {
  const id = useId();
  const L = layoutChart(m, { width });
  const { plot } = L;
  const stride = L.orient === "h" ? 1 : labelStride(L.cats.length, plot.w, Math.max(...L.cats.map((c) => c.shown.length)));
  const kindName = m.type === "line" ? "Line" : m.type === "grouped" ? "Grouped bar" : "Bar";
  const tip = (si: number, i: number, v: number): string =>
    `${m.categories[i].label}: ${formatValue(v)}${m.series[si].unit ? ` ${m.series[si].unit}` : ""}${m.series.length > 1 ? ` (${m.series[si].label})` : ""}`;
  const hit = (row: number): string => (highlight?.has(row) ? " is-evidence" : "");
  const valueTitle = m.yLabel, catTitle = m.xLabel;
  return (
    <svg className="chart__svg" viewBox={`0 0 ${L.width} ${L.height}`} width={L.width} height={L.height} role="img" aria-labelledby={`${id}-t ${id}-d`}>
      <title id={`${id}-t`}>{`${kindName} chart: ${m.yLabel} by ${m.xLabel}`}</title>
      <desc id={`${id}-d`}>{describe(m)}</desc>
      <g className="chart__grid">
        {L.ticks.map((t, i) => (L.orient === "h"
          ? <line key={i} x1={t.pos} x2={t.pos} y1={plot.y} y2={plot.y + plot.h} className={t.value === 0 ? "chart__zero" : undefined} />
          : <line key={i} x1={plot.x} x2={plot.x + plot.w} y1={t.pos} y2={t.pos} className={t.value === 0 ? "chart__zero" : undefined} />))}
      </g>
      <g className="chart__axis">
        {L.ticks.map((t, i) => (L.orient === "h"
          ? <text key={`t${i}`} x={t.pos} y={plot.y + plot.h + 16} textAnchor="middle">{t.label}</text>
          : <text key={`t${i}`} x={plot.x - 6} y={t.pos + 4} textAnchor="end">{t.label}</text>))}
        {L.cats.map((c, i) => {
          if (i % stride) return null;
          const label = c.shown !== c.label ? <title>{c.label}</title> : null;
          return L.orient === "h"
            ? <text key={`c${i}`} x={plot.x - 8} y={c.pos + 4} textAnchor="end">{c.shown}{label}</text>
            : <text key={`c${i}`} x={c.pos} y={plot.y + plot.h + 16} textAnchor="middle">{c.shown}{label}</text>;
        })}
        <text className="chart__axis-title" x={4} y={12} textAnchor="start">{L.orient === "h" ? catTitle : valueTitle}</text>
        <text className="chart__axis-title" x={plot.x + plot.w / 2} y={L.height - 6} textAnchor="middle">{L.orient === "h" ? valueTitle : catTitle}</text>
      </g>
      <g className="chart__marks">
        {L.marks
          ? L.marks.map((k, i) => (
            <rect key={i} x={k.x} y={k.y} width={k.w} height={k.h} rx={2} className={`chart__bar s${k.series + 1}${hit(k.row)}`} data-row={k.row} data-series={k.series}>
              <title>{tip(k.series, k.i, k.value)}</title>
            </rect>
          ))
          : (L.lines ?? []).map((ln) => (
            <g key={ln.series}>
              {ln.points.length > 1
                ? <path d={ln.points.map((p, j) => `${j ? "L" : "M"}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join("")} className={`chart__line s${ln.series + 1}`} fill="none" />
                : null}
              {ln.points.map((p) => (
                <Marker key={p.i} kind={MARKERS[ln.series % MARKERS.length]} x={p.x} y={p.y} r={L.cats.length > 24 ? 2.2 : 3.6} className={`chart__dot s${ln.series + 1}${hit(p.row)}`} row={p.row} series={ln.series}>
                  <title>{tip(ln.series, p.i, p.value)}</title>
                </Marker>
              ))}
            </g>
          ))}
      </g>
    </svg>
  );
}

// A card body: header (title, legend, view-as-table toggle), the svg, and the table shown instead
// when the toggle is on.
export function Chart({ model: m, width = 640, makeTable, title = "", extra = null, highlight = null }: { model: ChartModel; width?: number; makeTable?: () => ReactNode; title?: string; extra?: ReactNode; highlight?: Set<number> | null }) {
  const [asTable, setAsTable] = useState(false);
  return (
    <div className={`chart chart--${m.type}`}>
      <div className="chart__head">
        <p className="chart__title">{title || `${m.yLabel} by ${m.xLabel}`}</p>
        {extra}
        {m.series.length > 1 ? (
          <ul className="chart__legend" aria-label="Series">
            {m.series.map((s, i) => (
              <li key={i}>
                <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
                  {m.type === "line"
                    ? <Marker kind={MARKERS[i % MARKERS.length]} x={7} y={7} r={4.2} className={`chart__dot s${i + 1}`} />
                    : <rect x={1} y={1} width={12} height={12} rx={3} className={`chart__bar s${i + 1}`} />}
                </svg>
                {s.label + (s.unit ? ` (${s.unit})` : "")}
              </li>
            ))}
          </ul>
        ) : null}
        {makeTable ? (
          <button type="button" className="btn btn--secondary btn--sm chart__toggle" aria-pressed={asTable} onClick={() => setAsTable((v) => !v)}>Data table</button>
        ) : null}
      </div>
      {asTable && makeTable
        ? <div className="chart__table">{makeTable()}</div>
        : <div className="chart__view"><ChartSvg model={m} width={width} highlight={highlight} /></div>}
    </div>
  );
}
