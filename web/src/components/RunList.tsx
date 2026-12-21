import type { RecentRun } from "../app/recent";
import { runHref } from "../lib/urls";
import { RunChip } from "./ui";

export function RunList({ list }: { list: RecentRun[] }) {
  return (
    <ul className="runlist">
      {list.map((r) => {
        const when = r.ts ? new Date(r.ts) : null;
        return (
          <li key={r.id}>
            <a className="runlist__item card card--link" href={runHref(r.id)}>
              <span className="runlist__obj">{r.objective ?? r.id}</span>
              <span className="runlist__meta">
                <RunChip status={r.status ?? ""} />
                {when ? <time className="muted small" dateTime={when.toISOString()}>{when.toLocaleString()}</time> : null}
                <code className="id">{r.id}</code>
              </span>
            </a>
          </li>
        );
      })}
    </ul>
  );
}
