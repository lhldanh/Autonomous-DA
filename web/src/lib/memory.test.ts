import { describe, expect, test } from "vitest";
import { actionsFor, listQuery, MEMORY_OFF, memoryErrorText, provenance, statusLabel } from "./memory";
import { isHandled, applyEvent, newState } from "./events";
import { memoryHref, runHref } from "./urls";
import type { Loose } from "./loose";

describe("memory logic", () => {
  test("actionsFor mirrors the API's transitions", () => {
    expect(actionsFor("candidate")).toEqual({ approve: true, reject: true, edit: true, remove: true });
    expect(actionsFor("approved")).toEqual({ approve: false, reject: false, edit: true, remove: true });
    expect(actionsFor("stale")).toEqual({ approve: true, reject: true, edit: false, remove: true });
    for (const s of ["rejected", "superseded"]) expect(actionsFor(s)).toEqual({ approve: false, reject: false, edit: false, remove: true });
  });

  test("listQuery drops empty and unknown filters and clamps paging", () => {
    expect(listQuery()).toBe("limit=50&offset=0");
    expect(listQuery({ status: "stale", kind: "caveat", text: "  rev  ", limit: 500, offset: -3 })).toBe("status=stale&kind=caveat&text=rev&limit=100&offset=0");
    expect(listQuery({ status: "bogus" })).toBe("limit=50&offset=0");
    expect(new URLSearchParams(listQuery({ text: "a&b=c" })).get("text")).toBe("a&b=c");
  });

  test("provenance links the source run and de-duplicates runs", () => {
    const p = provenance({ version: 2, source_run_id: "r1", source_agent_run_id: "a1", evidence: [{ kind: "finding", id: "f1", run_id: "r1" }, { kind: "finding", id: "f2", run_id: "r2" }] } as Loose);
    expect(p.runId).toBe("r1");
    expect(p.runIds).toEqual(["r1", "r2"]);
    expect(p.evidence).toHaveLength(2);
    expect(provenance({ version: 1 } as Loose).runId).toBeNull();
  });

  test("hrefs are encoded", () => {
    expect(runHref("a/b")).toBe("#/run/a%2Fb");
    expect(memoryHref("m 1")).toBe("#/memory/m%201");
  });

  test("error texts and labels", () => {
    expect(memoryErrorText("demo_replay_only")).toMatch(/read-only/);
    expect(memoryErrorText("nope")).toBeNull();
    expect(MEMORY_OFF.has("memory_admin_disabled")).toBe(true);
    expect(statusLabel("stale")).toBe("Stale");
    expect(statusLabel(undefined)).toBe("unknown");
  });

  test("memory_used events fill the run's memories once each and render as a row", () => {
    const st = newState();
    const ev = (seq: number, memories?: Loose[]): Loose => ({ seq, event_type: "tool_result", node: "memory_manager", payload: { kind: "memory_used", memories } });
    const m1 = { id: "m1", key: "revenue", kind: "metric_definition", version: 2 };
    applyEvent(st, ev(1, [m1]));
    applyEvent(st, ev(2, [m1, { id: "m2", key: "tz", kind: "caveat", version: 1 }]));
    expect(st.memories.map((m) => m.id)).toEqual(["m1", "m2"]);
    expect(st.rows).toHaveLength(2);
    expect(st.rows[1].title).toMatch(/Used 2 workspace memories/);
    expect(isHandled(ev(1, [m1]))).toBe(true);
    applyEvent(st, ev(3, undefined));
    expect(st.memories).toHaveLength(2);
  });
});
