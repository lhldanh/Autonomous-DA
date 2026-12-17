import test from "node:test";
import assert from "node:assert/strict";
import { actionsFor, listQuery, provenance, runHref, memoryHref, memoryErrorText, statusLabel, MEMORY_OFF } from "../memory.js";
import { newState, applyEvent, isHandled } from "../render.js";

test("actionsFor mirrors the API's transitions", () => {
  assert.deepEqual(actionsFor("candidate"), { approve: true, reject: true, edit: true, remove: true });
  assert.deepEqual(actionsFor("approved"), { approve: false, reject: false, edit: true, remove: true });
  assert.deepEqual(actionsFor("stale"), { approve: true, reject: true, edit: false, remove: true });
  for (const s of ["rejected", "superseded"]) assert.deepEqual(actionsFor(s), { approve: false, reject: false, edit: false, remove: true });
});

test("listQuery drops empty and unknown filters and clamps paging", () => {
  assert.equal(listQuery(), "limit=50&offset=0");
  assert.equal(listQuery({ status: "stale", kind: "caveat", text: "  rev  ", limit: 500, offset: -3 }), "status=stale&kind=caveat&text=rev&limit=100&offset=0");
  assert.equal(listQuery({ status: "bogus" }), "limit=50&offset=0");
  assert.equal(new URLSearchParams(listQuery({ text: "a&b=c" })).get("text"), "a&b=c");
});

test("provenance links the source run and de-duplicates runs", () => {
  const p = provenance({ version: 2, source_run_id: "r1", source_agent_run_id: "a1", evidence: [{ kind: "finding", id: "f1", run_id: "r1" }, { kind: "finding", id: "f2", run_id: "r2" }] });
  assert.equal(p.runId, "r1");
  assert.deepEqual(p.runIds, ["r1", "r2"]);
  assert.equal(p.evidence.length, 2);
  assert.equal(provenance({ version: 1 }).runId, null);
});

test("hrefs are encoded", () => {
  assert.equal(runHref("a/b"), "#/run/a%2Fb");
  assert.equal(memoryHref("m 1"), "#/memory/m%201");
});

test("error texts and labels", () => {
  assert.match(memoryErrorText("demo_replay_only"), /read-only/);
  assert.equal(memoryErrorText("nope"), null);
  assert.ok(MEMORY_OFF.has("memory_admin_disabled"));
  assert.equal(statusLabel("stale"), "Stale");
  assert.equal(statusLabel(undefined), "unknown");
});

test("memory_used events fill the run's memories once each and render as a row", () => {
  const st = newState();
  const ev = (seq, memories) => ({ seq, event_type: "tool_result", node: "memory_manager", payload: { kind: "memory_used", memories } });
  const m1 = { id: "m1", key: "revenue", kind: "metric_definition", version: 2 };
  applyEvent(st, ev(1, [m1]));
  applyEvent(st, ev(2, [m1, { id: "m2", key: "tz", kind: "caveat", version: 1 }]));
  assert.deepEqual(st.memories.map((m) => m.id), ["m1", "m2"]);
  assert.equal(st.rows.length, 2);
  assert.match(st.rows[1].title, /Used 2 workspace memories/);
  assert.ok(isHandled(ev(1, [m1])));
  applyEvent(st, ev(3, undefined));
  assert.equal(st.memories.length, 2);
});
