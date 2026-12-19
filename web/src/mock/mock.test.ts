import { describe, expect, test } from "vitest";
import { createMock } from "./mock";
import { contract, check } from "../test/contract";
import type { Loose } from "../lib/loose";

const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));
const must = (value: unknown, shape: string): void => expect(check(value, shape), shape).toEqual([]);

describe("mock backend", () => {
  test("plays a clarification pause and resumes on answer, in the real API shapes", async () => {
    const api = createMock({ speed: 0.01 });
    const accepted = await api.createRun("What was the total revenue in 2017?");
    must(accepted, "run_accepted");
    const id = accepted.run_id;
    const seen: Loose[] = [];
    let end: Loose | null = null;
    api.subscribe(id, { onEvent: (e) => seen.push(e), onState() {}, onEnd: (e) => { end = e; } });
    await wait(400);
    const paused = await api.getRun(id);
    must(paused, "run_view");
    expect(paused.status).toBe("paused");
    expect(paused.question).toMatch(/^q1: .*\n {2}a\) /s);
    expect(paused.report).toBeNull();
    expect(end!.status).toBe("paused");
    must(end, "sse_end");
    must(seen.find((e) => e.payload.kind === "clarification_asked")!.payload, "clarification_asked_payload");
    await expect(api.answer("nope", "a")).rejects.toMatchObject({ code: "run_not_found" });
    must(await api.answer(id, "a"), "cancel_response");
    await expect(api.answer(id, "a")).rejects.toMatchObject({ code: "not_waiting_for_answer", status: 409 });
    let end2: Loose | null = null;
    api.subscribe(id, { after: end!.last_seq, onEvent: (e) => seen.push(e), onState() {}, onEnd: (e) => { end2 = e; } });
    await wait(1500);
    const run = await api.getRun(id);
    must(run, "run_view");
    expect(run.status).toBe("succeeded");
    expect(run.question).toBeNull();
    expect(run.report!.includes("2017")).toBe(true);
    expect(end2!.status).toBe("succeeded");
    expect(seen.some((e) => e.payload.kind === "clarification_resolved" && /revenue = gross_merchandise_value/.test(JSON.stringify(e.payload)))).toBe(true);
    expect(seen.map((e) => e.seq)).toEqual(seen.map((_, i) => i + 1));
    for (const e of seen) must(e, "event");
  });

  test("artifacts match the list and detail shapes", async () => {
    const api = createMock({ speed: 0.01 });
    const { run_id: id } = await api.createRun("Do orders delivered later than estimated get lower review scores?");
    await wait(2500);
    expect((await api.getRun(id)).status).toBe("succeeded");
    const list = await api.artifacts(id);
    expect(list.length).toBeGreaterThanOrEqual(1);
    list.forEach((a) => must(a, "artifact_summary"));
    must(await api.artifact(id, list[0].artifact_id), "artifact_detail");
    await expect(api.artifact(id, "art-000000000000")).rejects.toMatchObject({ code: "artifact_not_found" });
  });

  test("cancel stops a running mock run with a cancelled status", async () => {
    const api = createMock({ speed: 1 });
    const { run_id: id } = await api.createRun("Do orders delivered later than estimated get lower review scores?");
    must(await api.cancel(id), "cancel_response");
    const deadline = Date.now() + 5000;
    while ((await api.getRun(id)).status !== "cancelled" && Date.now() < deadline) await wait(50);
    expect((await api.getRun(id)).status).toBe("cancelled");
  });

  test("seeds revenue, late and fanout are all available fixtures", async () => {
    for (const q of ["What was the total revenue in 2017?", "Do orders delivered later than estimated get lower review scores?", "How did monthly order volume develop in 2017, and which categories drove it?"]) {
      const api = createMock({ speed: 0.01 });
      const { run_id } = await api.createRun(q);
      must(await api.getRun(run_id), "run_view");
    }
  });

  test("contract.json is self-consistent", () => {
    for (const name of Object.keys(contract.shapes)) expect(contract.shapes[name]).toBeTruthy();
    expect(contract.statuses).toContain("paused");
    expect(contract.terminal_statuses).toContain("succeeded");
  });
});
