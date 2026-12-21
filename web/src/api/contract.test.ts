import { expect, test } from "vitest";
import { contract, validate } from "../test/contract";
import { generateContractTypes } from "./contractTypes";
import { AGENT_STATUSES, EVENT_TYPES, RUN_STATUSES, SSE_END_EVENT_NAME, SSE_EVENT_NAME, TERMINAL_STATUSES } from "./contract.gen";

test("contract.gen.ts is exactly what web/contract.json generates (client types cannot drift)", async () => {
  await expect(generateContractTypes(contract)).toMatchFileSnapshot("./contract.gen.ts");
});

test("the generated runtime constants equal the contract lists", () => {
  expect([...RUN_STATUSES]).toEqual(contract.statuses);
  expect([...TERMINAL_STATUSES]).toEqual(contract.terminal_statuses);
  expect([...EVENT_TYPES]).toEqual(contract.event_types);
  expect([...AGENT_STATUSES]).toEqual(contract.agent_statuses);
  expect(SSE_EVENT_NAME).toBe(contract.sse.event_name);
  expect(SSE_END_EVENT_NAME).toBe(contract.sse.end_event_name);
});

test("a contract change is visible in the generated types", () => {
  const changed = structuredClone(contract);
  (changed.shapes.run_accepted as Record<string, string>).brand_new_field = "string";
  expect(generateContractTypes(changed)).not.toBe(generateContractTypes(contract));
  expect(generateContractTypes(changed)).toContain("brand_new_field: string;");
});

test("the validator mirrors the spec language of contract.json", () => {
  expect(validate({ run_id: 1 }, { run_id: "string" })).not.toEqual([]);
  expect(validate({}, { run_id: "string" })).not.toEqual([]);
  expect(validate("x", "enum:a|b")).not.toEqual([]);
  expect(validate(null, "string?")).toEqual([]);
  expect(validate({ a: [1, "x"] }, { a: ["integer"] })).not.toEqual([]);
});

test("contract.json is self-consistent: every $ref resolves", () => {
  const refs: string[] = [];
  const walk = (s: unknown): void => {
    if (Array.isArray(s)) s.forEach(walk);
    else if (s && typeof s === "object") {
      for (const [k, v] of Object.entries(s)) {
        if (k === "$ref" && typeof v === "string") refs.push(v);
        else walk(v);
      }
    }
  };
  walk(contract.shapes);
  expect(refs.length).toBeGreaterThan(0);
  for (const r of refs) expect(contract.shapes[r], r).toBeDefined();
  expect(contract.statuses).toContain("paused");
});
