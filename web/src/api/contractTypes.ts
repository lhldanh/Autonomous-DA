// Generates `contract.gen.ts` (the client's wire types) from `web/contract.json`, the single
// source of truth for the API shapes the console relies on. `contract.test.ts` compares the
// committed file with this output, so the types cannot drift from the contract: change the
// contract, run `npm test -- -u`, review the diff.

export type ShapeSpec = string | ShapeSpec[] | { [key: string]: ShapeSpec };

export interface Contract {
  statuses: string[];
  terminal_statuses: string[];
  event_types: string[];
  agent_statuses: string[];
  sse: { event_name: string; end_event_name: string };
  shapes: Record<string, ShapeSpec>;
}

const pascal = (s: string): string =>
  s
    .split("_")
    .map((p) => p.charAt(0).toUpperCase() + p.slice(1))
    .join("");

const IDENT = /^[A-Za-z_$][\w$]*$/;
const lit = (s: string): string => JSON.stringify(s);

function tokenType(token: string): string {
  if (token.startsWith("enum:")) return token.slice(5).split("|").map(lit).join(" | ");
  switch (token) {
    case "string":
      return "string";
    case "integer":
    case "number":
      return "number";
    case "boolean":
      return "boolean";
    case "object":
      return "Record<string, unknown>";
    case "any":
      return "unknown";
    default:
      throw new Error(`unknown contract type token: ${token}`);
  }
}

export function specType(spec: ShapeSpec, indent = 0): string {
  const pad = "  ".repeat(indent + 1);
  if (typeof spec === "string") {
    const nullable = spec.endsWith("?");
    const t = tokenType(nullable ? spec.slice(0, -1) : spec);
    return nullable ? `${t.includes(" | ") ? `(${t})` : t} | null` : t;
  }
  if (Array.isArray(spec)) {
    const inner = specType(spec[0], indent);
    return inner.includes(" | ") || inner.includes("\n") ? `Array<${inner}>` : `${inner}[]`;
  }
  const ref = (spec as { $ref?: unknown }).$ref;
  if (typeof ref === "string") return pascal(ref);
  const lines = Object.entries(spec).map(([k, v]) => `${pad}${IDENT.test(k) ? k : lit(k)}: ${specType(v, indent + 1)};`);
  return `{\n${lines.join("\n")}\n${"  ".repeat(indent)}}`;
}

export function generateContractTypes(contract: Contract): string {
  const out: string[] = [
    "// GENERATED from web/contract.json by src/api/contractTypes.ts. Do not edit by hand:",
    "// change the contract and run `npm test -- -u`. `contract.test.ts` fails when this file drifts.",
    "",
  ];
  const consts: Array<[string, string[]]> = [
    ["RUN_STATUSES", contract.statuses],
    ["TERMINAL_STATUSES", contract.terminal_statuses],
    ["EVENT_TYPES", contract.event_types],
    ["AGENT_STATUSES", contract.agent_statuses],
  ];
  for (const [name, values] of consts) {
    out.push(`export const ${name} = [${values.map(lit).join(", ")}] as const;`);
  }
  out.push(
    "export type RunStatus = (typeof RUN_STATUSES)[number];",
    "export type EventType = (typeof EVENT_TYPES)[number];",
    "export type AgentStatus = (typeof AGENT_STATUSES)[number];",
    `export const SSE_EVENT_NAME = ${lit(contract.sse.event_name)};`,
    `export const SSE_END_EVENT_NAME = ${lit(contract.sse.end_event_name)};`,
    "",
  );
  for (const [name, spec] of Object.entries(contract.shapes)) {
    const body = specType(spec);
    out.push(body.startsWith("{") ? `export interface ${pascal(name)} ${body}` : `export type ${pascal(name)} = ${body};`, "");
  }
  return `${out.join("\n").trimEnd()}\n`;
}
