// Tiny validator for web/contract.json (the same spec language is implemented in
// tests/api/test_web_contract.py, which checks the contract against the real FastAPI app).
import raw from "../../contract.json";
import type { Contract, ShapeSpec } from "../api/contractTypes";

export const contract = raw as unknown as Contract;

const KINDS: Record<string, (v: unknown) => boolean> = {
  string: (v) => typeof v === "string",
  integer: (v) => Number.isInteger(v),
  number: (v) => typeof v === "number" && Number.isFinite(v),
  boolean: (v) => typeof v === "boolean",
  object: (v) => v !== null && typeof v === "object" && !Array.isArray(v),
  any: () => true,
};

export function validate(value: unknown, spec: ShapeSpec, path = "$"): string[] {
  const errors: string[] = [];
  const walk = (v: unknown, s: ShapeSpec, p: string): void => {
    if (typeof s === "string") {
      let token = s;
      if (token.endsWith("?")) {
        if (v === null) return;
        token = token.slice(0, -1);
      }
      if (token.startsWith("enum:")) {
        if (!token.slice(5).split("|").includes(v as string)) errors.push(`${p}: ${JSON.stringify(v)} is not one of ${token.slice(5)}`);
      } else if (!KINDS[token]) errors.push(`${p}: unknown type token ${token}`);
      else if (!KINDS[token](v)) errors.push(`${p}: expected ${token}, got ${JSON.stringify(v)?.slice(0, 40)}`);
    } else if (Array.isArray(s)) {
      if (!Array.isArray(v)) errors.push(`${p}: expected array`);
      else v.forEach((x, i) => walk(x, s[0], `${p}[${i}]`));
    } else if ("$ref" in s) {
      walk(v, contract.shapes[s.$ref as unknown as string], p);
    } else if (!KINDS.object(v)) errors.push(`${p}: expected object`);
    else {
      for (const [k, sub] of Object.entries(s)) {
        if (!(k in (v as object))) errors.push(`${p}.${k}: missing`);
        else walk((v as Record<string, unknown>)[k], sub, `${p}.${k}`);
      }
    }
  };
  walk(value, spec, path);
  return errors;
}

export function check(value: unknown, shapeName: string): string[] {
  return validate(value, contract.shapes[shapeName], shapeName);
}
