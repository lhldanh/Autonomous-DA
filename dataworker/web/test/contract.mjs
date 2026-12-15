// Tiny validator for contract.json (the same language is implemented in tests/api/test_web_contract.py).
import { readFileSync } from "node:fs";

export const contract = JSON.parse(readFileSync(new URL("../contract.json", import.meta.url), "utf8"));

const KINDS = {
  string: (v) => typeof v === "string",
  integer: (v) => Number.isInteger(v),
  number: (v) => typeof v === "number" && Number.isFinite(v),
  boolean: (v) => typeof v === "boolean",
  object: (v) => v !== null && typeof v === "object" && !Array.isArray(v),
  any: () => true,
};

export function validate(value, spec, path = "$") {
  const errors = [];
  const walk = (v, s, p) => {
    if (typeof s === "string") {
      let token = s;
      if (token.endsWith("?")) { if (v === null) return; token = token.slice(0, -1); }
      if (token.startsWith("enum:")) {
        if (!token.slice(5).split("|").includes(v)) errors.push(`${p}: ${JSON.stringify(v)} is not one of ${token.slice(5)}`);
      } else if (!KINDS[token]) errors.push(`${p}: unknown type token ${token}`);
      else if (!KINDS[token](v)) errors.push(`${p}: expected ${token}, got ${JSON.stringify(v)?.slice(0, 40)}`);
    } else if (Array.isArray(s)) {
      if (!Array.isArray(v)) errors.push(`${p}: expected array`);
      else v.forEach((x, i) => walk(x, s[0], `${p}[${i}]`));
    } else if (s.$ref) {
      walk(v, contract.shapes[s.$ref], p);
    } else if (!KINDS.object(v)) errors.push(`${p}: expected object`);
    else for (const [k, sub] of Object.entries(s)) {
      if (!(k in v)) errors.push(`${p}.${k}: missing`);
      else walk(v[k], sub, `${p}.${k}`);
    }
  };
  walk(value, spec, path);
  return errors;
}

export function check(value, shapeName) {
  return validate(value, contract.shapes[shapeName], shapeName);
}
