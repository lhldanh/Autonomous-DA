import { describe, expect, test } from "vitest";
import { isExternal, safeHref, traceHref } from "./urls";
import { linkTarget, parseInline, parseMarkdown, tokenizeSql } from "./markdown";
import { redact } from "./format";
import type { Loose } from "./loose";

describe("urls", () => {
  test("safeHref allows only http(s) and #/ routes", () => {
    for (const ok of ["https://ok.example/a?b=1", "http://ok.example", "#/run/abc", "#/memory"]) expect(safeHref(ok), ok).toBe(ok);
    for (const bad of ["javascript:alert(1)", " JAVASCRIPT:1", "java\tscript:1", "data:text/html,x", "vbscript:1", "//evil", "mailto:a@b.c", "artifact:art-1", "#top", "/relative", "", "\u0000javascript:1", "https://x/\"onmouseover=1", "https://x/<script>", null, 5]) {
      expect(safeHref(bad), String(bad)).toBeNull();
    }
    expect(isExternal("https://a")).toBe(true);
    expect(isExternal("#/x")).toBe(false);
  });

  test("trace link: http(s) only, anything else is dropped", () => {
    const ok = "http://localhost:3000/project/p1/traces/0123456789abcdef0123456789abcdef";
    expect(traceHref(ok)).toBe(ok);
    expect(traceHref("https://lf.example.com/project/p/traces/abc")).toBe("https://lf.example.com/project/p/traces/abc");
    for (const bad of [null, undefined, 5, "", "javascript:alert(1)", "JaVaScRiPt:alert(1)", "data:text/html,x", "mailto:a@b.c", "//evil.example/x", "/relative", "ftp://x/y", "https://x/\"onmouseover=alert(1)", "https://x/<script>", "https://x/ y", "http://x/a'b", " javascript:alert(1)", "#/run/x"]) {
      expect(traceHref(bad), String(bad)).toBeNull();
    }
  });

  test("markdown: html is data, unsafe links are dropped", () => {
    const [p] = parseMarkdown("<img src=x onerror=alert(1)> [x](javascript:alert(1)) [ok](https://a.example/p)") as Loose[];
    expect(p.c.every((n: Loose) => n.t !== "link" || n.href.startsWith("https://"))).toBe(true);
    expect(p.c[0].t).toBe("text");
    expect(p.c[0].v).toMatch(/<img/);
    expect(linkTarget("data:text/html,x")).toBeNull();
    expect(parseInline("**a** `b`").map((n) => n.t)).toEqual(["strong", "text", "code"]);
    expect(parseInline("rows `art-750fb42fec342a55874a` and `plain`").map((n) => n.t)).toEqual(["text", "code", "text", "code"]);
  });

  test("sql tokenizer keeps the text intact", () => {
    const sql = "SELECT 'a''b', 1.5 -- c\nFROM t";
    expect(tokenizeSql(sql).map((t) => t[1]).join("")).toBe(sql);
  });

  test("redact masks secret keys and bearer strings", () => {
    const r = redact({ api_key: "abc", nested: { note: "Bearer abcdefghijklmnopqrstuvwxyz" }, ok: 1 });
    expect(r.api_key).toBe("[REDACTED]");
    expect(r.nested.note).toBe("[REDACTED]");
    expect(r.ok).toBe(1);
  });
});
