import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { render, screen, waitFor } from "@testing-library/react";
import { describe, expect, test } from "vitest";
import { App } from "../app/App";
import { Markdown } from "../components/Markdown";
import { safeHref } from "../lib/urls";
import { event, fakeClient, runView } from "../test/fakeClient";
import { PAYLOADS } from "./corpus";

const SAFE_TAGS = new Set(["div", "p", "h2", "h3", "h4", "h5", "hr", "blockquote", "ul", "ol", "li", "pre", "code", "strong", "em", "a", "span", "table", "thead", "tbody", "tr", "th", "td", "button", "svg", "g", "path", "line", "rect", "circle", "text", "title", "desc", "i", "small", "b", "time", "section", "article", "header", "footer", "nav", "main", "aside", "h1", "label", "input", "select", "option", "textarea", "form", "fieldset", "legend", "details", "summary", "dl", "dt", "dd", "figure", "figcaption", "caption", "polyline", "polygon", "ellipse", "defs", "clippath", "lineargradient", "stop"]);
const URL_ATTRS = ["href", "src", "action", "formaction", "xlink:href", "data"];
const FORBIDDEN_TAGS = new Set(["script", "iframe", "object", "embed", "img", "style", "meta", "base", "link", "frame", "frameset", "applet"]);

// Anything that could execute or navigate somewhere unsafe, found by walking the live DOM.
export function violations(root: Element): string[] {
  const out: string[] = [];
  const all = [root, ...Array.from(root.querySelectorAll("*"))];
  for (const n of all) {
    const tag = n.tagName.toLowerCase();
    if (FORBIDDEN_TAGS.has(tag)) out.push(`tag <${tag}>`);
    else if (!SAFE_TAGS.has(tag)) out.push(`unexpected tag <${tag}>`);
    for (const a of Array.from(n.attributes)) {
      const name = a.name.toLowerCase();
      if (name.startsWith("on")) out.push(`attribute ${name}`);
      if (name === "srcdoc") out.push(`attribute ${name}`);
      if (name === "style" && /url\(|expression|javascript/i.test(a.value)) out.push(`style ${a.value}`);
      if (URL_ATTRS.includes(name) && a.value !== "" && !/^(https?:\/\/|#\/|#main$)/i.test(a.value)) out.push(`${name}=${a.value.slice(0, 40)}`);
    }
    if (tag === "a" && /^https?:/i.test(n.getAttribute("href") ?? "") && n.getAttribute("rel") !== "noopener noreferrer") out.push("external link without rel");
  }
  return out;
}

describe("XSS corpus through <Markdown>", () => {
  test("corpus is not trivially small", () => { expect(Object.keys(PAYLOADS).length).toBeGreaterThanOrEqual(40); });

  test.each(Object.entries(PAYLOADS))("%s renders inert, allowlisted DOM", (_id, md) => {
    const { container } = render(<Markdown markdown={md} evidence stepArtifacts={{ s1: `art-${"a".repeat(12)}` }} onArtifact={() => {}} />);
    expect(violations(container)).toEqual([]);
  });

  test("hostile text is shown as text, not parsed", () => {
    const { container } = render(<Markdown markdown={"<script>alert(1)</script> and <img src=x onerror=alert(1)>"} />);
    expect(container.textContent).toContain("<script>alert(1)</script>");
    expect(container.querySelector("script,img")).toBeNull();
  });

  test("links: only http(s) get a href; artifact refs are buttons, never links", () => {
    const { container } = render(<Markdown markdown={"[a](https://ok.example/p) [b](javascript:alert(1)) [c](artifact:art-123456abcdef) [d](mailto:a@b.c)"} onArtifact={() => {}} />);
    const anchors = Array.from(container.querySelectorAll("a"));
    expect(anchors.map((a) => a.getAttribute("href"))).toEqual(["https://ok.example/p"]);
    expect(anchors[0].getAttribute("target")).toBe("_blank");
    expect(container.querySelectorAll("button.artifact-ref")).toHaveLength(1);
  });

  test("safeHref agrees with the DOM: nothing it rejects reaches an href", () => {
    for (const bad of ["javascript:alert(1)", "data:text/html,x", "//evil", "mailto:a@b.c", "/rel"]) expect(safeHref(bad)).toBeNull();
  });
});

const evil = "<img src=x onerror=alert(1)>";
const evilScript = "<script>alert(1)</script>";

describe("hostile run data through the whole app", () => {
  test("report, events, agents, memories, objective, trace_url and errors stay inert", async () => {
    const report = `# ${evil}\n\nAnswer ${evilScript} [x](javascript:alert(1)) 4.29 (\`art-0123456789abcdef\`).\n\n| a |\n|---|\n| ${evil} |\n\n\`\`\`sql\nSELECT '${evil}'\n\`\`\``;
    const run = runView({ run_id: "run_x", objective: evil, status: "succeeded", report, report_kind: "final", trace_url: "javascript:alert(1)", error: evilScript });
    const fake = fakeClient({
      run,
      agents: async () => [{ id: evil, parent_id: null, role: "investigator", status: "failed", brief_summary: evilScript, error: evil, usage: {}, budget: {}, started_at: "2026-01-01T00:00:00Z", finished_at: null, findings_count: 0 } as never],
      artifacts: async () => [{ artifact_id: "art-0123456789abcdef", kind: "table", title: evil, row_count: 1, columns: [evil], created_at: "2026-01-01T00:00:00Z" } as never],
    });
    window.location.hash = "#/run/run_x";
    const { container } = render(<App search="" client={fake.client} />);
    await waitFor(() => expect(fake.client.getRun).toHaveBeenCalled());
    fake.emit(event(1, "tool_result", { kind: "orchestrator_decision", turn: 1, tool: evil, reason: evil, ok: true }));
    fake.emit(event(2, "tool_result", { kind: "memory_used", memories: [{ id: evil, key: evil, kind: "caveat", version: 1 }] }));
    fake.emit(event(3, "tool_call", { tool: "run_sql", step_id: "s1", attempt: 1, sql: `select '${evil}'` }));
    fake.emit(event(4, "tool_result", { tool: "run_sql", step_id: "s1", attempt: 1, status: "error", error_code: evil, message: evilScript }));
    await screen.findAllByText(/Orchestrator turn 1/);
    expect(violations(container)).toEqual([]);
    expect(container.textContent).toContain("4.29");
    expect(container.textContent).toContain(evil);
    // the Langfuse link needs an http(s) trace url: this one was javascript:
    expect(screen.queryByText("Open trace in Langfuse")).toBeNull();
    expect(container.querySelector('a[href^="javascript"]')).toBeNull();
  });
});

describe("static guards on the source", () => {
  const root = join(__dirname, "..");
  const files: string[] = [];
  const walk = (dir: string): void => {
    for (const name of readdirSync(dir)) {
      const p = join(dir, name);
      if (statSync(p).isDirectory()) walk(p);
      else if (/\.(ts|tsx)$/.test(name) && !/\.test\.(ts|tsx)$/.test(name)) files.push(p);
    }
  };
  walk(root);

  test("there are source files to check", () => { expect(files.length).toBeGreaterThan(30); });

  test.each([
    ["dangerouslySetInnerHTML", /dangerouslySetInnerHTML/],
    ["innerHTML / outerHTML", /\.(inner|outer)HTML/],
    ["insertAdjacentHTML", /insertAdjacentHTML/],
    ["document.write", /document\.write/],
    ["eval / new Function", /\beval\(|new Function\(/],
    ["srcdoc", /srcdoc/],
    ["createContextualFragment", /createContextualFragment/],
  ])("no %s in app source", (_name, re) => {
    const hits = files.filter((f) => re.test(readFileSync(f, "utf8").replace(/\/\/[^\n]*/g, "")));
    expect(hits).toEqual([]);
  });

  test("index.html has no inline script, handler or style", () => {
    const html = readFileSync(join(root, "..", "index.html"), "utf8");
    expect(/<script(?![^>]*\ssrc=)/.test(html)).toBe(false);
    expect(/\s(on[a-z]+|style)=/.test(html)).toBe(false);
    expect(html.includes("<style")).toBe(false);
  });
});
