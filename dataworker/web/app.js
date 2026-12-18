// Run console: one shell, three views (composer, run, runs list). All text goes through
// textContent; the only innerHTML is the static icon table in icons.js.
import { createClient } from "./api.js";
import { icon } from "./icons.js";
import {
  PHASES, TERMINAL, PAUSED, newState, applyEvent, phaseStates, fmtDuration, fmtNumber, fmtTokens,
  clip, redact, markdownToDOM, tokenizeSql, composeAnswer, traceHref,
} from "./render.js";
import {
  AGENT_KINDS, AGENT_STATUS, buildAgentTree, visibleNodes, timelineBars, axisTicks, fmtOffset, agentLabel, budgetBars, totals, shortId,
} from "./agents.js";
import { chooseChart, renderChart, highlightRows } from "./charts.js";
import { MEMORY_STATUSES, statusLabel, actionsFor, listQuery, provenance, runHref, memoryHref, memoryErrorText, MEMORY_OFF } from "./memory.js";
import { coverageOf, matchRows, stepArtifactsOf } from "./evidence.js";

// ---------- helpers ----------

const q = new URLSearchParams(location.search);
const MOCK = q.get("mock") === "1";
const client = createClient({ base: q.get("api") || "", mock: MOCK, speed: q.get("speed") === "fast" ? 0.15 : Number(q.get("speed")) > 0 ? Number(q.get("speed")) : 1 });

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "data") Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return el;
}
const ic = (name, size = 16) => icon(name, size);
const main = document.getElementById("main");
const $ = (s, r = document) => r.querySelector(s);

function hydrateIcons(root = document) {
  root.querySelectorAll("[data-ic]").forEach((n) => { n.replaceChildren(ic(n.dataset.ic, 18)); n.removeAttribute("data-ic"); n.classList.add("ic-slot"); });
}

async function copyText(text, btn) {
  try { await navigator.clipboard.writeText(text); } catch {
    const t = h("textarea", { class: "sr-only", "aria-hidden": "true" }); t.value = text; document.body.append(t); t.select();
    try { document.execCommand("copy"); } catch { /* ignore */ }
    t.remove();
  }
  if (btn) {
    const old = btn.dataset.label || btn.textContent;
    btn.dataset.label = old;
    btn.classList.add("is-done");
    btn.replaceChildren(ic("check", 14), h("span", { text: "Copied" }));
    setTimeout(() => { btn.classList.remove("is-done"); btn.replaceChildren(ic("copy", 14), h("span", { text: old })); }, 1400);
  }
}

function copyBtn(text, label = "Copy") {
  const b = h("button", { type: "button", class: "btn btn--ghost btn--sm", "aria-label": `${label} to clipboard`, data: { label } });
  b.append(ic("copy", 14), h("span", { text: label }));
  b.addEventListener("click", () => copyText(typeof text === "function" ? text() : text, b));
  return b;
}

function sqlBlock(sql, { label = "SQL" } = {}) {
  const code = h("code");
  for (const [cls, text] of tokenizeSql(sql)) {
    if (cls) code.append(h("span", { class: `t-${cls}`, text }));
    else code.append(document.createTextNode(text));
  }
  return h("div", { class: "code" },
    h("div", { class: "code__bar" }, h("span", { class: "code__lang", text: label }), copyBtn(sql)),
    h("pre", { class: "code__pre", tabindex: "0", "aria-label": `${label} code` }, code));
}

function dataTable(columns, rows, { limit = 50, highlight = null } = {}) {
  const shown = (rows ?? []).slice(0, limit);
  const num = (v) => typeof v === "number";
  const cell = (v) => (v == null ? "null" : num(v) ? fmtNumber(v) : typeof v === "object" ? JSON.stringify(v) : String(v));
  const t = h("table", {},
    h("thead", {}, h("tr", {}, (columns ?? []).map((c) => h("th", { scope: "col", text: String(c) })))),
    h("tbody", {}, shown.map((r, ri) => h("tr", { data: { row: ri }, class: highlight?.has(ri) ? "is-evidence" : null }, (Array.isArray(r) ? r : (columns ?? []).map((c) => r[c])).map((v) => h("td", { class: num(v) ? "num" : v == null ? "nil" : "", text: cell(v) }))))));
  const wrap = h("div", { class: "table-wrap", tabindex: "0", role: "region", "aria-label": "Result preview" }, t);
  return h("div", {}, wrap, (rows ?? []).length > limit ? h("p", { class: "muted small", text: `Showing the first ${limit} rows.` }) : null);
}

const STATUS_LABEL = { ok: "OK", error: "Failed", retry: "Attention", running: "Running" };
function chip(status, text) {
  return h("span", { class: `chip chip--${status || "plain"}` }, status === "running" ? h("i", { class: "pulse", "aria-hidden": "true" }) : null, text ?? STATUS_LABEL[status] ?? "");
}

const RUN_STATUS = {
  pending: ["running", "Queued"], running: ["running", "Running"], cancelling: ["retry", "Cancelling"], cancelled: ["error", "Cancelled"],
  succeeded: ["ok", "Succeeded"], failed: ["error", "Failed"], partial: ["retry", "Partial"],
  paused: ["retry", "Needs your answer"],
};
const runChip = (status) => { const [s, t] = RUN_STATUS[status] ?? ["plain", String(status ?? "Unknown")]; return chip(s, t); };

// ---------- recent runs (localStorage; memory in mock mode) ----------

const storeKey = `dw.runs.v1:${client.label}`;
let memory = [];
const store = {
  all() {
    if (MOCK) return memory;
    try { return JSON.parse(localStorage.getItem(storeKey) || "[]"); } catch { return []; }
  },
  save(list) {
    const trimmed = list.slice(0, 40);
    if (MOCK) memory = trimmed;
    else try { localStorage.setItem(storeKey, JSON.stringify(trimmed)); } catch { /* storage full or blocked */ }
  },
  upsert(entry) {
    const list = this.all();
    const i = list.findIndex((r) => r.id === entry.id);
    if (i >= 0) list[i] = { ...list[i], ...entry }; else list.unshift(entry);
    this.save(list);
    renderRecent();
  },
  remove(id) { this.save(this.all().filter((r) => r.id !== id)); renderRecent(); },
  clear() { this.save([]); renderRecent(); },
};

function renderRecent() {
  const ul = $("#recent");
  const list = store.all().slice(0, 6);
  ul.replaceChildren(...(list.length ? list.map((r) => h("li", {}, h("a", { href: `#/run/${encodeURIComponent(r.id)}`, class: "recent__item", title: r.objective },
    h("i", { class: `dot dot--${(RUN_STATUS[r.status] ?? ["plain"])[0]}`, "aria-hidden": "true" }),
    h("span", { text: clip(r.objective, 60) })))) : [h("li", { class: "recent__empty", text: "No runs yet." })]));
}

function setConn(state) {
  const el = $("#conn");
  const label = { live: "Live", polling: "Polling", reconnecting: "Reconnecting", disconnected: "Disconnected", idle: "Idle" }[state] ?? state;
  const kind = MOCK ? "Mock backend" : client.label.replace(/^https?:\/\//, "");
  el.replaceChildren(
    h("i", { class: `dot dot--${state === "live" ? "ok" : state === "idle" ? "plain" : state === "disconnected" ? "error" : "retry"}`, "aria-hidden": "true" }),
    h("span", { class: "conn__text" }, h("b", { text: kind }), h("small", { text: MOCK ? `Scripted sample data · ${label}` : label })),
  );
}

// ---------- router ----------

let teardown = null;
function route() {
  teardown?.(); teardown = null;
  const hash = location.hash.replace(/^#/, "") || "/";
  const parts = hash.split("/").filter(Boolean);
  document.querySelectorAll("[data-nav]").forEach((a) => a.removeAttribute("aria-current"));
  main.scrollTop = 0; window.scrollTo(0, 0);
  setConn("idle");
  if (parts[0] === "run" && parts[1]) {
    $('[data-nav="runs"]').setAttribute("aria-current", "page");
    teardown = viewRun(decodeURIComponent(parts[1]));
  } else if (parts[0] === "memory") {
    $('[data-nav="memory"]').setAttribute("aria-current", "page");
    teardown = viewMemory(parts[1] ? decodeURIComponent(parts[1]) : null);
  } else if (parts[0] === "runs") {
    $('[data-nav="runs"]').setAttribute("aria-current", "page");
    viewRuns();
  } else {
    $('[data-nav="new"]').setAttribute("aria-current", "page");
    viewComposer();
  }
  main.focus({ preventScroll: true });
}

// ---------- composer ----------

const EXAMPLES = [
  "What was the total revenue in 2017?",
  "Do orders delivered later than estimated get lower review scores?",
  "Which product categories had the highest revenue in 2017?",
  "Which order statuses are most common?",
  "How did monthly order volume develop in 2017, and which categories drove it?",
];

// Data source picker: the built-in dataset or an uploaded file. Hidden when the server has the
// feature off (404) or on a mock backend; asks for the token when the server wants one (403).
function sourcePicker(onChange) {
  const ds = client.datasources;
  const root = h("section", { class: "source", "aria-labelledby": "source-h", hidden: true });
  if (!ds) return { root, value: () => null };
  const select = h("select", { id: "source-select", class: "field field--select", "aria-label": "Data source" });
  const info = h("div", { class: "source__tables muted small", "aria-live": "polite" });
  const msg = h("p", { class: "form-error", role: "alert", hidden: true });
  const file = h("input", { type: "file", id: "source-file", class: "sr-only", accept: ".sqlite,.sqlite3,.db,.csv,.tsv,.xlsx" });
  const del = h("button", { type: "button", class: "btn btn--ghost", text: "Remove" });
  const token = h("input", { type: "password", class: "field", placeholder: "Data source token", autocomplete: "off", "aria-label": "Data source token" });
  const tokenRow = h("form", { class: "source__token", hidden: true }, token, h("button", { class: "btn btn--secondary btn--sm", type: "submit", text: "Unlock" }));
  // Live database form (only when the server allows it).
  const field = (ph, type = "text", extra = {}) => h("input", { class: "field", type, placeholder: ph, "aria-label": ph, autocomplete: "off", ...extra });
  const f = { name: field("Name"), host: field("Host"), port: field("Port", "number"), db: field("Database"), user: field("Read-only user"), pw: field("Password", "password") };
  const dialect = h("select", { class: "field field--select", "aria-label": "Database type" }, h("option", { value: "postgresql", text: "PostgreSQL" }), h("option", { value: "mysql", text: "MySQL" }));
  const liveErr = h("p", { class: "form-error", role: "alert", hidden: true });
  const liveGo = h("button", { type: "submit", class: "btn btn--secondary btn--sm", text: "Connect" });
  const liveBox = h("details", { class: "source__live", hidden: true },
    h("summary", { text: "Connect a database" }),
    h("form", { class: "source__form", onsubmit: async (e) => {
      e.preventDefault(); liveErr.hidden = true; liveGo.disabled = true; liveGo.setAttribute("aria-busy", "true");
      try {
        const made = await ds.connectLive(f.name.value.trim() || f.db.value.trim(), {
          dialect: dialect.value, host: f.host.value.trim(), port: f.port.value ? Number(f.port.value) : null,
          database: f.db.value.trim(), user: f.user.value.trim(), password: f.pw.value });
        f.pw.value = ""; sources = [made, ...sources]; draw(made.id); liveBox.open = false;
      } catch (ex) { liveErr.hidden = false; liveErr.textContent = ex.message; }
      finally { liveGo.disabled = false; liveGo.removeAttribute("aria-busy"); }
    } }, dialect, f.name, f.host, f.port, f.db, f.user, f.pw, liveGo, liveErr),
    h("p", { class: "muted small", text: "Use a read-only role. A role that can write is refused. The password is stored encrypted and never shown again." }));
  // Joins the server inferred for the selected source, for the user to accept or reject.
  const joins = h("div", { class: "source__joins", "aria-live": "polite" });
  const showJoins = async (cur) => {
    joins.replaceChildren();
    if (!cur) return;
    let page;
    try { page = await ds.relationships(cur.id); } catch { return; }
    if (select.value !== cur.id || !page.items.length) return;
    const row = (v) => h("li", { class: "join" },
      h("span", { class: "join__pair", text: `${v.left} → ${v.right}` }),
      h("span", { class: "muted small", text: `${Math.round(v.confidence * 100)}% · ${v.cardinality.replace(/_/g, " ")}${v.status === "suggested" ? (v.used ? " · in use" : " · not used") : ` · ${v.status}`}` }),
      h("button", { type: "button", class: "btn btn--ghost", text: v.status === "accepted" ? "Undo" : "Accept", onclick: async () => { await ds.decide(cur.id, v.key, v.status === "accepted" ? null : "accepted"); showJoins(cur); } }),
      h("button", { type: "button", class: "btn btn--ghost", text: v.status === "rejected" ? "Undo" : "Reject", onclick: async () => { await ds.decide(cur.id, v.key, v.status === "rejected" ? null : "rejected"); showJoins(cur); } }));
    joins.append(h("p", { class: "label", text: "Inferred joins" }), h("ul", { class: "joinlist" }, page.items.map(row)));
  };
  let sources = [];
  const fail = (ex) => { msg.hidden = false; msg.textContent = ex.message; };
  const draw = (selected = select.value) => {
    select.replaceChildren(h("option", { value: "", text: "Built-in dataset (Olist)" }),
      ...sources.map((s) => h("option", { value: s.id, text: `${s.name} (${s.tables.length} table${s.tables.length === 1 ? "" : "s"})` })));
    select.value = sources.some((s) => s.id === selected) ? selected : "";
    const cur = sources.find((s) => s.id === select.value);
    info.textContent = cur ? cur.tables.map((t) => (t.rows == null ? t.name : `${t.name} (${t.rows.toLocaleString()} rows)`)).join(", ") : "";
    showJoins(cur);
    del.hidden = !cur;
    onChange(cur ?? null);
  };
  const load = async () => {
    try { const page = await ds.list(); sources = page.items; liveBox.hidden = !page.live_enabled; tokenRow.hidden = true; root.hidden = false; draw(); }
    catch (ex) {
      if (ex.status === 403) { root.hidden = false; tokenRow.hidden = false; select.disabled = true; msg.hidden = true; }
      else if (ex.status !== 404) { root.hidden = false; fail(ex); }
    }
  };
  tokenRow.addEventListener("submit", (e) => { e.preventDefault(); ds.setToken(token.value.trim()); select.disabled = false; load(); });
  select.addEventListener("change", () => draw());
  file.addEventListener("change", async () => {
    const f = file.files?.[0]; file.value = "";
    if (!f) return;
    msg.hidden = true; upload.disabled = true; upload.setAttribute("aria-busy", "true");
    try { const made = await ds.upload(f); sources = [made, ...sources]; draw(made.id); }
    catch (ex) { fail(ex); } finally { upload.disabled = false; upload.removeAttribute("aria-busy"); }
  });
  del.addEventListener("click", async () => {
    const id = select.value; if (!id) return;
    try { await ds.remove(id); sources = sources.filter((s) => s.id !== id); draw(""); } catch (ex) { fail(ex); }
  });
  const upload = h("button", { type: "button", class: "btn btn--secondary btn--sm", onclick: () => file.click() }, h("span", { text: "Upload file" }), ic("upload", 16));
  root.append(
    h("div", { class: "source__row" },
      h("label", { id: "source-h", class: "label", for: "source-select", text: "Data source" }), select, upload, del, file),
    h("p", { class: "muted small", text: "Upload a .sqlite/.db, .csv or .xlsx file. It is read as data only; SQL scripts are refused and nothing in the file is executed." }),
    info, joins, liveBox, tokenRow, msg);
  load();
  return { root, value: () => select.value || null };
}

function viewComposer() {
  document.title = "New run · DataWorker";
  let chips = null;
  const picker = sourcePicker((src) => {
    if (chips) chips.hidden = Boolean(src); // the example questions are about the built-in dataset
  });
  const ta = h("textarea", { id: "objective", class: "field field--area", rows: "4", maxlength: "2000", placeholder: "Ask a question about the data, for example: Which sellers have the slowest deliveries?", "aria-describedby": "objective-hint", required: true });
  const auto = h("input", { type: "checkbox", id: "opt-auto", role: "switch" });
  const err = h("p", { class: "form-error", role: "alert", hidden: true });
  const go = h("button", { type: "submit", class: "btn btn--primary" }, h("span", { text: "Start run" }), ic("play", 16));
  const submit = async (e) => {
    e.preventDefault();
    const objective = ta.value.trim();
    if (!objective) { err.hidden = false; err.textContent = "Write a question first."; ta.focus(); return; }
    err.hidden = true; go.disabled = true; go.setAttribute("aria-busy", "true");
    try {
      const sourceId = picker.value();
      const { run_id: id } = await client.createRun(objective, sourceId ? { datasource_id: sourceId } : {});
      store.upsert({ id, objective, ts: Date.now(), status: "running", auto: auto.checked });
      location.hash = `#/run/${encodeURIComponent(id)}`;
    } catch (ex) {
      err.hidden = false; err.textContent = ex.message; go.disabled = false; go.removeAttribute("aria-busy");
    }
  };
  ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit(e); });
  const recent = store.all().slice(0, 3);
  main.replaceChildren(h("div", { class: "page page--compose" },
    MOCK ? h("div", { class: "banner banner--info", role: "note" }, ic("flask-conical", 16), h("p", {}, h("b", { text: "Mock backend. " }), "Scripted sample runs in this tab. Nothing is sent to a server and the numbers are not real data.")) : null,
    h("header", { class: "hero" },
      h("p", { class: "label", text: "Autonomous data analyst" }),
      h("h1", { text: "What do you want to find out?" }),
      h("p", { class: "lead", text: "DataWorker plans the analysis, runs read-only SQL, checks its own numbers and writes a report you can trace step by step." })),
    h("form", { class: "card composer", onsubmit: submit, novalidate: true },
      h("label", { class: "sr-only", for: "objective", text: "Objective" }), ta,
      h("p", { id: "objective-hint", class: "muted small", text: "Press Ctrl or Cmd + Enter to start. A run spends model tokens." }),
      picker.root,
      (chips = h("div", { class: "chips", role: "group", "aria-label": "Example questions" },
        EXAMPLES.map((t) => h("button", { type: "button", class: "chip-btn", text: t, onclick: () => { ta.value = t; ta.focus(); } })))),
      h("div", { class: "composer__foot" },
        h("label", { class: "switch", for: "opt-auto" }, auto, h("i", { class: "switch__ui", "aria-hidden": "true" }),
          h("span", {}, h("b", { text: "Auto-answer clarifications" }), h("small", { text: "When the run asks, this page replies with the suggested option for you." }))),
        go),
      err),
    recent.length ? h("section", { "aria-labelledby": "rc-h", class: "section" },
      h("div", { class: "section__head" }, h("h2", { id: "rc-h", text: "Recent runs" }), h("a", { class: "link", href: "#/runs", text: "All runs" })),
      runList(recent)) : null));
  hydrateIcons(main);
  ta.focus({ preventScroll: true });
}

function runList(list) {
  return h("ul", { class: "runlist" }, list.map((r) => h("li", {}, h("a", { class: "runlist__item card card--link", href: `#/run/${encodeURIComponent(r.id)}` },
    h("span", { class: "runlist__obj", text: r.objective }),
    h("span", { class: "runlist__meta" }, runChip(r.status), h("time", { class: "muted small", datetime: new Date(r.ts).toISOString(), text: new Date(r.ts).toLocaleString() }), h("code", { class: "id", text: r.id }))))));
}

// ---------- memory review (ADA-321): list, filter, provenance, approve / edit / delete ----------

const KINDS = ["metric_definition", "schema_fact", "data_quirk", "user_preference", "query_pattern", "caveat"];

function viewMemory(openId) {
  document.title = "Memory · DataWorker";
  const mem = client.memory;
  let alive = true;
  const F = { status: "", kind: "", text: "", offset: 0 };
  const box = h("div", { class: "memlist", "aria-live": "polite" });
  const note = h("p", { class: "form-error", role: "alert", hidden: true });
  const say = (msg) => { note.textContent = msg || ""; note.hidden = !msg; };
  const fail = (e) => {
    const t = memoryErrorText(e.code);
    if (MEMORY_OFF.has(e.code)) { box.replaceChildren(emptyState("Memory review is unavailable", t)); return; }
    say(t || e.message);
  };

  function chrome() {
    const sel = (label, opts, key) => h("select", { class: "field field--select", "aria-label": label, onchange: (e) => { F[key] = e.target.value; F.offset = 0; load(); } },
      h("option", { value: "", text: `All ${label.toLowerCase()}` }), opts.map((o) => h("option", { value: o, text: key === "status" ? statusLabel(o) : o.replaceAll("_", " "), selected: F[key] === o })));
    const search = h("input", { class: "field", type: "search", placeholder: "Search key or text", "aria-label": "Search memories", value: F.text });
    const token = h("input", { class: "field", type: "password", placeholder: "Memory admin token", autocomplete: "off", "aria-label": "Memory admin token" });
    return h("div", { class: "page" },
      h("header", { class: "page__head" }, h("h1", { text: "Memory" })),
      h("p", { class: "muted", text: "Notes the agents saved from earlier runs. Only approved memories are served to later runs." }),
      h("form", { class: "memfilters", onsubmit: (e) => { e.preventDefault(); F.text = search.value; F.offset = 0; load(); } }, sel("Statuses", MEMORY_STATUSES, "status"), sel("Kinds", KINDS, "kind"), search, h("button", { class: "btn btn--secondary btn--sm", type: "submit", text: "Search" })),
      h("form", { class: "source__token", onsubmit: (e) => { e.preventDefault(); mem.setToken(token.value.trim()); token.value = ""; load(); } }, token, h("button", { class: "btn btn--secondary btn--sm", type: "submit", text: mem.hasToken() ? "Replace token" : "Unlock" })),
      note, box);
  }

  async function act(label, fn) {
    say("");
    try { await fn(); } catch (e) { fail(e); }
    if (alive) load();
    return label;
  }

  function card(m) {
    const pv = provenance(m);
    const a = actionsFor(m.status);
    const edit = h("textarea", { class: "field", rows: "3", maxlength: "1000", "aria-label": `Edit ${m.key}`, hidden: true }); edit.value = m.content;
    const btns = [];
    if (a.approve) btns.push(h("button", { class: "btn btn--primary btn--sm", type: "button", text: m.status === "stale" ? "Re-approve" : "Approve", onclick: () => act("approve", () => mem.approve(m.id)) }));
    if (a.reject) btns.push(h("button", { class: "btn btn--secondary btn--sm", type: "button", text: "Reject", onclick: () => act("reject", () => mem.reject(m.id)) }));
    if (a.edit) {
      const save = h("button", { class: "btn btn--primary btn--sm", type: "button", text: "Save", hidden: true, onclick: () => act("edit", () => mem.edit(m.id, edit.value.trim())) });
      btns.push(h("button", { class: "btn btn--secondary btn--sm", type: "button", text: "Edit", onclick: (e) => { edit.hidden = false; save.hidden = false; e.currentTarget.hidden = true; edit.focus(); } }), save);
    }
    btns.push(h("button", { class: "btn btn--ghost btn--sm", type: "button", text: "Delete", onclick: () => { if (confirm(`Delete "${m.key}" and every version of it? This cannot be undone.`)) act("delete", () => mem.remove(m.id)); } }));
    return h("li", { class: "card memcard", id: `mem-${m.id}`, data: { status: m.status } },
      h("div", { class: "memcard__head" }, h("b", { text: m.key }), h("span", { class: `chip chip--${m.status === "approved" ? "ok" : m.status === "rejected" || m.status === "stale" ? "retry" : "plain"}`, text: statusLabel(m.status) }), h("span", { class: "muted small", text: `${m.kind.replaceAll("_", " ")} · v${m.version} · confidence ${Number(m.confidence).toFixed(2)} · used ${m.hit_count}×` })),
      h("p", { class: "memcard__text", text: m.content }), edit,
      h("p", { class: "muted small memcard__prov" }, "Source: ",
        pv.runId ? h("a", { class: "link", href: runHref(pv.runId), text: `run ${pv.runId}` }) : "unknown run",
        pv.agentRunId ? ` · agent ${pv.agentRunId}` : "",
        pv.evidence.length ? ` · ${pv.evidence.length} evidence ref${pv.evidence.length === 1 ? "" : "s"}` : "",
        m.status_reason ? ` · ${m.status_reason}` : ""),
      h("div", { class: "btn-row" }, btns));
  }

  async function load() {
    box.setAttribute("aria-busy", "true");
    try {
      const page = await mem.list(listQuery(F));
      if (!alive) return;
      box.replaceChildren(page.items.length ? h("ul", { class: "memcards" }, page.items.map(card)) : emptyState("No memories", "Nothing matches these filters."),
        h("p", { class: "muted small", text: `${page.total} memor${page.total === 1 ? "y" : "ies"}` }),
        page.total > page.offset + page.limit ? h("button", { class: "btn btn--secondary btn--sm", type: "button", text: "Next page", onclick: () => { F.offset += page.limit; load(); } }) : null);
      if (openId) { document.getElementById(`mem-${openId}`)?.scrollIntoView?.({ block: "center" }); document.getElementById(`mem-${openId}`)?.classList.add("is-hit"); }
    } catch (e) { if (alive) fail(e); }
    box.removeAttribute("aria-busy");
  }

  if (!mem) { main.replaceChildren(h("div", { class: "page" }, h("h1", { text: "Memory" }), emptyState("Memory review is unavailable", "The mock backend has no memory store. Open the console against a real API."))); return () => {}; }
  main.replaceChildren(chrome());
  load();
  return () => { alive = false; };
}

// ---------- runs list ----------

function viewRuns() {
  document.title = "Runs · DataWorker";
  const list = store.all();
  main.replaceChildren(h("div", { class: "page" },
    h("header", { class: "page__head" }, h("h1", { text: "Runs" }),
      list.length ? h("button", { type: "button", class: "btn btn--secondary btn--sm", text: "Clear list", onclick: () => { store.clear(); viewRuns(); } }) : null),
    list.length ? runList(list) : emptyState("No runs yet", MOCK ? "Runs you start in this tab show up here until you reload." : "Runs you start from this browser show up here.", h("a", { class: "btn btn--primary", href: "#/" }, "New run")),
    list.length ? h("p", { class: "muted small", text: MOCK ? "Mock runs are kept in memory only." : "Stored in this browser only (localStorage). Open one to reload it from the API." }) : null));
  // refresh statuses of runs that were not finished
  if (!MOCK) list.filter((r) => !TERMINAL.includes(r.status)).slice(0, 8).forEach(async (r) => {
    try { const d = await client.getRun(r.id); if (d.status !== r.status) { store.upsert({ id: r.id, status: d.status }); if (location.hash === "#/runs") viewRuns(); } } catch { /* offline */ }
  });
}

function emptyState(title, text, action) {
  return h("div", { class: "empty" }, h("span", { class: "empty__ic" }, ic("database", 22)), h("h2", { text: title }), h("p", { class: "muted", text }), action);
}

function errorState(title, text, retry) {
  return h("div", { class: "empty empty--error", role: "alert" }, h("span", { class: "empty__ic" }, ic("circle-alert", 22)), h("h2", { text: title }), h("p", { class: "muted", text }),
    h("div", { class: "btn-row" }, retry ? h("button", { class: "btn btn--primary", type: "button", onclick: retry, text: "Try again" }) : null, h("a", { class: "btn btn--secondary", href: "#/", text: "New run" })));
}

// ---------- run view ----------

function viewRun(id) {
  document.title = "Run · DataWorker";
  const S = {
    id, st: newState(), run: null, status: "running", sub: null, pollTimer: null, tick: null, tab: "activity", userTab: false,
    conn: "reconnecting", cache: new Map(), artifacts: null, artifactOpen: new Set(), loadedArtifacts: {}, objective: store.all().find((r) => r.id === id)?.objective ?? "",
    answering: false, answerError: "", cancelBusy: false, ended: false, autoSent: false,
    agents: [], agentsVer: 0, tagged: [], agentStates: new Map(), trace: { open: new Set(), collapsed: new Set(), sel: null, focus: null }, treeCache: null,
    highlight: null, claimFocus: null, agentsTimer: null,
    auto: !!store.all().find((r) => r.id === id)?.auto,
  };
  const ui = {};
  let alive = true;

  main.replaceChildren(h("div", { class: "page page--run" }, skeleton()));

  const onResize = () => { clearTimeout(S.resizeTimer); S.resizeTimer = setTimeout(() => { if (S.tab === "report" && ui.report) { ui.report.dataset.sig = ""; renderReport(); } }, 160); };
  window.addEventListener("resize", onResize);
  const stop = () => { alive = false; S.sub?.close(); clearTimeout(S.pollTimer); clearInterval(S.tick); clearTimeout(S.agentsTimer); clearTimeout(S.resizeTimer); window.removeEventListener("resize", onResize); };

  async function boot() {
    try {
      S.run = await client.getRun(id);
    } catch (ex) {
      if (!alive) return;
      main.replaceChildren(h("div", { class: "page" }, errorState(ex.code === "run_not_found" ? "Run not found" : "Could not load this run", ex.message, ex.code === "run_not_found" ? null : () => viewRun(id))));
      return;
    }
    if (!alive) return;
    S.status = S.run.status;
    S.objective = S.run.objective || S.objective;
    build();
    connect();
    loadAgents();
    schedulePoll(400);
    S.tick = setInterval(renderMeta, 1000);
  }

  // (Re)open the event stream after the events already shown. The server ends it when the run
  // finishes or pauses for an answer, so this is called again once the answer is accepted.
  function connect() {
    S.sub?.close();
    S.ended = false;
    S.sub = client.subscribe(id, {
      after: S.st.lastSeq,
      onEvent: (ev) => { applyEvent(S.st, ev); onEvent(ev); },
      onState: (c) => { S.conn = c; setConn(c); renderBanner(); },
      onEnd: () => { S.ended = true; schedulePoll(100); },
    });
  }

  function schedulePoll(ms = 2500) {
    clearTimeout(S.pollTimer);
    S.pollTimer = setTimeout(async () => {
      if (!alive) return;
      try { await refresh(); } catch { /* the banner reports connection loss */ }
      if (alive && !TERMINAL.includes(S.status)) schedulePoll();
    }, ms);
  }

  async function refresh() {
    const run = await client.getRun(id);
    if (!alive) return;
    S.run = run;
    const was = S.status;
    S.status = run.status;
    store.upsert({ id, status: S.status, objective: S.objective || undefined });
    if (S.ended && !TERMINAL.includes(S.status) && !PAUSED.includes(S.status)) connect(); // answered elsewhere, or resumed
    renderAll();
  }

  let rafPending = false;
  // Agent rows from GET /runs/{id}/agents; events tagged with `agent_run_id` keep the tree live
  // between fetches (same SSE connection: no second stream).
  async function loadAgents() {
    try { S.agents = await client.agents(id); S.agentsVer += 1; S.treeCache = null; } catch { /* older API: the tree is built from events only */ }
    if (alive) renderAll();
  }
  function agentTree() {
    const active = !TERMINAL.includes(S.status);
    const key = `${S.agentsVer}|${S.tagged.length}|${S.tagged.at(-1)?.seq ?? 0}|${active}`;
    if (S.treeCache?.key !== key) S.treeCache = { key, tree: buildAgentTree(S.agents, S.tagged, { nowMs: S.st.lastTs ? Date.parse(S.st.lastTs) : null, runActive: active }) };
    return S.treeCache.tree;
  }
  function onEvent(ev) {
    const k = ev.payload?.kind;
    if (ev.agent_run_id) {
      if (S.tagged.length < 5000) S.tagged.push(ev);
      let st = S.agentStates.get(ev.agent_run_id);
      if (!st) S.agentStates.set(ev.agent_run_id, st = newState());
      applyEvent(st, ev);
      if (AGENT_KINDS.includes(k)) { clearTimeout(S.agentsTimer); S.agentsTimer = setTimeout(loadAgents, 350); }
    }
    if (!rafPending) { rafPending = true; requestAnimationFrame(() => { rafPending = false; renderAll(); }); }
    if (ev.event_type === "cancelled" || ev.event_type === "error" || k === "final_report" || k === "clarification_asked" || k === "clarification_resolved" || k === "clarification_assumed" || (ev.event_type === "node_end" && ev.node === "reflect")) schedulePoll(250);
  }

  // --- layout ---
  function build() {
    document.title = `${clip(S.objective, 50) || "Run"} · DataWorker`;
    ui.title = h("h1", { class: "run__title" });
    ui.status = h("span", { class: "run__status" });
    ui.meta = h("p", { class: "run__meta muted" });
    ui.cancel = h("button", { type: "button", class: "btn btn--secondary btn--sm", onclick: cancelRun }, ic("square", 14), h("span", { text: "Cancel run" }));
    ui.stepper = h("ol", { class: "stepper", "aria-label": "Run phases" });
    ui.banner = h("div", { class: "banner-slot" });
    ui.memUsed = h("section", { class: "card memused", "aria-labelledby": "memused-h", hidden: true });
    ui.tabs = h("div", { class: "tabs", role: "tablist", "aria-label": "Run views" });
    ui.activity = h("section", { id: "panel-activity", role: "tabpanel", "aria-labelledby": "tab-activity", class: "panel" });
    ui.trace = h("section", { id: "panel-trace", role: "tabpanel", "aria-labelledby": "tab-trace", class: "panel", hidden: true });
    ui.report = h("section", { id: "panel-report", role: "tabpanel", "aria-labelledby": "tab-report", class: "panel", hidden: true });
    ui.clar = h("div", { class: "clar-slot" });
    ui.timeline = h("ol", { class: "timeline", "aria-label": "Event timeline" });
    ui.empty = h("div", { class: "empty empty--inline" }, h("span", { class: "spinner", "aria-hidden": "true" }), h("p", { class: "muted", text: "Waiting for the first event…" }));
    ui.activity.append(ui.clar, ui.empty, ui.timeline);

    ui.trace = h("span", { class: "run__trace", hidden: true });
    const idBtn = copyBtn(id, "Copy run id");
    const exp = h("details", { class: "menu" },
      h("summary", { class: "btn btn--secondary btn--sm" }, ic("download", 14), h("span", { text: "Export fixture" })),
      h("div", { class: "menu__panel" },
        h("p", { class: "small", text: "Save this run as a replay fixture for demos and tests. Run in the repo:" }),
        h("pre", { class: "cmd" }, h("code", { text: `uv run python -m dataworker.cli export-fixture ${id} --out demo.json` })),
        copyBtn(`uv run python -m dataworker.cli export-fixture ${id} --out demo.json`, "Copy command")));
    main.replaceChildren(h("div", { class: "page page--run" },
      h("header", { class: "run__head" },
        h("a", { class: "back link", href: "#/" , text: "New run" }),
        ui.title,
        h("div", { class: "run__row" }, ui.status, ui.meta),
        h("div", { class: "run__actions" }, h("code", { class: "id", text: id }), idBtn, ui.trace, exp, ui.cancel)),
      ui.banner,
      ui.memUsed,
      h("section", { class: "card stepper-card", "aria-label": "Progress" }, ui.stepper),
      ui.tabs, ui.activity, ui.trace, ui.report));
    renderAll();
  }

  function renderAll() {
    if (!ui.title) return;
    renderMemUsed(); renderMeta(); renderBanner(); renderStepper(); renderTabs(); renderClarification(); renderTimeline(); renderTrace(); renderReport();
  }

  function paused() {
    return PAUSED.includes(S.status) || (S.st.clarification != null && !TERMINAL.includes(S.status));
  }

  function elapsed() {
    const start = S.st.startedTs ? Date.parse(S.st.startedTs) : null;
    if (!start) return "";
    const end = TERMINAL.includes(S.status) && S.st.lastTs ? Date.parse(S.st.lastTs) : Date.now();
    return fmtDuration(Math.max(0, end - start));
  }

  function renderMeta() {
    if (!ui.title) return;
    ui.title.textContent = S.objective || "Run";
    const shown = paused() ? "paused" : S.status;
    ui.status.replaceChildren(runChip(shown));
    const bits = [];
    const t = elapsed(); if (t) bits.push(`Elapsed ${t}`);
    bits.push(`${S.st.sqlCount} quer${S.st.sqlCount === 1 ? "y" : "ies"}`, `${S.st.llmCalls} model call${S.st.llmCalls === 1 ? "" : "s"}`);
    const tk = fmtTokens(S.st.tokens.in || S.st.tokens.out ? S.st.tokens : null); if (tk) bits.push(`${tk} tokens`);
    ui.meta.textContent = bits.join(" · ");
    const live = !TERMINAL.includes(S.status);
    renderTraceLink();
    ui.cancel.hidden = !live;
    ui.cancel.disabled = S.cancelBusy || S.status === "cancelling";
  }

  // ADA-352: link to the run's Langfuse trace, only when the API sent a http(s) trace_url.
  function renderTraceLink() {
    if (!ui.trace) return;
    const href = traceHref(S.run?.trace_url);
    ui.trace.hidden = !href;
    ui.trace.replaceChildren(...(href ? [h("a", { class: "btn btn--secondary btn--sm", href, target: "_blank", rel: "noopener noreferrer", text: "Open trace in Langfuse" })] : []));
  }

  // ADA-324: the workspace memories this run was shown, each linking to the review page.
  function renderMemUsed() {
    const list = S.st.memories;
    if (!ui.memUsed) return;
    ui.memUsed.hidden = !list.length;
    if (!list.length) return;
    ui.memUsed.replaceChildren(h("h2", { id: "memused-h", class: "h-sm", text: `Memories used (${list.length})` }),
      h("ul", { class: "memused__list" }, list.map((m) => h("li", {}, h("a", { class: "link", href: memoryHref(m.id), text: m.key || m.id }), h("span", { class: "muted small", text: ` ${m.kind}${m.version ? ` · v${m.version}` : ""}` })))));
  }

  function renderBanner() {
    if (!ui.banner) return;
    const live = !TERMINAL.includes(S.status);
    let node = null;
    if (live && S.conn === "disconnected") node = h("div", { class: "banner banner--error", role: "alert" }, ic("wifi-off", 16), h("p", {}, h("b", { text: "Disconnected. " }), "The API is not answering. The run may still be going; this view retries automatically."), h("button", { class: "btn btn--secondary btn--sm", type: "button", text: "Retry now", onclick: () => refresh().catch(() => {}) }));
    else if (live && S.conn === "reconnecting") node = h("div", { class: "banner banner--warn", role: "status" }, ic("clock", 16), h("p", {}, h("b", { text: "Reconnecting. " }), "Resuming the event stream from the last event."));
    else if (live && S.conn === "polling") node = h("div", { class: "banner banner--info", role: "status" }, ic("clock", 16), h("p", {}, h("b", { text: "Polling. " }), "The live stream is unavailable, so events arrive every 1.5 seconds."));
    ui.banner.replaceChildren(...(node ? [node] : []));
  }

  function renderStepper() {
    const states = phaseStates(S.st, paused() ? "paused" : S.status);
    ui.stepper.replaceChildren(...states.map((p, i) => h("li", { class: `step step--${p.state}`, "aria-current": p.state === "active" || p.state === "paused" ? "step" : null },
      h("span", { class: "step__dot", "aria-hidden": "true" }, p.state === "done" ? ic("check", 12) : p.state === "failed" ? ic("x", 12) : h("b", { text: String(i + 1) })),
      h("span", { class: "step__label", text: p.label }),
      h("span", { class: "sr-only", text: ` ${p.state}` }))));
  }

  const hasReport = () => !!(S.run?.report || S.st.report);
  const TABS = ["activity", "trace", "report"];
  function renderTabs() {
    const finished = TERMINAL.includes(S.status);
    if (finished && hasReport() && !S.userTab && S.tab !== "report") { S.tab = "report"; }
    const nAgents = agentTree().list.length;
    const pick = (t) => { S.tab = t; S.userTab = true; renderAll(); };
    const mk = (tid, text, badge) => h("button", { type: "button", role: "tab", id: `tab-${tid}`, class: "tab", "aria-selected": String(S.tab === tid), "aria-controls": `panel-${tid}`, tabindex: S.tab === tid ? "0" : "-1",
      onclick: () => pick(tid),
      onkeydown: (e) => {
        const i = TABS.indexOf(S.tab);
        const to = e.key === "ArrowRight" ? TABS[(i + 1) % TABS.length] : e.key === "ArrowLeft" ? TABS[(i + TABS.length - 1) % TABS.length] : e.key === "Home" ? TABS[0] : e.key === "End" ? TABS.at(-1) : null;
        if (to) { e.preventDefault(); pick(to); $(`#tab-${to}`).focus(); }
      } }, text, badge);
    const sig = `${S.tab}|${hasReport()}|${nAgents > 0}`; // counts are updated in place below: replacing a tab mid-click would lose the click
    if (ui.tabs.dataset.sig !== sig) {
      ui.tabs.dataset.sig = sig;
      ui.tabs.replaceChildren(mk("activity", "Activity", h("span", { class: "tab__n", text: String(S.st.rows.length) })),
        mk("trace", "Trace", nAgents ? h("span", { class: "tab__n", text: String(nAgents) }) : null),
        mk("report", "Report", hasReport() ? h("i", { class: "dot dot--ok", title: "Report ready" }) : null));
    }
    const setN = (tid, n) => { const b = ui.tabs.querySelector(`#tab-${tid} .tab__n`); if (b && b.textContent !== String(n)) b.textContent = String(n); };
    setN("activity", S.st.rows.length); setN("trace", nAgents);
    ui.activity.hidden = S.tab !== "activity";
    ui.trace.hidden = S.tab !== "trace";
    ui.report.hidden = S.tab !== "report";
  }

  // --- clarification ---
  function clarification() {
    if (S.st.clarification?.questions?.length) return S.st.clarification.questions;
    // No structured questions seen (events missing): fall back to the plain text of GET /runs/{id}.
    if (S.run?.question && PAUSED.includes(S.status)) return [{ id: "q1", text: S.run.question, options: [], default: null }];
    return null;
  }

  async function sendAnswer(answer) {
    S.answering = true; S.answerError = ""; renderClarification();
    try {
      await client.answer(id, answer);
      S.st.clarification = null; S.run = { ...S.run, status: "running", question: null }; S.status = "running"; S.answering = false;
      connect(); renderAll(); schedulePoll(300);
    } catch (ex) { S.answering = false; S.answerError = ex.message; renderClarification(); }
  }

  function renderClarification() {
    const qs = paused() ? clarification() : null;
    if (!qs) { ui.clar.replaceChildren(); ui.clar.dataset.sig = ""; return; }
    if (S.auto && !S.autoSent && !S.answering && qs.every((qn) => qn.default)) { S.autoSent = true; sendAnswer(composeAnswer(qs, {})); return; }
    const sig = JSON.stringify(qs) + S.answering + S.answerError;
    if (ui.clar.dataset.sig === sig) return;
    ui.clar.dataset.sig = sig;
    const picks = ui.picks ?? (ui.picks = {});
    const form = h("form", { class: "card clar", "aria-labelledby": "clar-h" , novalidate: true,
      onsubmit: async (e) => {
        e.preventDefault();
        const answer = composeAnswer(qs, picks);
        if (!answer.trim()) { S.answerError = "Choose an option or write an answer."; renderClarification(); return; }
        S.answering = true; S.answerError = ""; renderClarification();
        sendAnswer(answer);
      } },
      h("div", { class: "clar__head" }, h("span", { class: "clar__ic" }, ic("help", 18)),
        h("div", {}, h("h2", { id: "clar-h", text: "The run needs one answer" }), h("p", { class: "muted", text: "It is paused until you reply. Pick the closest option or write your own." }))),
      qs.map((qn) => {
        const cur = picks[qn.id] ?? (picks[qn.id] = { option: qn.default ?? null, text: "" });
        const name = `q-${qn.id}`;
        const free = h("input", { type: "text", class: "field", placeholder: "Or answer in your own words", "aria-label": `Your own answer to: ${qn.text}`, maxlength: "500", value: cur.text,
          oninput: (e) => { cur.text = e.target.value; if (cur.text) form.querySelectorAll(`input[name="${name}"]`).forEach((r) => { r.checked = false; }); } });
        const opts = (qn.options ?? []).map((o) => h("label", { class: "opt" },
          h("input", { type: "radio", name, value: o.id, checked: cur.option === o.id && !cur.text, onchange: () => { cur.option = o.id; cur.text = ""; free.value = ""; } }),
          h("span", { class: "opt__ui", "aria-hidden": "true" }),
          h("span", { class: "opt__text" }, o.label, o.id === qn.default ? h("em", { class: "opt__tag", text: "Suggested" }) : null)));
        return h("fieldset", { class: "clar__q" }, h("legend", { text: qn.text }), opts.length ? h("div", { class: "opts" }, opts) : null, free);
      }),
      S.answerError ? h("p", { class: "form-error", role: "alert", text: S.answerError }) : null,
      h("div", { class: "btn-row" }, h("button", { type: "submit", class: "btn btn--primary", disabled: S.answering, "aria-busy": S.answering ? "true" : null }, h("span", { text: S.answering ? "Sending…" : "Send answer" }), ic("check", 16))));
    ui.clar.replaceChildren(form);
    if (!ui.clar.dataset.focused) { ui.clar.dataset.focused = "1"; form.querySelector("input")?.focus({ preventScroll: true }); form.scrollIntoView({ block: "nearest" }); }
  }

  // --- timeline ---
  function rowSig(r) { return JSON.stringify([r.status, r.title, r.detail, r.durationMs, r.tokens, !!r.head, r.sql?.length, r.agentRunId]); }

  function rowEl(r, { inStream = false } = {}) {
    const li = h("li", { class: `row row--${r.kind} is-${r.status || "none"}`, data: { id: r.id } });
    const glyph = { node: "chevron-down", llm: "search", sql: "database", tool: "search", plan: "list-checks", repair: "flask-conical", verify: "shield-check", report: "file-text", clarify: "help", cancel: "x", error: "circle-alert", info: "check", agent: "tree", unknown: "clock" }[r.kind] ?? "check";
    const chips = [];
    if (r.agentRunId && !inStream) { const a = agentTree().byId.get(r.agentRunId); chips.push(h("span", { class: "meta meta--agent", title: `Agent ${r.agentRunId}` }, ic("tree", 12), a ? agentLabel(a) : shortId(r.agentRunId))); }
    if (r.durationMs != null) chips.push(h("span", { class: "meta", title: "Duration" }, ic("clock", 12), fmtDuration(r.durationMs)));
    if (r.tokens) chips.push(h("span", { class: "meta meta--tok", title: "Tokens" }, fmtTokens(r.tokens)));
    const body = h("div", { class: "row__body" },
      h("div", { class: "row__top" }, h("p", { class: "row__title", text: r.title }), h("span", { class: "row__chips" }, chips, r.status && r.kind !== "node" && r.kind !== "info" ? (r.status === "retry" && (r.kind === "clarify" || r.kind === "repair") ? chip("retry", r.kind === "repair" ? "Retry" : "Waiting") : chip(r.status)) : (r.status === "running" ? chip("running") : null))),
      r.detail ? h("p", { class: `row__detail${r.status === "error" ? " is-error" : ""}`, text: r.detail }) : null,
      r.sql ? sqlBlock(r.sql) : null,
      r.head && r.columns ? h("details", { class: "peek" }, h("summary", { text: `Result preview (${r.head.length} row${r.head.length === 1 ? "" : "s"})` }), dataTable(r.columns, r.head, { limit: 5 })) : null,
      payloadBlock(r));
    li.append(h("span", { class: "row__rail", "aria-hidden": "true" }, h("span", { class: "row__ic" }, ic(glyph, 14))), body);
    return li;
  }

  function payloadBlock(r) {
    const raw = r.resultPayload ? { call: r.payload, result: r.resultPayload } : r.payload;
    if (!raw || (typeof raw === "object" && !Object.keys(raw).length)) return null;
    const d = h("details", { class: "payload" }, h("summary", {}, ic("chevron-down", 12), h("span", { text: `Payload · event ${r.seq}` })));
    d.addEventListener("toggle", () => {
      if (d.open && !d.querySelector("pre")) d.append(h("pre", { class: "payload__pre", tabindex: "0" }, h("code", { text: JSON.stringify(redact(raw), null, 2) })));
    });
    return d;
  }

  function renderTimeline() {
    ui.empty.hidden = S.st.rows.length > 0;
    const near = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 160;
    let last = null; let added = false;
    S.st.rows.forEach((r, i) => {
      const sig = rowSig(r);
      const cached = S.cache.get(r.id);
      if (cached?.sig === sig) { last = cached.el; return; }
      const el = rowEl(r);
      if (cached) {
        const wasOpen = cached.el.querySelector(".payload")?.open;
        cached.el.replaceWith(el);
        if (wasOpen) el.querySelector(".payload")?.setAttribute("open", "");
        el.classList.add("no-enter");
      } else {
        ui.timeline.insertBefore(el, ui.timeline.children[i] ?? null); added = true;
      }
      S.cache.set(r.id, { sig, el });
      last = el;
    });
    if (added && near && last && S.tab === "activity" && !paused()) last.scrollIntoView({ block: "nearest" });
  }

  // --- trace: agent tree, gantt strip, per-agent event streams ---
  const agentTone = (s) => AGENT_STATUS[s] ?? ["plain", String(s ?? "Unknown")];
  const short = (n) => (n >= 10000 ? `${fmtNumber(Math.round(n / 100) / 10)}k` : fmtNumber(n));

  function selectAgent(aid, { open = false } = {}) {
    const t = S.trace;
    t.sel = aid; t.focus = aid;
    if (open) t.open.add(aid);
    ui.trace.dataset.sig = ""; renderTrace();
  }
  function toggleStream(aid) { const o = S.trace.open; if (o.has(aid)) o.delete(aid); else o.add(aid); S.trace.sel = aid; S.trace.focus = aid; ui.trace.dataset.sig = ""; renderTrace(); }
  function toggleFold(aid, fold) {
    const c = S.trace.collapsed;
    if (fold == null ? !c.has(aid) : fold) c.add(aid); else c.delete(aid);
    S.trace.sel = aid; S.trace.focus = aid; ui.trace.dataset.sig = ""; renderTrace();
  }

  function onTreeKey(e) {
    const item = e.target.closest?.('[role="treeitem"]');
    if (!item || e.target !== item) return; // keys inside an event stream belong to its own controls
    const T = agentTree();
    const node = T.byId.get(item.dataset.agent);
    if (!node) return;
    const vis = visibleNodes(T.roots, S.trace.collapsed);
    const i = vis.indexOf(node);
    const go = (n) => { if (n) { e.preventDefault(); selectAgent(n.id); } };
    switch (e.key) {
      case "ArrowDown": go(vis[i + 1]); break;
      case "ArrowUp": go(vis[i - 1]); break;
      case "Home": go(vis[0]); break;
      case "End": go(vis.at(-1)); break;
      case "ArrowRight":
        e.preventDefault();
        if (node.children.length && S.trace.collapsed.has(node.id)) toggleFold(node.id, false);
        else if (node.children.length) go(node.children[0]);
        else if (!S.trace.open.has(node.id)) toggleStream(node.id);
        break;
      case "ArrowLeft":
        e.preventDefault();
        if (node.children.length && !S.trace.collapsed.has(node.id)) toggleFold(node.id, true);
        else if (S.trace.open.has(node.id)) toggleStream(node.id);
        else go(T.byId.get(node.parentId));
        break;
      case "Enter": case " ": e.preventDefault(); toggleStream(node.id); break;
      default:
    }
  }

  function ganttView(T) {
    const bars = timelineBars(T);
    if (!bars.length) return null;
    const span = (T.endMs ?? 0) - (T.startMs ?? 0);
    const axis = h("li", { class: "gantt__row gantt__axis", "aria-hidden": "true" }, h("span", { class: "gantt__name" }), h("span", { class: "gantt__track" }, axisTicks(span, (ui.trace.clientWidth || 900) < 600 ? 2 : 4).map((tk) => { const s = h("span", { class: "gantt__tick", text: tk.label }); s.style.left = `${tk.pct}%`; if (tk.pct >= 100) s.classList.add("is-end"); return s; })));
    const rows = bars.map((b) => {
      const [, label] = agentTone(b.status);
      const sel = S.trace.sel === b.id;
      const bar = h("button", { type: "button", class: `gantt__bar gantt__bar--${b.status}${b.running ? " is-running" : ""}${sel ? " is-sel" : ""}`, title: `${b.label}: ${label}, ${fmtDuration(b.endMs - b.startMs)}`,
        "aria-label": `${b.label}, ${label}, from ${fmtOffset(b.startMs - T.startMs)} to ${fmtOffset(b.endMs - T.startMs)}${b.running ? ", still running" : ""}. Show in tree`, onclick: () => selectAgent(b.id) });
      bar.style.left = `${b.left}%`; bar.style.width = `${b.width}%`;
      const name = h("span", { class: "gantt__name", title: b.label, text: b.short });
      name.style.paddingLeft = `${Math.min(b.depth, 3) * 12}px`;
      return h("li", { class: "gantt__row" }, name, h("span", { class: "gantt__track" }, bar));
    });
    return h("ol", { class: "gantt", "aria-label": "Agent timeline: each bar spans the time an agent ran; overlapping bars ran in parallel" }, axis, rows);
  }

  function agentItem(node, level, T, counter) {
    const t = S.trace;
    const [tone, label] = agentTone(node.status);
    const hasKids = node.children.length > 0;
    const expanded = hasKids && !t.collapsed.has(node.id);
    const streamOpen = t.open.has(node.id);
    const idx = counter.n++;
    const name = agentLabel(node);
    const dur = node.durationMs != null ? fmtDuration(node.durationMs) : "";
    const meta = [];
    if (dur) meta.push(h("span", { class: "meta", title: "Duration" }, ic("clock", 12), dur));
    meta.push(h("span", { class: "meta meta--tok", title: "Tokens used", text: `${fmtNumber(node.usage.tokens)} tok` }));
    if (node.role !== "orchestrator") meta.push(h("span", { class: "meta", title: "Findings returned", text: `${node.findings} finding${node.findings === 1 ? "" : "s"}` }));
    const bars = budgetBars(node);
    const budgetsEl = bars.length ? h("div", { class: "budgets" }, bars.map((b) => {
      const fill = h("i", { class: "budget__fill" });
      fill.style.width = `${Math.round(b.frac * 100)}%`;
      return h("div", { class: `budget${b.over ? " is-full" : b.frac >= 0.8 ? " is-high" : ""}`, role: "meter", "aria-label": `${b.label}: ${fmtNumber(b.used)} of ${fmtNumber(b.max)}`, "aria-valuemin": "0", "aria-valuemax": String(b.max), "aria-valuenow": String(Math.min(b.used, b.max)) },
        h("span", { class: "budget__label", text: b.label }), h("span", { class: "budget__track" }, fill), h("span", { class: "budget__val", text: `${short(b.used)} / ${short(b.max)}` }));
    })) : null;
    const row = h("div", { class: "agent__row", onclick: (e) => { if (e.target.closest(".agent__fold")) return; toggleStream(node.id); } },
      hasKids ? h("button", { type: "button", class: "agent__fold", tabindex: "-1", "aria-hidden": "true", title: expanded ? "Collapse children" : "Expand children", onclick: () => toggleFold(node.id) }, ic("chevron-down", 14)) : h("span", { class: "agent__fold agent__fold--none", "aria-hidden": "true" }),
      h("span", { class: "agent__ic", "aria-hidden": "true" }, ic(node.role === "orchestrator" ? "tree" : "database", 16)),
      h("div", { class: "agent__main" },
        h("div", { class: "agent__top" },
          h("b", { class: "agent__name", text: name }), chip(tone, label),
          node.retryOf ? chip("retry", "Retry") : null,
          node.retriedBy && node.status === "failed" ? h("span", { class: "muted small", text: "retried" }) : null,
          node.orphan ? h("span", { class: "muted small", text: "parent unknown" }) : null,
          h("span", { class: "agent__meta" }, meta)),
        node.brief && !/^Plan step /.test(node.brief) ? h("p", { class: "agent__brief", text: clip(node.brief, 200) }) : null,
        node.result ? h("p", { class: "agent__brief", text: clip(node.result, 240) }) : null,
        budgetsEl,
        node.error ? h("p", { class: "agent__error" }, ic("circle-alert", 14), h("span", { text: clip(node.error, 300) })) : null),
      h("span", { class: "agent__chev", "aria-hidden": "true", title: streamOpen ? "Hide events" : "Show events" }, ic("chevron-down", 14)));
    const kids = [row];
    if (streamOpen) {
      const st = S.agentStates.get(node.id);
      kids.push(h("div", { class: "agent__stream", id: `stream-${idx}`, role: "region", "aria-label": `Events of ${name}` },
        st && st.rows.length ? h("ol", { class: "timeline timeline--agent" }, st.rows.map((r) => { const el = rowEl(r, { inStream: true }); el.classList.add("no-enter"); return el; })) : h("p", { class: "muted small", text: "No events recorded for this agent yet." })));
    }
    if (hasKids && expanded) kids.push(h("ul", { role: "group", class: "agent__kids" }, node.children.map((c) => agentItem(c, level + 1, T, counter))));
    const summary = `${name}, ${label}${dur ? `, ${dur}` : ""}, ${fmtNumber(node.usage.tokens)} tokens${node.error ? `, error: ${clip(node.error, 80)}` : ""}`;
    return h("li", { role: "treeitem", class: `agent agent--${node.status}${t.sel === node.id ? " is-sel" : ""}${streamOpen ? " is-open" : ""}`, "aria-level": String(level), "aria-selected": String(t.sel === node.id),
      "aria-expanded": hasKids ? String(expanded) : null, "aria-label": summary, "aria-controls": streamOpen ? `stream-${idx}` : null, tabindex: t.sel === node.id ? "0" : "-1", data: { agent: node.id } }, kids);
  }

  function renderTrace() {
    if (S.tab !== "trace") return;
    const T = agentTree();
    const t = S.trace;
    if (!t.sel || !T.byId.has(t.sel)) t.sel = T.list[0]?.id ?? null;
    const sig = JSON.stringify([T.list.map((a) => [a.id, a.status, a.usage, a.endMs, a.error, a.retryOf]), [...t.open], [...t.collapsed], t.sel, S.tagged.length, T.endMs]);
    if (ui.trace.dataset.sig === sig) return;
    ui.trace.dataset.sig = sig;
    if (!T.list.length) {
      ui.trace.replaceChildren(emptyState("No agent tree for this run", "Investigators appear here when a run fans out into parallel agents. This run used a single agent; the Activity tab has every step."));
      return;
    }
    const had = ui.trace.contains(document.activeElement) && document.activeElement.matches?.('[role="treeitem"]') ? document.activeElement.dataset.agent : null;
    const tot = totals(T);
    const stat = (k, v) => h("div", { class: "stat" }, h("dt", { text: k }), h("dd", { text: v }));
    const gantt = ganttView(T);
    const tree = h("ul", { role: "tree", class: "agent-tree", "aria-label": "Agents", onkeydown: onTreeKey }, T.roots.map((r) => agentItem(r, 1, T, { n: 0 })));
    ui.trace.replaceChildren(h("div", { class: "trace" },
      h("dl", { class: "stats" }, stat("Agents", String(tot.agents)), stat("In parallel (max)", String(T.maxParallel)), stat("Tokens", fmtNumber(tot.tokens)), stat("Failed", String(tot.failed)), stat("Findings", String(tot.findings))),
      gantt ? h("section", { class: "card trace__card", "aria-labelledby": "gantt-h" }, h("h2", { id: "gantt-h", class: "h-sm", text: "Timeline" }), gantt) : null,
      h("section", { class: "card trace__card", "aria-labelledby": "tree-h" },
        h("div", { class: "section__head" }, h("h2", { id: "tree-h", class: "h-sm", text: "Agents" }), h("p", { class: "muted small keys", text: "Arrow keys move, Enter shows events" })),
        tree)));
    const want = t.focus ?? had;
    t.focus = null;
    if (want) { const el = [...ui.trace.querySelectorAll('[role="treeitem"]')].find((n) => n.dataset.agent === want); el?.focus({ preventScroll: false }); }
  }

  // --- report ---
  function reportView() {
    return S.run?.report ? { kind: S.run.report_kind ?? "full", markdown: S.run.report } : S.st.report;
  }

  function renderReport() {
    if (S.tab !== "report") return;
    const rep = reportView();
    const sig = JSON.stringify([rep?.markdown?.length, rep?.kind, S.status, S.artifacts?.length, [...S.artifactOpen], Object.keys(S.loadedArtifacts).length, S.run?.budgets_used, S.run?.error, S.st.sqlCount, S.st.llmCalls, S.st.tokens.in + S.st.tokens.out, S.highlight?.key, Math.round((ui.report.clientWidth || 0) / 40)]);
    if (ui.report.dataset.sig === sig) return;
    ui.report.dataset.sig = sig;
    if (!rep) {
      const fin = TERMINAL.includes(S.status);
      const lastErr = [...S.st.rows].reverse().find((r) => r.kind === "error");
      ui.report.replaceChildren(fin
        ? emptyState(S.status === "cancelled" ? "Run cancelled" : "No report was produced", S.run?.error || (lastErr ? lastErr.detail || lastErr.title : "The run ended before it wrote a report. The activity tab shows what happened."))
        : h("div", { class: "empty" }, h("span", { class: "spinner", "aria-hidden": "true" }), h("h2", { text: "The report is not ready yet" }), h("p", { class: "muted", text: "It appears here when the run finishes. The activity tab shows progress." })));
      return;
    }
    if (S.artifacts == null && !S.artifactsLoading) loadArtifacts();
    const budgets = S.run?.budgets_used ? Object.entries(S.run.budgets_used).filter(([, v]) => ["number", "string"].includes(typeof v)) : [];
    const stat = (k, v) => h("div", { class: "stat" }, h("dt", { text: k }), h("dd", { text: v }));
    const md = markdownToDOM(document, rep.markdown, { onCode: (code, lang) => sqlBlock(code, { label: (lang || "code").toUpperCase() }), evidence: true, stepArtifacts: stepArtifactsOf(S.st.rows) });
    [...md.querySelectorAll(".claim")].forEach((c, i) => { c.dataset.claim = String(i); if (S.highlight?.claim === i) c.classList.add("is-active"); });
    md.addEventListener("click", (e) => {
      const a = e.target.closest("a[data-artifact]");
      const claim = e.target.closest(".claim");
      if (a) e.preventDefault();
      if (claim) showEvidence(claim, a?.dataset.artifact ?? null);
      else if (a) openArtifact(a.dataset.artifact, true);
    });
    const cov = coverageOf(rep.markdown);
    ui.report.replaceChildren(
      h("div", { class: "report" },
        h("div", { class: "report__bar" },
          h("div", { class: "report__tags" }, chip(rep.kind === "partial" ? "retry" : "ok", rep.kind === "partial" ? "Partial report" : "Full report"), S.status === "partial" || rep.kind === "partial" ? h("span", { class: "muted small", text: "Budgets ran out or some steps failed; read the caveats." }) : null,
            cov ? h("span", { class: `chip chip--${cov.supported === cov.total ? "ok" : "retry"} chip--coverage`, title: "Verification audit: statements with figures that trace to a stored result", "aria-label": `Claim coverage: ${cov.supported} of ${cov.total} quantitative statements trace to a stored result, ${cov.pct} percent` }, ic("shield-check", 14), `Claim coverage ${cov.supported}/${cov.total} · ${cov.pct}%`) : null),
          copyBtn(rep.markdown, "Copy markdown")),
        rep.truncated ? h("div", { class: "banner banner--warn" }, ic("circle-alert", 16), h("p", { text: "This report was clipped inside the event stream. Open the run from the API for the full text." })) : null,
        h("dl", { class: "stats" },
          stat("SQL queries", String(S.st.sqlCount)), stat("Model calls", String(S.st.llmCalls)),
          stat("Tokens", fmtNumber(S.st.tokens.in + S.st.tokens.out)), stat("Elapsed", elapsed() || "n/a"),
          ...budgets.filter(([k]) => !/token/i.test(k)).slice(0, 4).map(([k, v]) => stat(k.replace(/_/g, " "), typeof v === "number" ? fmtNumber(v) : String(v)))),
        h("article", { class: "card report__body" }, md),
        chartsView(),
        h("section", { class: "section", "aria-labelledby": "art-h" },
          h("div", { class: "section__head" }, h("h2", { id: "art-h", text: "Artifacts" })),
          artifactsView())));
    restoreClaimFocus();
  }

  function restoreClaimFocus() {
    const f = S.claimFocus;
    if (!f) return;
    const claim = ui.report.querySelector(`.claim[data-claim="${f.claim}"]`);
    const a = (f.art && [...(claim?.querySelectorAll("a[data-artifact]") ?? [])].find((x) => x.dataset.artifact === f.art)) || claim?.querySelector("a[data-artifact]");
    a?.focus({ preventScroll: true });
  }

  // Rows of artifact `aid` that hold the figures of the statement picked in the report.
  function evidenceRows(aid) {
    const d = S.loadedArtifacts[aid];
    if (!S.highlight || !S.highlight.ids.includes(aid) || !d?.preview) return null;
    return new Set(matchRows(d.preview.columns, d.preview.rows, S.highlight.figures).rows);
  }

  function showEvidence(claimEl, preferId) {
    let figures = [];
    try { figures = JSON.parse(claimEl.dataset.figures || "[]"); } catch { /* no figures */ }
    const ids = (claimEl.dataset.artifacts || "").split(" ").filter(Boolean);
    if (!ids.length) return;
    S.highlight = { key: String(Date.now()), claim: Number(claimEl.dataset.claim), ids, figures };
    S.claimFocus = { claim: S.highlight.claim, art: preferId };
    ids.forEach((a) => S.artifactOpen.add(a));
    ui.report.dataset.sig = ""; renderReport();
    Promise.all(ids.map(loadArtifact)).then(() => {
      if (!alive) return;
      ui.report.dataset.sig = ""; renderReport();
      S.claimFocus = null;
      const first = ui.report.querySelector(".artifact .is-evidence") ?? document.getElementById(`art-${CSS.escape(ids[0])}`);
      first?.scrollIntoView({ block: "center" });
    });
  }

  // Charts from the artifacts' preview rows (inline SVG, see charts.js); other results stay tables.
  function chartsView() {
    const list = (S.artifacts ?? []).slice(0, 8);
    const w = Math.max(300, Math.min(760, (ui.report.clientWidth || 900) - 64));
    const cards = [];
    for (const a of list) {
      const d = S.loadedArtifacts[a.artifact_id];
      if (!d?.preview) continue;
      const m = chooseChart(d.preview.columns, d.preview.rows);
      if (m.type === "table") continue;
      const hl = evidenceRows(a.artifact_id);
      const chart = renderChart(document, m, { width: w, makeTable: () => dataTable(d.preview.columns, d.preview.rows, { limit: 100, highlight: hl }),
        extra: h("button", { type: "button", class: "btn btn--ghost btn--sm", onclick: () => openArtifact(a.artifact_id, true) }, ic("file-text", 14), h("span", { text: a.artifact_id })) });
      if (hl) highlightRows(chart, hl);
      cards.push(h("li", { class: "card chart-card" }, chart));
    }
    if (!cards.length) return null;
    return h("section", { class: "section", "aria-labelledby": "charts-h" },
      h("div", { class: "section__head" }, h("h2", { id: "charts-h", text: "Charts" })), h("ul", { class: "artifacts charts" }, cards));
  }

  async function loadArtifact(aid) {
    if (S.loadedArtifacts[aid]) return;
    S.inflight ??= new Map();
    if (!S.inflight.has(aid)) {
      S.inflight.set(aid, client.artifact(id, aid).then((d) => { S.loadedArtifacts[aid] = d; }, (ex) => { S.loadedArtifacts[aid] = { error: ex.message }; }));
    }
    await S.inflight.get(aid);
  }

  async function loadArtifacts() {
    S.artifactsLoading = true;
    try { S.artifacts = await client.artifacts(id); } catch (ex) { S.artifacts = []; S.artifactsError = ex.message; }
    S.artifactsLoading = false;
    renderReport();
    // Previews feed the charts; a few small requests, kept to the first eight artifacts.
    Promise.all((S.artifacts ?? []).slice(0, 8).map((a) => loadArtifact(a.artifact_id))).then(() => { if (alive) { ui.report.dataset.sig = ""; renderReport(); } });
  }

  function artifactsView() {
    if (S.artifacts == null) return h("p", { class: "muted", text: "Loading artifacts…" });
    if (!S.artifacts.length) return h("p", { class: "muted", text: S.artifactsError ? `Could not load artifacts: ${S.artifactsError}` : "This run stored no artifacts." });
    return h("ul", { class: "artifacts" }, S.artifacts.map((a) => {
      const aid = a.artifact_id;
      const open = S.artifactOpen.has(aid);
      const data = S.loadedArtifacts[aid];
      const hl = evidenceRows(aid);
      return h("li", { class: `card artifact${hl ? " is-cited" : ""}`, id: `art-${aid}` },
        h("div", { class: "artifact__top" },
          h("span", { class: "artifact__ic" }, ic("file-text", 16)),
          h("div", { class: "artifact__name" }, h("b", { text: aid }), h("small", { class: "muted", text: [(a.tables ?? []).length ? `tables ${a.tables.join(", ")}` : null, a.row_count != null ? `${fmtNumber(a.row_count)} rows${a.truncated ? " (capped)" : ""}` : null].filter(Boolean).join(" · ") })),
          h("button", { type: "button", class: "btn btn--secondary btn--sm", "aria-expanded": String(open), onclick: () => openArtifact(aid, !open) }, h("span", { text: open ? "Hide preview" : "Preview" }))),
        open ? (data?.error ? h("p", { class: "form-error", role: "alert", text: data.error }) : data ? h("div", {}, hl ? h("p", { class: `evidence-note small${hl.size ? "" : " is-none"}`, role: "status", text: hl.size ? `${hl.size} row${hl.size === 1 ? "" : "s"} hold the figures from the statement you picked.` : S.highlight.figures.length ? "No cell in this preview holds the figures from that statement; it may be a derived number or sit beyond the preview rows." : "That statement cites this result but states no figure to locate." }) : null,
          dataTable(data.preview.columns, data.preview.rows, { limit: 100, highlight: hl }),
          data.preview.preview_truncated ? h("p", { class: "muted small", text: `Showing the first ${data.preview.preview_rows} of ${fmtNumber(data.row_count)} rows.` }) : null,
          data.sql ? sqlBlock(data.sql, { label: `SQL · ${data.elapsed_ms} ms` }) : null) : h("p", { class: "muted", text: "Loading preview…" })) : null);
    }));
  }

  async function openArtifact(aid, open) {
    if (open) S.artifactOpen.add(aid); else S.artifactOpen.delete(aid);
    S.tab = "report"; S.userTab = true; renderTabs(); ui.report.dataset.sig = ""; renderReport();
    if (open && !S.loadedArtifacts[aid]) {
      await loadArtifact(aid);
      ui.report.dataset.sig = ""; renderReport();
    }
    if (open) document.getElementById(`art-${CSS.escape(aid)}`)?.scrollIntoView({ block: "nearest" });
  }

  async function cancelRun() {
    S.cancelBusy = true; renderMeta();
    try { await client.cancel(id); await refresh(); } catch (ex) { S.banner = ex.message; ui.banner.replaceChildren(h("div", { class: "banner banner--error", role: "alert" }, ic("circle-alert", 16), h("p", { text: `Could not cancel: ${ex.message}` }))); }
    S.cancelBusy = false; renderMeta();
  }

  boot();
  return stop;
}

function skeleton() {
  return h("div", { class: "skeleton", "aria-busy": "true", "aria-label": "Loading run" }, h("i", { class: "sk sk--title" }), h("i", { class: "sk sk--line" }), h("i", { class: "sk sk--card" }), h("i", { class: "sk sk--card" }));
}

// ---------- boot ----------

window.addEventListener("hashchange", route);
renderRecent();
hydrateIcons();
// Mock only: `?mock=1&seed=late|revenue` starts that scripted run on load, handy for demos.
const seed = MOCK ? q.get("seed") : null;
if (seed && !location.hash) {
  const objective = seed === "revenue" ? EXAMPLES[0] : seed === "fanout" ? EXAMPLES[4] : EXAMPLES[1];
  client.createRun(objective).then(({ run_id: id }) => {
    store.upsert({ id, objective, ts: Date.now(), status: "running", auto: q.get("auto") === "1" });
    location.hash = `#/run/${encodeURIComponent(id)}`;
  });
} else route();
