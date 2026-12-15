// Run console: one shell, three views (composer, run, runs list). All text goes through
// textContent; the only innerHTML is the static icon table in icons.js.
import { createClient } from "./api.js";
import { icon } from "./icons.js";
import {
  PHASES, TERMINAL, PAUSED, newState, applyEvent, phaseStates, fmtDuration, fmtNumber, fmtTokens,
  clip, redact, markdownToDOM, tokenizeSql, composeAnswer,
} from "./render.js";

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

function dataTable(columns, rows, { limit = 50 } = {}) {
  const shown = (rows ?? []).slice(0, limit);
  const num = (v) => typeof v === "number";
  const cell = (v) => (v == null ? "null" : num(v) ? fmtNumber(v) : typeof v === "object" ? JSON.stringify(v) : String(v));
  const t = h("table", {},
    h("thead", {}, h("tr", {}, (columns ?? []).map((c) => h("th", { scope: "col", text: String(c) })))),
    h("tbody", {}, shown.map((r) => h("tr", {}, (Array.isArray(r) ? r : (columns ?? []).map((c) => r[c])).map((v) => h("td", { class: num(v) ? "num" : v == null ? "nil" : "", text: cell(v) }))))));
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
];

function viewComposer() {
  document.title = "New run · DataWorker";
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
      const { run_id: id } = await client.createRun(objective);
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
      h("div", { class: "chips", role: "group", "aria-label": "Example questions" },
        EXAMPLES.map((t) => h("button", { type: "button", class: "chip-btn", text: t, onclick: () => { ta.value = t; ta.focus(); } }))),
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
    auto: !!store.all().find((r) => r.id === id)?.auto,
  };
  const ui = {};
  let alive = true;

  main.replaceChildren(h("div", { class: "page page--run" }, skeleton()));

  const stop = () => { alive = false; S.sub?.close(); clearTimeout(S.pollTimer); clearInterval(S.tick); };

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
  function onEvent(ev) {
    const k = ev.payload?.kind;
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
    ui.tabs = h("div", { class: "tabs", role: "tablist", "aria-label": "Run views" });
    ui.activity = h("section", { id: "panel-activity", role: "tabpanel", "aria-labelledby": "tab-activity", class: "panel" });
    ui.report = h("section", { id: "panel-report", role: "tabpanel", "aria-labelledby": "tab-report", class: "panel", hidden: true });
    ui.clar = h("div", { class: "clar-slot" });
    ui.timeline = h("ol", { class: "timeline", "aria-label": "Event timeline" });
    ui.empty = h("div", { class: "empty empty--inline" }, h("span", { class: "spinner", "aria-hidden": "true" }), h("p", { class: "muted", text: "Waiting for the first event…" }));
    ui.activity.append(ui.clar, ui.empty, ui.timeline);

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
        h("div", { class: "run__actions" }, h("code", { class: "id", text: id }), idBtn, exp, ui.cancel)),
      ui.banner,
      h("section", { class: "card stepper-card", "aria-label": "Progress" }, ui.stepper),
      ui.tabs, ui.activity, ui.report));
    renderAll();
  }

  function renderAll() {
    if (!ui.title) return;
    renderMeta(); renderBanner(); renderStepper(); renderTabs(); renderClarification(); renderTimeline(); renderReport();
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
    ui.cancel.hidden = !live;
    ui.cancel.disabled = S.cancelBusy || S.status === "cancelling";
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
  function renderTabs() {
    const finished = TERMINAL.includes(S.status);
    if (finished && hasReport() && !S.userTab && S.tab !== "report") { S.tab = "report"; }
    const mk = (id, text, badge) => h("button", { type: "button", role: "tab", id: `tab-${id}`, class: "tab", "aria-selected": String(S.tab === id), "aria-controls": `panel-${id}`, tabindex: S.tab === id ? "0" : "-1",
      onclick: () => { S.tab = id; S.userTab = true; renderAll(); }, onkeydown: (e) => { if (e.key === "ArrowRight" || e.key === "ArrowLeft") { S.tab = S.tab === "activity" ? "report" : "activity"; S.userTab = true; renderAll(); $(`#tab-${S.tab}`).focus(); } } }, text, badge);
    const sig = `${S.tab}|${hasReport()}|${S.st.rows.length}`;
    if (ui.tabs.dataset.sig !== sig) {
      ui.tabs.dataset.sig = sig;
      ui.tabs.replaceChildren(mk("activity", "Activity", h("span", { class: "tab__n", text: String(S.st.rows.length) })), mk("report", "Report", hasReport() ? h("i", { class: "dot dot--ok", title: "Report ready" }) : null));
    }
    ui.activity.hidden = S.tab !== "activity";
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
  function rowSig(r) { return JSON.stringify([r.status, r.title, r.detail, r.durationMs, r.tokens, !!r.head, r.sql?.length]); }

  function rowEl(r) {
    const li = h("li", { class: `row row--${r.kind} is-${r.status || "none"}`, data: { id: r.id } });
    const glyph = { node: "chevron-down", llm: "search", sql: "database", tool: "search", plan: "list-checks", repair: "flask-conical", verify: "shield-check", report: "file-text", clarify: "help", cancel: "x", error: "circle-alert", info: "check", unknown: "clock" }[r.kind] ?? "check";
    const chips = [];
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

  // --- report ---
  function reportView() {
    return S.run?.report ? { kind: S.run.report_kind ?? "full", markdown: S.run.report } : S.st.report;
  }

  function renderReport() {
    if (S.tab !== "report") return;
    const rep = reportView();
    const sig = JSON.stringify([rep?.markdown?.length, rep?.kind, S.status, S.artifacts?.length, [...S.artifactOpen], Object.keys(S.loadedArtifacts).length, S.run?.budgets_used, S.run?.error, S.st.sqlCount, S.st.llmCalls, S.st.tokens.in + S.st.tokens.out]);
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
    const md = markdownToDOM(document, rep.markdown, { onCode: (code, lang) => sqlBlock(code, { label: (lang || "code").toUpperCase() }) });
    md.addEventListener("click", (e) => {
      const a = e.target.closest("a[data-artifact]");
      if (a) { e.preventDefault(); openArtifact(a.dataset.artifact, true); }
    });
    ui.report.replaceChildren(
      h("div", { class: "report" },
        h("div", { class: "report__bar" },
          h("div", { class: "report__tags" }, chip(rep.kind === "partial" ? "retry" : "ok", rep.kind === "partial" ? "Partial report" : "Full report"), S.status === "partial" || rep.kind === "partial" ? h("span", { class: "muted small", text: "Budgets ran out or some steps failed; read the caveats." }) : null),
          copyBtn(rep.markdown, "Copy markdown")),
        rep.truncated ? h("div", { class: "banner banner--warn" }, ic("circle-alert", 16), h("p", { text: "This report was clipped inside the event stream. Open the run from the API for the full text." })) : null,
        h("dl", { class: "stats" },
          stat("SQL queries", String(S.st.sqlCount)), stat("Model calls", String(S.st.llmCalls)),
          stat("Tokens", fmtNumber(S.st.tokens.in + S.st.tokens.out)), stat("Elapsed", elapsed() || "n/a"),
          ...budgets.filter(([k]) => !/token/i.test(k)).slice(0, 4).map(([k, v]) => stat(k.replace(/_/g, " "), typeof v === "number" ? fmtNumber(v) : String(v)))),
        h("article", { class: "card report__body" }, md),
        h("section", { class: "section", "aria-labelledby": "art-h" },
          h("div", { class: "section__head" }, h("h2", { id: "art-h", text: "Artifacts" })),
          artifactsView())));
  }

  async function loadArtifacts() {
    S.artifactsLoading = true;
    try { S.artifacts = await client.artifacts(id); } catch (ex) { S.artifacts = []; S.artifactsError = ex.message; }
    S.artifactsLoading = false;
    renderReport();
  }

  function artifactsView() {
    if (S.artifacts == null) return h("p", { class: "muted", text: "Loading artifacts…" });
    if (!S.artifacts.length) return h("p", { class: "muted", text: S.artifactsError ? `Could not load artifacts: ${S.artifactsError}` : "This run stored no artifacts." });
    return h("ul", { class: "artifacts" }, S.artifacts.map((a) => {
      const aid = a.artifact_id;
      const open = S.artifactOpen.has(aid);
      const data = S.loadedArtifacts[aid];
      return h("li", { class: "card artifact", id: `art-${aid}` },
        h("div", { class: "artifact__top" },
          h("span", { class: "artifact__ic" }, ic("file-text", 16)),
          h("div", { class: "artifact__name" }, h("b", { text: aid }), h("small", { class: "muted", text: [(a.tables ?? []).length ? `tables ${a.tables.join(", ")}` : null, a.row_count != null ? `${fmtNumber(a.row_count)} rows${a.truncated ? " (capped)" : ""}` : null].filter(Boolean).join(" · ") })),
          h("button", { type: "button", class: "btn btn--secondary btn--sm", "aria-expanded": String(open), onclick: () => openArtifact(aid, !open) }, h("span", { text: open ? "Hide preview" : "Preview" }))),
        open ? (data?.error ? h("p", { class: "form-error", role: "alert", text: data.error }) : data ? h("div", {}, dataTable(data.preview.columns, data.preview.rows, { limit: 100 }),
          data.preview.preview_truncated ? h("p", { class: "muted small", text: `Showing the first ${data.preview.preview_rows} of ${fmtNumber(data.row_count)} rows.` }) : null,
          data.sql ? sqlBlock(data.sql, { label: `SQL · ${data.elapsed_ms} ms` }) : null) : h("p", { class: "muted", text: "Loading preview…" })) : null);
    }));
  }

  async function openArtifact(aid, open) {
    if (open) S.artifactOpen.add(aid); else S.artifactOpen.delete(aid);
    S.tab = "report"; S.userTab = true; renderTabs(); ui.report.dataset.sig = ""; renderReport();
    if (open && !S.loadedArtifacts[aid]) {
      try { S.loadedArtifacts[aid] = await client.artifact(id, aid); } catch (ex) { S.loadedArtifacts[aid] = { error: ex.message }; }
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
  const objective = seed === "revenue" ? EXAMPLES[0] : EXAMPLES[1];
  client.createRun(objective).then(({ run_id: id }) => {
    store.upsert({ id, objective, ts: Date.now(), status: "running", auto: q.get("auto") === "1" });
    location.hash = `#/run/${encodeURIComponent(id)}`;
  });
} else route();
