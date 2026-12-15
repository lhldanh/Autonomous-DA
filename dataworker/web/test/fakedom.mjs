// A tiny DOM stand-in for node tests: enough of createElement/createElementNS/textContent/append
// to build what render.js and charts.js build, and to inspect it. Text is never parsed as markup.
export class Text { constructor(v) { this.text = String(v); } get textContent() { return this.text; } }

export class El {
  constructor(tag) { this.tag = tag; this.attrs = {}; this.children = []; this.dataset = {}; this.listeners = {}; this.hidden = false; this.classList = { toggle: () => {}, add: () => {} }; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
  append(...kids) { for (const k of kids) this.children.push(typeof k === "string" ? new Text(k) : k); }
  addEventListener(type, fn) { (this.listeners[type] ??= []).push(fn); }
  get firstChild() { return this.children[0] ?? null; }
  set textContent(v) { this.children = [new Text(String(v))]; }
  get textContent() { return this.children.map((c) => c.textContent).join(""); }
  set className(v) { this.attrs.class = v; }
  get className() { return this.attrs.class ?? ""; }
  walk(fn) { fn(this); for (const c of this.children) if (c instanceof El) c.walk(fn); }
  find(pred) { const out = []; this.walk((n) => { if (pred(n)) out.push(n); }); return out; }
}

export const doc = {
  createElement: (t) => new El(t),
  createElementNS: (_ns, t) => new El(t),
  createTextNode: (v) => new Text(v),
};

// Everything a test needs to know about safety: tags used, attribute names/values, all text.
export function inspect(root) {
  const tags = new Set(), attrNames = new Set(), attrValues = [], texts = [];
  const visit = (n) => {
    if (n instanceof Text) { texts.push(n.text); return; }
    tags.add(n.tag);
    for (const [k, v] of Object.entries(n.attrs)) { attrNames.add(k); attrValues.push(v); }
    for (const [k, v] of Object.entries(n)) if (["href", "title", "rel", "target", "scope", "type"].includes(k) && typeof v === "string") { attrNames.add(k); attrValues.push(v); }
    n.children.forEach(visit);
  };
  visit(root);
  return { tags, attrNames, attrValues, texts, text: texts.join("") };
}
