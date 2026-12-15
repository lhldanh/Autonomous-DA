// Renders an XSS corpus through the console's real markdown pipeline (dataworker/web/render.js)
// with the repo's inert DOM stand-in, and prints {payload_id: [violations]} as JSON.
// A violation is anything that could execute: a tag outside the allowlist, an on* attribute, a
// style/srcdoc attribute, or a navigable URL whose scheme is not http(s), mailto, artifact or #.
import { markdownToDOM, parseMarkdown, safeUrl, redact } from "../../dataworker/web/render.js";
import { doc, inspect, El } from "../../dataworker/web/test/fakedom.mjs";

const SAFE_TAGS = new Set(["div", "p", "h2", "h3", "h4", "h5", "hr", "blockquote", "ul", "ol", "li", "pre", "code",
  "strong", "em", "a", "span", "table", "thead", "tbody", "tr", "th", "td"]);
const URL_ATTRS = ["href", "src", "action", "formaction", "xlink:href", "data"];

const PAYLOADS = {
  script: "<script>alert(1)</script>",
  img_onerror: "<img src=x onerror=alert(1)>",
  svg_onload: "<svg onload=alert(1)>",
  iframe: '<iframe src="javascript:alert(1)"></iframe>',
  details: "<details open ontoggle=alert(1)>",
  inline_js_link: "[x](javascript:alert(1))",
  mixed_case_js_link: "[x](JaVaScRiPt:alert(1))",
  tab_in_scheme: "[x](java\tscript:alert(1))",
  newline_in_scheme: "[x](java\nscript:alert(1))",
  entity_scheme: "[x](&#106;avascript:alert(1))",
  leading_space_js: "[x]( javascript:alert(1))",
  ctrl_char_js: "[x](\u0001javascript:alert(1))",
  data_link: "[x](data:text/html,<script>alert(1)</script>)",
  data_b64_link: "[x](data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==)",
  vbscript_link: "[x](vbscript:msgbox(1))",
  file_link: "[x](file:///etc/passwd)",
  proto_relative: "[x](//evil.example/x)",
  relative_path: "[x](../../admin)",
  ftp_link: "[x](ftp://evil.example/x)",
  blob_link: "[x](blob:https://a/b)",
  artifact_breakout: '[x](artifact:abc" onmouseover="alert(1))',
  artifact_html: "[x](artifact:<img src=x onerror=alert(1)>)",
  img_markdown: "![x](javascript:alert(1))",
  img_markdown_http: "![x](https://evil.example/pixel.png)",
  autolink: "<javascript:alert(1)>",
  reference_link: "[x][r]\n\n[r]: javascript:alert(1)",
  attr_breakout_in_title: '[x](https://a.example "onmouseover=alert(1)")',
  attr_breakout_url: '[x](https://a.example/"onmouseover="alert(1))',
  code_span: "`<img src=x onerror=alert(1)>`",
  fenced_code: "```html\n<script>alert(1)</script>\n```",
  heading: "# <img src=x onerror=alert(1)>",
  table_cell: "| a |\n|---|\n| <img src=x onerror=alert(1)> |",
  table_link_cell: "| a |\n|---|\n| [x](javascript:alert(1)) |",
  bold_html: "**<b onmouseover=alert(1)>x</b>**",
  nested_emphasis: "***[x](javascript:alert(1))***",
  html_comment: "<!-- --><script>alert(1)</script>",
  style_tag: "<style>*{background:url(javascript:alert(1))}</style>",
  meta_refresh: '<meta http-equiv="refresh" content="0;url=javascript:alert(1)">',
  base_tag: '<base href="https://evil.example/">',
  form: '<form action="https://evil.example"><input name=p></form>',
  unicode_scheme: "[x](javаscript:alert(1))",
  zero_width_scheme: "[x](java​script:alert(1))",
  rtl_override: "[‮gpj.exe](https://evil.example)",
  long_input: "[".repeat(50000),
  deep_nesting: "*".repeat(20000) + "x" + "*".repeat(20000),
  dataset_proto: "`__proto__` `constructor` `hasOwnProperty`",
  step_proto: "`__proto__`",
};

function violations(root) {
  const out = [];
  root.walk((n) => {
    if (!SAFE_TAGS.has(n.tag)) out.push(`tag <${n.tag}>`);
    for (const [k, v] of Object.entries(n.attrs)) {
      if (/^on/i.test(k)) out.push(`attribute ${k}`);
      if (["style", "srcdoc"].includes(k.toLowerCase())) out.push(`attribute ${k}`);
    }
    for (const k of URL_ATTRS) {
      const v = n[k] ?? n.attrs[k];
      if (typeof v === "string" && v !== "" && !/^(https?:\/\/|mailto:|#)/i.test(v)) out.push(`${k}=${v.slice(0, 40)}`);
      // quotes or angle brackets inside an http(s) URL are inert: it is set as a DOM property, never parsed as markup
    }
    if (n.tag === "a" && typeof n.href === "string" && /^https?:/i.test(n.href) && n.rel !== "noopener noreferrer") out.push("external link without rel");
    for (const k of Object.keys(n)) if (/^on/i.test(k) && typeof n[k] === "function") out.push(`handler property ${k}`);
  });
  return out;
}

const results = {};
for (const [id, md] of Object.entries(PAYLOADS)) {
  try {
    const root = markdownToDOM(doc, md, { evidence: true, stepArtifacts: { s1: "art-" + "a".repeat(12) } });
    const seen = violations(root);
    const dump = inspect(root);
    // the payload text itself must be shown as text, so it is allowed to be present in text nodes
    results[id] = seen;
    if (!(root instanceof El)) results[id].push("root is not an element");
    void dump;
  } catch (e) {
    results[id] = [`threw ${e?.constructor?.name}: ${String(e?.message).slice(0, 80)}`];
  }
}

const urls = {};
for (const u of ["javascript:alert(1)", " JAVASCRIPT:1", "java\tscript:1", "data:text/html,x", "vbscript:1", "//evil",
  "https://ok.example/a?b=1", "http://ok.example", "mailto:a@b.c", "artifact:art-1", "#top", "/relative", "", "\u0000javascript:1"]) {
  urls[u] = safeUrl(u);
}
const redacted = redact({ api_key: "sk-ABCDEFGHIJKLMNOPQRSTUV12", note: "ok", nested: [{ password: "x" }] });
const md = parseMarkdown("<script>x</script>\n\n[a](javascript:1)");
console.log(JSON.stringify({ results, urls, redacted, blocks: md.length }));
