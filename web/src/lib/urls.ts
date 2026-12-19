// Every `href` the console renders goes through here. Allowed: http(s) URLs and `#/` hash routes.
// Anything else (javascript:, data:, vbscript:, file:, mailto:, protocol-relative, relative paths,
// odd characters) yields null and the caller renders plain text instead of a link.

const PLAIN = "[^\\s<>\"'`\\\\\\u0000-\\u001f\\u007f]";
const EXTERNAL = new RegExp(`^https?://${PLAIN}+$`, "i");
const HASH_ROUTE = new RegExp(`^#/${PLAIN}*$`);

export function safeHref(value: unknown): string | null {
  if (typeof value !== "string") return null;
  const t = value.trim();
  if (HASH_ROUTE.test(t) || EXTERNAL.test(t)) return t;
  return null;
}

export const isExternal = (href: string): boolean => /^https?:/i.test(href);

// The run's Langfuse trace link: http(s) only, else null.
export function traceHref(value: unknown): string | null {
  const href = safeHref(value);
  return href && isExternal(href) ? href : null;
}

export const runHref = (runId: string): string => `#/run/${encodeURIComponent(runId)}`;
export const memoryHref = (id: string): string => `#/memory/${encodeURIComponent(id)}`;
