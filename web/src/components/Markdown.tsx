// Report markdown -> React elements. The source text is data: the parser (lib/markdown.ts) yields an
// AST, and only text nodes and a fixed set of elements come out. There is no HTML passthrough, and
// every link target is filtered through `safeHref` (http/https and #/ routes).
import { Fragment, type ReactNode } from "react";
import { ART_ID, citationsOf, numbersOf, splitSentences, type Figure } from "../lib/evidence";
import { parseMarkdown, type Block, type Inline } from "../lib/markdown";
import { isExternal, safeHref } from "../lib/urls";
import { SqlBlock } from "./ui";

export interface ClaimInfo {
  index: number;
  ids: string[];
  figures: Figure[];
}

export interface MarkdownProps {
  markdown: string;
  // With `evidence`, each sentence that cites an artifact becomes a clickable claim.
  evidence?: boolean;
  stepArtifacts?: Record<string, string>;
  activeClaim?: number | null;
  onArtifact?: (artifactId: string) => void;
  onClaim?: (claim: ClaimInfo, preferred: string | null) => void;
}

interface Ctx {
  evidence: boolean;
  steps: Record<string, string>;
  active: number | null;
  onArtifact?: (id: string) => void;
  onClaim?: (claim: ClaimInfo, preferred: string | null) => void;
  counter: { n: number };
}

function ArtifactRef({ id, label, title, claim, ctx }: { id: string; label: ReactNode; title?: string; claim: ClaimInfo | null; ctx: Ctx }) {
  return (
    <button
      type="button"
      className="artifact-ref"
      data-artifact={id}
      title={title}
      onClick={(e) => {
        if (claim) { e.stopPropagation(); ctx.onClaim?.(claim, id); } else ctx.onArtifact?.(id);
      }}
    >
      {label}
    </button>
  );
}

function renderInline(nodes: Inline[], ctx: Ctx, claim: ClaimInfo | null, keyPrefix = ""): ReactNode[] {
  return nodes.map((n, i): ReactNode => {
    const key = `${keyPrefix}${i}`;
    if (n.t === "text") return n.v;
    if (n.t === "code") {
      // Real reports name artifacts as `art-<hex>` in code spans: make them open the preview.
      // With `stepArtifacts`, a plan step id (`s1`) links to the artifact that step produced.
      const aid = ART_ID.test(n.v) ? n.v : Object.hasOwn(ctx.steps, n.v) ? ctx.steps[n.v] : null;
      if (!aid) return <code key={key}>{n.v}</code>;
      return <ArtifactRef key={key} id={aid} label={n.v} title={aid !== n.v ? `Result ${aid}` : undefined} claim={claim} ctx={ctx} />;
    }
    if (n.t === "strong") return <strong key={key}>{renderInline(n.c, ctx, claim, `${key}.`)}</strong>;
    if (n.t === "em") return <em key={key}>{renderInline(n.c, ctx, claim, `${key}.`)}</em>;
    // link
    if (n.href.startsWith("artifact:")) {
      return <ArtifactRef key={key} id={n.href.slice(9)} label={renderInline(n.c, ctx, claim, `${key}.`)} claim={claim} ctx={ctx} />;
    }
    const href = safeHref(n.href);
    if (!href) return <em key={key}>{renderInline(n.c, ctx, claim, `${key}.`)}</em>;
    return (
      <a key={key} href={href} rel="noopener noreferrer" target={isExternal(href) ? "_blank" : undefined}>
        {renderInline(n.c, ctx, claim, `${key}.`)}
      </a>
    );
  });
}

// Paragraph / list item content. With `evidence`, each sentence that cites an artifact is wrapped in
// a claim span so the console can open the cited preview and highlight the rows that hold the
// sentence's figures.
function renderBlockInline(nodes: Inline[], ctx: Ctx): ReactNode {
  if (!ctx.evidence) return renderInline(nodes, ctx, null);
  const segs = splitSentences(nodes);
  return (
    <>
      {segs.map((seg, i) => {
        const ids = citationsOf(seg, ctx.steps);
        const last = i < segs.length - 1;
        if (!ids.length) return <Fragment key={i}>{renderInline(seg, ctx, null, `${i}:`)}{last ? " " : null}</Fragment>;
        const claim: ClaimInfo = { index: ctx.counter.n++, ids, figures: numbersOf(seg) };
        return (
          <Fragment key={i}>
            <span
              className={`claim${ctx.active === claim.index ? " is-active" : ""}`}
              data-claim={claim.index}
              data-artifacts={ids.join(" ")}
              data-figures={JSON.stringify(claim.figures)}
              title="Show the evidence for this statement"
              onClick={() => ctx.onClaim?.(claim, null)}
            >
              {renderInline(seg, ctx, claim, `${i}:`)}
            </span>
            {last ? " " : null}
          </Fragment>
        );
      })}
    </>
  );
}

function renderBlock(b: Block, i: number, ctx: Ctx): ReactNode {
  switch (b.t) {
    case "h": {
      const Tag = `h${Math.min(b.n + 1, 5)}` as "h2" | "h3" | "h4" | "h5";
      return <Tag key={i}>{renderInline(b.c, ctx, null)}</Tag>;
    }
    case "p":
      return <p key={i}>{renderBlockInline(b.c, ctx)}</p>;
    case "hr":
      return <hr key={i} />;
    case "quote":
      return <blockquote key={i}>{renderInline(b.c, ctx, null)}</blockquote>;
    case "list": {
      const items = b.items.map((it, k) => <li key={k}>{renderBlockInline(it, ctx)}</li>);
      return b.ordered ? <ol key={i}>{items}</ol> : <ul key={i}>{items}</ul>;
    }
    case "code":
      return <SqlBlock key={i} sql={b.v} label={(b.lang || "code").toUpperCase()} />;
    case "table":
      return (
        <div className="table-wrap" key={i}>
          <table>
            <thead>
              <tr>{b.head.map((c, k) => <th key={k} scope="col" data-align={b.align[k] || "left"}>{renderInline(c, ctx, null)}</th>)}</tr>
            </thead>
            <tbody>
              {b.rows.map((r, ri) => (
                <tr key={ri}>{r.map((c, k) => <td key={k} data-align={b.align[k] || "left"}>{renderInline(c, ctx, null)}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </div>
      );
  }
}

export function Markdown({ markdown, evidence = false, stepArtifacts = {}, activeClaim = null, onArtifact, onClaim }: MarkdownProps) {
  const ctx: Ctx = { evidence, steps: stepArtifacts, active: activeClaim, onArtifact, onClaim, counter: { n: 0 } };
  return <div className="md">{parseMarkdown(markdown).map((b, i) => renderBlock(b, i, ctx))}</div>;
}
