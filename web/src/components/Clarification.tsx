import { useEffect, useRef, useState, type FormEvent } from "react";
import { composeAnswer, type Pick, type Question } from "../lib/events";
import { Icon } from "./Icon";

// The run is paused on a question: pick an option or answer in your own words.
export function Clarification({ questions, answering, error: serverError, onAnswer }: {
  questions: Question[];
  answering: boolean;
  error: string;
  onAnswer: (answer: string) => void;
}) {
  const [picks, setPicks] = useState<Record<string, Pick>>(() => Object.fromEntries(questions.map((q) => [q.id, { option: q.default ?? null, text: "" }])));
  const [localError, setLocalError] = useState("");
  const form = useRef<HTMLFormElement>(null);
  useEffect(() => {
    form.current?.querySelector("input")?.focus({ preventScroll: true });
    form.current?.scrollIntoView?.({ block: "nearest" });
  }, []);

  const submit = (e: FormEvent): void => {
    e.preventDefault();
    const answer = composeAnswer(questions, picks);
    if (!answer.trim()) { setLocalError("Choose an option or write an answer."); return; }
    setLocalError("");
    onAnswer(answer);
  };
  const set = (id: string, patch: Pick): void => setPicks((p) => ({ ...p, [id]: { ...p[id], ...patch } }));
  const error = localError || serverError;

  return (
    <form ref={form} className="card clar" aria-labelledby="clar-h" noValidate onSubmit={submit}>
      <div className="clar__head">
        <span className="clar__ic"><Icon name="help" size={18} /></span>
        <div>
          <h2 id="clar-h">The run needs one answer</h2>
          <p className="muted">It is paused until you reply. Pick the closest option or write your own.</p>
        </div>
      </div>
      {questions.map((qn) => {
        const cur = picks[qn.id] ?? { option: qn.default ?? null, text: "" };
        const name = `q-${qn.id}`;
        const opts = qn.options ?? [];
        return (
          <fieldset className="clar__q" key={qn.id}>
            <legend>{qn.text}</legend>
            {opts.length ? (
              <div className="opts">
                {opts.map((o) => (
                  <label className="opt" key={o.id}>
                    <input type="radio" name={name} value={o.id} checked={cur.option === o.id && !cur.text} onChange={() => set(qn.id, { option: o.id, text: "" })} />
                    <span className="opt__ui" aria-hidden="true" />
                    <span className="opt__text">{o.label}{o.id === qn.default ? <em className="opt__tag">Suggested</em> : null}</span>
                  </label>
                ))}
              </div>
            ) : null}
            <input type="text" className="field" placeholder="Or answer in your own words" aria-label={`Your own answer to: ${qn.text}`} maxLength={500} value={cur.text ?? ""} onChange={(e) => set(qn.id, { text: e.target.value })} />
          </fieldset>
        );
      })}
      {error ? <p className="form-error" role="alert">{error}</p> : null}
      <div className="btn-row">
        <button type="submit" className="btn btn--primary" disabled={answering} aria-busy={answering ? "true" : undefined}>
          <span>{answering ? "Sending…" : "Send answer"}</span><Icon name="check" size={16} />
        </button>
      </div>
    </form>
  );
}
