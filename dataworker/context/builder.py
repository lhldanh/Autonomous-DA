"""ContextBuilder: assemble named sections into chat messages under a hard token budget.

Algorithm (fully deterministic, no randomness, no clocks):

1. Empty optional sections are skipped; an empty mandatory section is a programming error.
2. Each section is brought under its own ``max_tokens`` with its degradation strategy. A section
   that cannot get under its max is dropped (optional) or raises ``ContextOverflow`` (mandatory).
3. While the real total (rendered messages + per-message overhead) exceeds the budget, take the
   section with the lowest priority (ties: the one declared later) and make it smaller, never
   below its ``min_tokens``. If it cannot shrink and is optional it is dropped. Mandatory
   sections are never dropped: when nothing is left to give, ``ContextOverflow`` is raised.

Sections keep the order they were passed in; consecutive sections with the same role share one
message. Everything that was shrunk or dropped is listed in the ``ContextReport``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from dataworker.context.sections import Item, Section, Strategy
from dataworker.context.tokens import DEFAULT_COUNTER, TokenCounter

SEPARATOR = "\n\n"
DEFAULT_MESSAGE_OVERHEAD = 4
_MAX_EVENT_ACTIONS = 20


class ContextOverflow(Exception):
    """The mandatory content cannot fit the budget even with every section at its floor."""

    def __init__(self, message: str, *, budget: int, tokens: dict[str, int]) -> None:
        super().__init__(message)
        self.budget = budget
        self.tokens = tokens


@dataclass(frozen=True)
class Action:
    kind: str  # elide_middle | shrink_item | drop_item | drop_section
    detail: str
    tokens_before: int
    tokens_after: int
    reason: str  # section_max | total_budget


@dataclass(frozen=True)
class SectionReport:
    name: str
    role: str
    priority: int
    mandatory: bool
    tokens: int  # after the build (0 when dropped)
    original_tokens: int
    max_tokens: int | None
    status: str  # kept | compacted | dropped
    actions: tuple[Action, ...] = ()


@dataclass(frozen=True)
class ContextReport:
    budget: int
    total_tokens: int
    framing_tokens: int  # total minus the sum of the section tokens (separators, message overhead)
    sections: tuple[SectionReport, ...]

    @property
    def dropped(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.sections if s.status == "dropped")

    @property
    def compacted(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.sections if s.status == "compacted")

    def tokens_by_section(self) -> dict[str, int]:
        return {s.name: s.tokens for s in self.sections}

    def to_event(self) -> dict[str, Any]:
        """JSON-safe payload for a ``context.built`` event (actions capped per section)."""
        return {
            "type": "context.built",
            "budget": self.budget,
            "total_tokens": self.total_tokens,
            "framing_tokens": self.framing_tokens,
            "dropped": list(self.dropped),
            "compacted": list(self.compacted),
            "sections": [
                {
                    "name": s.name,
                    "tokens": s.tokens,
                    "original_tokens": s.original_tokens,
                    "max_tokens": s.max_tokens,
                    "status": s.status,
                    "actions": [
                        {
                            "kind": a.kind,
                            "detail": a.detail,
                            "reason": a.reason,
                            "saved": a.tokens_before - a.tokens_after,
                        }
                        for a in s.actions[:_MAX_EVENT_ACTIONS]
                    ],
                    "actions_total": len(s.actions),
                }
                for s in self.sections
            ],
        }


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class BuiltContext:
    messages: tuple[Message, ...]
    report: ContextReport
    agent: str | None = None  # set by `build_isolated`
    excluded: tuple[str, ...] = ()  # sections removed because the agent may not see them

    def as_chat_messages(self) -> list[dict[str, str]]:
        """``[{"role", "content"}, ...]``, the shape ``text2sql.prompts.build_messages`` returns."""
        return [{"role": m.role, "content": m.content} for m in self.messages]

    def as_langchain_messages(self) -> list[Any]:
        from langchain_core.messages import HumanMessage, SystemMessage

        return [
            SystemMessage(m.content) if m.role == "system" else HumanMessage(m.content)
            for m in self.messages
        ]


@dataclass
class _State:
    section: Section
    counter: TokenCounter
    level: list[int] = field(default_factory=list)
    dropped: list[bool] = field(default_factory=list)
    elided_k: int | None = None
    dead: bool = False
    actions: list[Action] = field(default_factory=list)
    original_tokens: int = 0

    def __post_init__(self) -> None:
        n = len(self.section.items)
        self.level = [0] * n
        self.dropped = [False] * n
        self.original_tokens = self.tokens()

    @property
    def name(self) -> str:
        return self.section.name

    @property
    def limit(self) -> int | None:
        return self.section.max_tokens

    # rendering -------------------------------------------------------------------------
    def body(self) -> str:
        s = self.section
        if s.items:
            lines = [
                it.variants[self.level[i]] for i, it in enumerate(s.items) if not self.dropped[i]
            ]
            if s.preamble:
                lines.insert(0, s.preamble)
            omitted = sum(self.dropped)
            if omitted:
                note = f"[{omitted} {s.omitted_noun} omitted]"
                if s.strategy is Strategy.SHRINK_LOWEST_SCORE_FIRST:
                    lines.append(note)
                else:
                    lines.insert(1 if s.preamble else 0, note)
            return "\n".join(lines)
        return self._text_body(self.elided_k)

    def _text_body(self, k: int | None) -> str:
        text = self.section.text.strip()
        if k is None or k >= len(text):
            return text
        head, tail = (k + 1) // 2, k // 2
        marker = f"\n[... {len(text) - k} chars elided ...]\n"
        return text[:head] + marker + (text[len(text) - tail :] if tail else "")

    def render(self, k: int | None = -1) -> str:
        body = self._text_body(k) if k != -1 else self.body()
        title = self.section.title
        if self.section.tag:
            body = f"<{self.section.tag}>\n{body}\n</{self.section.tag}>"
        return f"## {title}\n{body}" if title else body

    def tokens(self) -> int:
        return 0 if self.dead else self.counter.count(self.render())

    # degradation -----------------------------------------------------------------------
    def can_shrink(self) -> bool:
        s = self.section
        if self.dead or s.strategy is Strategy.NONE:
            return False
        if s.strategy is Strategy.ELIDE_MIDDLE:
            return self.elided_k != 0 and len(s.text.strip()) > 0
        return True

    def degrade(self, target: int, floor: int, reason: str) -> bool:
        """Shrink toward ``target`` tokens not below ``floor``; True if changed."""
        if not self.can_shrink():
            return False
        if self.section.strategy is Strategy.ELIDE_MIDDLE:
            return self._elide(max(target, floor), reason)
        progressed = False
        while self.tokens() > target and self._step(floor, reason):
            progressed = True
        return progressed

    def _elide(self, target: int, reason: str) -> bool:
        text = self.section.text.strip()
        before = self.tokens()
        if before <= target:
            return False
        lo, hi = 0, len(text) - 1  # largest k with tokens(k) <= target
        if self.counter.count(self.render(0)) > target:
            best = 0
        else:
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self.counter.count(self.render(mid)) <= target:
                    lo = mid
                else:
                    hi = mid - 1
            best = lo
        while best > 0 and self.counter.count(self.render(best)) > target:
            best -= 1  # the counter was not monotone around the boundary
        if self.counter.count(self.render(best)) >= before:
            return False
        self.elided_k = best
        after = self.tokens()
        self.actions.append(
            Action("elide_middle", f"kept {best} of {len(text)} chars", before, after, reason)
        )
        return True

    def _order(self) -> list[int]:
        idx = range(len(self.section.items))
        if self.section.strategy is Strategy.SHRINK_LOWEST_SCORE_FIRST:
            return sorted(idx, key=lambda i: (self.section.items[i].score, -i))
        return list(idx)

    def _step(self, floor: int, reason: str) -> bool:
        s = self.section
        alive = [i for i in self._order() if not self.dropped[i]]
        if not alive:
            return False
        # Level by level: every item gets the next smaller variant (in preference order) before
        # any item goes to a smaller one still; only when all are at their smallest, drop one.
        shrinkable = [i for i in alive if self.level[i] < len(s.items[i].variants) - 1]
        before = self.tokens()
        if shrinkable:
            i = min(shrinkable, key=lambda j: (self.level[j], alive.index(j)))
            item: Item = s.items[i]
            label = item.key or str(i)
            self.level[i] += 1
            after = self.tokens()
            if floor and after < floor:
                self.level[i] -= 1
                return False
            self.actions.append(
                Action(
                    "shrink_item", f"item {label} -> variant {self.level[i]}", before, after, reason
                )
            )
            return True
        i = alive[0]
        label = s.items[i].key or str(i)
        if len(alive) <= max(s.min_items, 1):  # the last item goes with its whole section
            return False
        self.dropped[i] = True
        after = self.tokens()
        if floor and after < floor:
            self.dropped[i] = False
            return False
        self.actions.append(Action("drop_item", f"item {label}", before, after, reason))
        return True

    def drop_section(self, reason: str) -> None:
        before = self.tokens()
        self.dead = True
        self.actions.append(Action("drop_section", self.name, before, 0, reason))

    def to_report(self) -> SectionReport:
        s = self.section
        tokens = self.tokens()
        status = "dropped" if self.dead else ("compacted" if self.actions else "kept")
        return SectionReport(
            name=s.name,
            role=s.role,
            priority=s.priority,
            mandatory=s.mandatory,
            tokens=tokens,
            original_tokens=self.original_tokens,
            max_tokens=s.max_tokens,
            status=status,
            actions=tuple(self.actions),
        )


class ContextBuilder:
    def __init__(
        self,
        total_budget: int,
        *,
        counter: TokenCounter = DEFAULT_COUNTER,
        message_overhead: int = DEFAULT_MESSAGE_OVERHEAD,
    ) -> None:
        if total_budget <= 0:
            raise ValueError("total_budget must be positive")
        if message_overhead < 0:
            raise ValueError("message_overhead must be >= 0")
        self.total_budget = total_budget
        self.counter = counter
        self.message_overhead = message_overhead

    # ------------------------------------------------------------------------------------
    def build(self, sections: list[Section] | tuple[Section, ...]) -> BuiltContext:
        names = [s.name for s in sections]
        if len(set(names)) != len(names):
            raise ValueError("duplicate section names")
        states: list[_State] = []
        for sec in sections:
            if sec.is_empty:
                if sec.mandatory:
                    raise ValueError(f"mandatory section {sec.name!r} is empty")
                continue
            states.append(_State(sec, self.counter))
        skipped = [s for s in sections if s.is_empty]

        self._enforce_section_max(states)
        self._enforce_total(states)

        messages = self._messages(states)
        total = self._total(messages)
        reports = tuple(st.to_report() for st in states)
        reports = self._with_skipped(sections, reports, skipped)
        framing = total - sum(r.tokens for r in reports)
        report = ContextReport(self.total_budget, total, framing, reports)
        return BuiltContext(tuple(messages), report)

    # ------------------------------------------------------------------------------------
    def _enforce_section_max(self, states: list[_State]) -> None:
        for st in states:
            cap = st.limit
            if cap is None or st.tokens() <= cap:
                continue
            st.degrade(cap, 0, "section_max")
            if st.tokens() <= cap:
                continue
            if st.section.mandatory:
                raise ContextOverflow(
                    f"mandatory section {st.name!r} needs {st.tokens()} tokens but its max is "
                    f"{cap} and strategy {st.section.strategy.value!r} cannot shrink it further",
                    budget=self.total_budget,
                    tokens=self._breakdown(states),
                )
            st.drop_section("section_max")

    def _enforce_total(self, states: list[_State]) -> None:
        guard = 0
        while True:
            total = self._total(self._messages(states))
            if total <= self.total_budget:
                return
            guard += 1
            if guard > 100_000:  # pragma: no cover - every action strictly shrinks the state
                raise RuntimeError("context fitting did not converge")
            excess = total - self.total_budget
            live = [st for st in states if not st.dead]
            order = sorted(live, key=lambda st: (st.section.priority, -states.index(st)))
            for st in order:
                if st.degrade(st.tokens() - excess, st.section.min_tokens, "total_budget"):
                    break
                if not st.section.mandatory:
                    st.drop_section("total_budget")
                    break
            else:
                raise self._overflow(states, total)

    def _overflow(self, states: list[_State], total: int) -> ContextOverflow:
        parts = self._breakdown(states)
        listing = ", ".join(f"{k}={v}" for k, v in parts.items())
        return ContextOverflow(
            f"context needs {total} tokens but the budget is {self.total_budget} after shrinking "
            f"every section to its floor and dropping all optional ones ({listing}); raise the "
            "budget, shorten the mandatory sections or lower their min_tokens",
            budget=self.total_budget,
            tokens=parts,
        )

    @staticmethod
    def _breakdown(states: list[_State]) -> dict[str, int]:
        return {st.name: st.tokens() for st in states if not st.dead}

    def _messages(self, states: list[_State]) -> list[Message]:
        out: list[Message] = []
        for st in states:
            if st.dead:
                continue
            text = st.render()
            sep = SEPARATOR if st.section.separator is None else st.section.separator
            if out and out[-1].role == st.section.role:
                out[-1] = Message(st.section.role, out[-1].content + sep + text)
            else:
                out.append(Message(st.section.role, text))
        return out

    def _total(self, messages: list[Message]) -> int:
        return sum(self.counter.count(m.content) + self.message_overhead for m in messages)

    @staticmethod
    def _with_skipped(
        sections: list[Section] | tuple[Section, ...],
        reports: tuple[SectionReport, ...],
        skipped: list[Section],
    ) -> tuple[SectionReport, ...]:
        if not skipped:
            return reports
        by_name = {r.name: r for r in reports}
        empty = {s.name for s in skipped}
        out: list[SectionReport] = []
        for sec in sections:
            if sec.name in empty:
                out.append(
                    SectionReport(
                        sec.name,
                        sec.role,
                        sec.priority,
                        sec.mandatory,
                        0,
                        0,
                        sec.max_tokens,
                        "empty",
                    )
                )
            else:
                out.append(by_name[sec.name])
        return tuple(out)
