"""Phase 5: what a brain is. A brain is a set of explicit rules plus its limits.

A rule reads the situation (what the estate knows) and proposes actions: each is an order
the estate already understands (irrigate, pick, spray, hive work, service ...), with the
evidence behind it, how urgent it is, and what it uses up (water, pickers, a field gang).

A brain's authority is a policy, one per brain, set by you: off (the estate's own baseline
manager does the job), advise (proposals go to the Inbox) or act (proposals inside the
brain's limits go ahead as orders; anything outside them still comes to you).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

LEVELS = ("off", "advise", "act")
URGENCY = ("urgent", "act", "watch")  # most urgent first


@dataclass
class Proposal:
    brain: str
    rule: str
    title: str  # one line a person reads: "Irrigate B7 with 25 mm tomorrow"
    evidence: str  # why: the numbers and dates it rests on
    urgency: str  # urgent / act / watch
    params: dict  # the order: {"action": "irrigate", "block": "B7", "mm": 25}
    start: datetime  # when the job is for
    key: str  # what it's about, to drop repeats: "irrigate:B7"
    uses: dict = field(default_factory=dict)  # shared things it needs: {"water_m3": 1800}
    detail: dict = field(default_factory=dict)  # the numbers behind it
    outside_limits: str | None = None  # set from the brain's limits: why it needs a person
    conflict: str | None = None  # set by the orchestrator: why it couldn't go ahead

    @property
    def rank(self) -> int:
        return URGENCY.index(self.urgency) if self.urgency in URGENCY else len(URGENCY)


@dataclass
class Rule:
    name: str
    about: str  # what it does, in a sentence
    fn: Callable  # (situation) -> list[Proposal]


class Brain:
    """Subclasses set name/title/about, register rules with @rule, and may override limits."""

    name = "brain"
    title = "A brain"
    about = ""

    def __init__(self) -> None:
        # every rule of the class and its parents (a learned version overrides some rules and
        # keeps the rest), in the parents' order, a subclass's version replacing its parent's
        found: dict = {}
        for cls in reversed(type(self).__mro__):
            for name, f in cls.__dict__.items():
                if callable(f) and getattr(f, "_is_rule", False):
                    found[name] = f
        self.rules = [
            Rule(f.__name__, (f.__doc__ or "").strip().split("\n")[0], f.__get__(self))
            for f in found.values()
        ]
        self.errors: list[str] = []

    def propose(self, sit) -> list[Proposal]:
        out, self.errors = [], []
        for r in self.rules:
            try:
                for p in r.fn(sit) or []:
                    p.brain, p.rule = self.name, r.name
                    p.outside_limits = self.limits(sit, p)
                    out.append(p)
            except Exception as e:  # (one broken rule mustn't silence the brain)
                self.errors.append(f"{r.name}: {type(e).__name__}: {e}")
        return out

    def limits(self, sit, p: Proposal) -> str | None:
        """Why this proposal needs a person even when the brain may act (None = fine)."""
        return None

    def needs(self, sit) -> list[tuple[str, str]]:
        """The twin's estimates (entity, attribute) its rules can't do without."""
        return []

    def not_ready(self, sit) -> str | None:
        """Why it can't take over yet (None: ready) -- the estimates it needs aren't there."""
        need = self.needs(sit)
        missing = [(e, a) for e, a in need if sit.estimate(e, a) is None]
        if not missing:
            return None
        e, a = missing[0]
        return (
            f"the twin has no estimate yet for {len(missing)} of {len(need)} things it needs"
            f" (e.g. {e} {a})"
        )


def rule(fn):
    """Mark a brain method as one of its rules."""
    fn._is_rule = True
    return fn
