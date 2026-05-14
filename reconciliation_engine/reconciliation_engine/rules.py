"""Composable rules engine for scoring candidate matches.

A :class:`Rule` examines a pair of transactions and produces a
:class:`RuleResult`: a boolean ``passed?``, a contribution to the
match's score, and a human-readable reason. The :class:`RuleSet` aggregates
several rules with weights; its output drives both the confidence number
and the audit trail.

Rules compose with ``&`` (AND) and ``|`` (OR) so callers can express
business logic concisely::

    high_confidence = ExactAmount() & DateWithinDays(0) & ReferenceMatch()
    medium = AmountWithinTolerance(Decimal("0.05")) & DateWithinDays(3)
    accept = high_confidence | medium

This module is intentionally decoupled from the matcher — the matcher
consumes rules but doesn't define them. That keeps rules testable in
isolation and gives users a clean extension point for custom logic.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from decimal import Decimal
from difflib import SequenceMatcher
from typing import Iterable

from .models import Transaction
from .validators import normalize_description


@dataclass(frozen=True)
class RuleResult:
    """Outcome of evaluating a single Rule against a pair of transactions.

    A rule can pass with a partial score (e.g. 'amounts within $0.01' passes
    but contributes less than 'amounts exactly equal'). The contribution
    feeds the final confidence; the reason feeds the audit trail.
    """

    passed: bool
    score: float           # 0.0–1.0 fraction of this rule's weight earned
    reason: str


class Rule(abc.ABC):
    """Base class for matching rules.

    Subclass and implement :meth:`evaluate`. The ``weight`` is the rule's
    maximum contribution to a match's confidence — a rule with weight 0.4
    that fully passes (score=1.0) adds 0.4 to the aggregate.

    Rules compose with ``&`` (all must pass) and ``|`` (any must pass).
    """

    name: str = "rule"
    weight: float = 1.0

    @abc.abstractmethod
    def evaluate(self, a: Transaction, b: Transaction) -> RuleResult: ...

    # ── composition ────────────────────────────────────────────────────
    def __and__(self, other: "Rule") -> "AllOf":
        # Flatten nested ANDs so AllOf(AllOf(a, b), c) → AllOf(a, b, c).
        left = self.rules if isinstance(self, AllOf) else [self]
        right = other.rules if isinstance(other, AllOf) else [other]
        return AllOf(*left, *right)

    def __or__(self, other: "Rule") -> "AnyOf":
        left = self.rules if isinstance(self, AnyOf) else [self]
        right = other.rules if isinstance(other, AnyOf) else [other]
        return AnyOf(*left, *right)


# ──────────────────────────────────────────────────────────────────────────
# Composite rules
# ──────────────────────────────────────────────────────────────────────────

class AllOf(Rule):
    """AND: every sub-rule must pass. Score is the weighted average of
    component scores. Weight is the sum of component weights.
    """

    def __init__(self, *rules: Rule) -> None:
        if not rules:
            raise ValueError("AllOf needs at least one rule")
        self.rules = list(rules)
        self.weight = sum(r.weight for r in rules)
        self.name = "AND(" + ",".join(r.name for r in rules) + ")"

    def evaluate(self, a: Transaction, b: Transaction) -> RuleResult:
        results = [r.evaluate(a, b) for r in self.rules]
        passed = all(r.passed for r in results)
        total_w = sum(r.weight for r in self.rules) or 1.0
        score = sum(res.score * r.weight for res, r in zip(results, self.rules)) / total_w
        reason = " AND ".join(r.reason for r in results)
        return RuleResult(passed=passed, score=score if passed else 0.0, reason=reason)


class AnyOf(Rule):
    """OR: at least one sub-rule must pass. Score is the *maximum* of the
    components that passed. Weight is the max of component weights.
    """

    def __init__(self, *rules: Rule) -> None:
        if not rules:
            raise ValueError("AnyOf needs at least one rule")
        self.rules = list(rules)
        self.weight = max(r.weight for r in rules)
        self.name = "OR(" + ",".join(r.name for r in rules) + ")"

    def evaluate(self, a: Transaction, b: Transaction) -> RuleResult:
        results = [r.evaluate(a, b) for r in self.rules]
        passing = [r for r in results if r.passed]
        if not passing:
            reason = " OR ".join(r.reason for r in results)
            return RuleResult(passed=False, score=0.0, reason=reason)
        best = max(passing, key=lambda r: r.score)
        return RuleResult(passed=True, score=best.score, reason=best.reason)


# ──────────────────────────────────────────────────────────────────────────
# Concrete rules
# ──────────────────────────────────────────────────────────────────────────

class ExactAmount(Rule):
    """Amounts must be exactly equal (Decimal-safe). Full score on pass.

    This is the strongest amount rule — use it in your high-confidence path.
    """

    name = "exact_amount"

    def __init__(self, weight: float = 1.0) -> None:
        self.weight = weight

    def evaluate(self, a: Transaction, b: Transaction) -> RuleResult:
        if a.amount == b.amount:
            return RuleResult(True, 1.0, f"amounts exactly equal ({a.amount})")
        return RuleResult(False, 0.0, f"amounts differ ({a.amount} vs {b.amount})")


class AmountWithinTolerance(Rule):
    """Amounts within an absolute tolerance.

    Score decays linearly from 1.0 (zero difference) to 0.0 (at tolerance).
    Useful for rounding differences ('bank shows 100.00, GL shows 100').
    """

    name = "amount_tolerance"

    def __init__(self, tolerance: Decimal, weight: float = 1.0) -> None:
        if tolerance < 0:
            raise ValueError("tolerance must be non-negative")
        self.tolerance = tolerance
        self.weight = weight

    def evaluate(self, a: Transaction, b: Transaction) -> RuleResult:
        diff = abs(a.amount - b.amount)
        if diff > self.tolerance:
            return RuleResult(
                False, 0.0,
                f"amount diff {diff} exceeds tolerance {self.tolerance}",
            )
        if self.tolerance == 0:
            score = 1.0
        else:
            score = float(1 - (diff / self.tolerance))
        return RuleResult(
            True, score,
            f"amount diff {diff} within tolerance {self.tolerance}",
        )


class DateWithinDays(Rule):
    """Dates within ``max_days`` of each other.

    Score decays linearly from 1.0 (same day) to 0.0 (at the boundary).
    Use ``max_days=0`` for same-day-only.
    """

    name = "date_window"

    def __init__(self, max_days: int, weight: float = 1.0) -> None:
        if max_days < 0:
            raise ValueError("max_days must be non-negative")
        self.max_days = max_days
        self.weight = weight

    def evaluate(self, a: Transaction, b: Transaction) -> RuleResult:
        delta = abs((a.date.date() - b.date.date()).days)
        if delta > self.max_days:
            return RuleResult(
                False, 0.0,
                f"date diff {delta}d exceeds window {self.max_days}d",
            )
        if self.max_days == 0:
            score = 1.0
        else:
            score = 1.0 - (delta / (self.max_days + 1))
        return RuleResult(
            True, score,
            f"date diff {delta}d within window {self.max_days}d",
        )


class ReferenceMatch(Rule):
    """References match exactly (after case-folding and whitespace strip).

    Returns ``passed=False`` if either side has an empty reference — we
    can't conclude anything from absence. Higher-level logic should treat
    absence-of-ref as a separate signal, not as a non-match.
    """

    name = "reference_match"

    def __init__(self, weight: float = 1.0) -> None:
        self.weight = weight

    def evaluate(self, a: Transaction, b: Transaction) -> RuleResult:
        ra, rb = a.reference.strip().casefold(), b.reference.strip().casefold()
        if not ra or not rb:
            return RuleResult(False, 0.0, "one or both references missing")
        if ra == rb:
            return RuleResult(True, 1.0, f"references equal ({a.reference})")
        return RuleResult(False, 0.0, f"references differ ({a.reference} vs {b.reference})")


class FuzzyDescription(Rule):
    """Vendor/description similarity using normalised text + token overlap.

    Strategy:
      1. Normalise both descriptions (lowercase, strip suffixes, drop noise).
      2. If normalised forms are equal → score 1.0.
      3. Else compute Jaccard overlap of tokens *and* SequenceMatcher ratio.
         Use the max — the two metrics catch different failure modes
         (token reordering vs typos).

    ``min_score`` is the lower bound for passing; below it returns False.
    """

    name = "fuzzy_description"

    def __init__(self, min_score: float = 0.6, weight: float = 1.0) -> None:
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be in [0, 1]")
        self.min_score = min_score
        self.weight = weight

    def evaluate(self, a: Transaction, b: Transaction) -> RuleResult:
        na, nb = normalize_description(a.description), normalize_description(b.description)
        if not na or not nb:
            return RuleResult(False, 0.0, "one or both descriptions empty after normalisation")
        if na == nb:
            return RuleResult(True, 1.0, f"normalised descriptions equal ({na!r})")

        tokens_a, tokens_b = set(na.split()), set(nb.split())
        union = tokens_a | tokens_b
        jaccard = len(tokens_a & tokens_b) / len(union) if union else 0.0
        ratio = SequenceMatcher(None, na, nb).ratio()
        score = max(jaccard, ratio)

        if score < self.min_score:
            return RuleResult(
                False, score,
                f"description similarity {score:.2f} below threshold {self.min_score:.2f}",
            )
        return RuleResult(
            True, score,
            f"description similarity {score:.2f} ({na!r} vs {nb!r})",
        )


# ──────────────────────────────────────────────────────────────────────────
# RuleSet — prioritised collection of rules
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class RuleSet:
    """A prioritised, weighted collection of rules.

    Rules are evaluated in priority order; the aggregate score is the
    weighted average of individual rule scores normalised by total weight.
    The set also collects the human-readable reasons for the audit trail.
    """

    rules: list[Rule] = field(default_factory=list)
    name: str = "default"
    accept_threshold: float = 0.7   # below this, the matcher rejects

    def add(self, rule: Rule, *, priority: int | None = None) -> "RuleSet":
        """Add a rule. Higher ``priority`` evaluates earlier.

        Returns ``self`` for chaining.
        """
        if priority is None:
            self.rules.append(rule)
        else:
            # Mark with a priority attribute and insert before any lower-priority rule.
            object.__setattr__(rule, "_priority", priority)
            idx = len(self.rules)
            for i, r in enumerate(self.rules):
                if getattr(r, "_priority", 0) < priority:
                    idx = i
                    break
            self.rules.insert(idx, rule)
        return self

    def evaluate(self, a: Transaction, b: Transaction) -> tuple[float, list[str], dict[str, float]]:
        """Evaluate every rule against (a, b).

        Returns ``(score, reasons, per_rule_scores)`` where ``score`` is the
        weighted-average across all rules. ``per_rule_scores`` maps rule
        name → its raw score for debugging and tie-breaking.
        """
        total_weight = sum(r.weight for r in self.rules)
        if total_weight == 0:
            return 0.0, [], {}

        weighted_sum = 0.0
        reasons: list[str] = []
        per_rule: dict[str, float] = {}

        for r in self.rules:
            res = r.evaluate(a, b)
            per_rule[r.name] = res.score
            reasons.append(res.reason)
            weighted_sum += res.score * r.weight

        return weighted_sum / total_weight, reasons, per_rule

    def passes(self, a: Transaction, b: Transaction) -> bool:
        """Convenience: True iff aggregate score ≥ ``accept_threshold``."""
        score, _, _ = self.evaluate(a, b)
        return score >= self.accept_threshold

    @classmethod
    def default_strict(cls) -> "RuleSet":
        """A sensible default for exact-match work.

        Insists on exact amount, same-day date, and a reference match.
        """
        rs = cls(name="strict", accept_threshold=0.95)
        rs.add(ExactAmount(weight=1.0))
        rs.add(DateWithinDays(0, weight=1.0))
        rs.add(ReferenceMatch(weight=1.0))
        return rs

    @classmethod
    def default_fuzzy(cls) -> "RuleSet":
        """A sensible default for fuzzy matching.

        Allows penny rounding, a 3-day date window, and falls back to
        description similarity when the reference is missing.
        """
        rs = cls(name="fuzzy", accept_threshold=0.7)
        rs.add(AmountWithinTolerance(Decimal("0.01"), weight=2.0))
        rs.add(DateWithinDays(3, weight=1.0))
        # OR: reference matches, or description is similar enough
        rs.add(ReferenceMatch(weight=1.0) | FuzzyDescription(0.6, weight=1.0))
        return rs


def iter_rules(rule: Rule) -> Iterable[Rule]:
    """Walk a composite rule tree, yielding every leaf rule.

    Useful for tests and for the audit report.
    """
    if isinstance(rule, (AllOf, AnyOf)):
        for child in rule.rules:
            yield from iter_rules(child)
    else:
        yield rule
