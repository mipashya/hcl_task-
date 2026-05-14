"""Data models for the reconciliation engine.

All amounts use ``decimal.Decimal`` to avoid binary-float rounding errors,
and dates use ``datetime.datetime``. Transactions are frozen / hashable so
they can be stored in sets and dict keys (useful for indexing).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Mapping


class MatchType(str, Enum):
    """How a pair of transactions was matched.

    Ordering reflects descending confidence: ``EXACT`` is the strongest,
    ``MANY_TO_ONE`` is weakest because aggregation introduces ambiguity.
    """

    EXACT = "exact"            # amount, date, reference all align
    FUZZY = "fuzzy"            # tolerance-based amount/date/description match
    MANY_TO_ONE = "many_to_one"  # several transactions on one side sum to one on the other


@dataclass(frozen=True)
class Transaction:
    """A single financial transaction.

    The ``metadata`` dict is for source-specific extras (cheque image URL,
    posting batch id, etc.) that don't fit the canonical schema.
    """

    id: str
    amount: Decimal
    date: datetime
    description: str
    reference: str
    source: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Defensive coercion: callers sometimes pass floats or strings.
        # Re-bind via object.__setattr__ because the dataclass is frozen.
        if not isinstance(self.amount, Decimal):
            object.__setattr__(self, "amount", Decimal(str(self.amount)))
        if not isinstance(self.date, datetime):
            raise TypeError(
                f"Transaction.date must be a datetime, got {type(self.date).__name__}"
            )

    def __hash__(self) -> int:
        # Identity-based hash — ids are globally unique within a run.
        return hash((self.id, self.source))


@dataclass
class MatchedPair:
    """A matched pair (or multi-match) with full audit trail.

    ``confidence`` is a 0.0–1.0 score; ``reasons`` is a human-readable list of
    rule narrations, suitable for audit logs and explainability UIs.
    """

    left: Transaction                       # typically the "primary" source (e.g. bank)
    right: Transaction | list[Transaction]  # one Transaction or several aggregated ones
    confidence: float
    match_type: MatchType
    reasons: list[str] = field(default_factory=list)
    rule_scores: dict[str, float] = field(default_factory=dict)

    @property
    def is_many_to_one(self) -> bool:
        return isinstance(self.right, list)


@dataclass
class UnmatchedTransaction:
    """A transaction left over after reconciliation, with a diagnostic reason."""

    transaction: Transaction
    reason: str


@dataclass
class DuplicateGroup:
    """A cluster of likely-duplicate transactions inside a single source."""

    transactions: list[Transaction]
    reason: str


@dataclass
class AnomalyFlag:
    """An anomaly the reconciler thinks a human should look at."""

    transaction: Transaction
    kind: str                # 'round_amount', 'weekend_date', 'missing_reference', ...
    detail: str


@dataclass
class ReconciliationReport:
    """The top-level output of a reconciliation run."""

    matched_pairs: list[MatchedPair] = field(default_factory=list)
    unmatched_transactions: list[UnmatchedTransaction] = field(default_factory=list)
    duplicate_detections: list[DuplicateGroup] = field(default_factory=list)
    anomaly_flags: list[AnomalyFlag] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        """One-line human-readable headline. Useful for logs and CLI output."""
        total = self.stats.get("total_left", 0) + self.stats.get("total_right", 0)
        return (
            f"{len(self.matched_pairs)} matches | "
            f"{len(self.unmatched_transactions)} unmatched | "
            f"{len(self.duplicate_detections)} duplicate groups | "
            f"{len(self.anomaly_flags)} anomalies | "
            f"{total} transactions processed"
        )
