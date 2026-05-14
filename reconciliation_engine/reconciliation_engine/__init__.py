"""Financial Reconciliation Engine.

A production-oriented library for reconciling transactions across ledgers,
bank feeds, and payment processors. See README.md for an overview and
examples/simple_reconciliation.py for a runnable demo.
"""

from .models import (
    Transaction,
    MatchedPair,
    UnmatchedTransaction,
    DuplicateGroup,
    AnomalyFlag,
    ReconciliationReport,
    MatchType,
)
from .matcher import Reconciler
from .rules import (
    Rule,
    RuleSet,
    AllOf,
    AnyOf,
    ExactAmount,
    AmountWithinTolerance,
    DateWithinDays,
    FuzzyDescription,
    ReferenceMatch,
)
from .validators import clean_transactions, parse_date, parse_amount, normalize_description
from .reporting import build_report

__all__ = [
    "Transaction",
    "MatchedPair",
    "UnmatchedTransaction",
    "DuplicateGroup",
    "AnomalyFlag",
    "ReconciliationReport",
    "MatchType",
    "Reconciler",
    "Rule",
    "RuleSet",
    "AllOf",
    "AnyOf",
    "ExactAmount",
    "AmountWithinTolerance",
    "DateWithinDays",
    "FuzzyDescription",
    "ReferenceMatch",
    "clean_transactions",
    "parse_date",
    "parse_amount",
    "normalize_description",
    "build_report",
]

__version__ = "0.1.0"
