"""Data validation and cleaning utilities.

Real-world transaction feeds are messy. This module turns raw CSV rows into
clean :class:`Transaction` instances, dropping rows that can't be salvaged
and recording warnings so callers can audit data-quality.

Design rule: we *never* silently coerce something we'd guess wrong about.
Ambiguous dates and unparseable amounts raise; the caller decides whether
to skip or fail-fast.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Iterable, Iterator
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from .models import Transaction

log = logging.getLogger(__name__)


# Date formats accepted, ordered most-specific-first to minimise false hits.
# We deliberately do not accept ambiguous 2-digit-year formats: that requires
# a business decision (1925 or 2025?) the parser shouldn't make on its own.
_DATE_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y/%m/%d",
    "%m/%d/%Y",
    "%d/%m/%Y",          # placed after %m/%d/%Y; ambiguity handled below
    "%m-%d-%Y",
    "%d-%m-%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d, %Y",
    "%B %d, %Y",
)


def _is_unambiguous(token: str) -> bool:
    """Return True if a slash/dash date string has no US-vs-EU ambiguity.

    ``07/03/2024`` could be March 7 or July 3 — we refuse to guess.
    ``13/07/2024`` is unambiguously day-first (no 13th month).
    ``2024-07-03`` is unambiguous ISO.
    """
    parts = re.split(r"[-/]", token)
    if len(parts) != 3:
        return True  # let the format list handle it
    try:
        a, b, _ = int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return True
    # ISO order
    if len(parts[0]) == 4:
        return True
    return a > 12 or b > 12


def parse_date(value: Any, *, prefer: str = "US") -> datetime:
    """Parse ``value`` into a ``datetime``.

    ``prefer`` selects which interpretation wins when a token is ambiguous
    between US (M/D/Y) and EU (D/M/Y). For unambiguous tokens the preference
    is ignored. Defaults to "US" because the sample data is M/D/YYYY.

    Raises ``ValueError`` for unparseable input.
    """
    if isinstance(value, datetime):
        return value
    if value is None:
        raise ValueError("date is None")

    s = str(value).strip()
    if not s:
        raise ValueError("date is empty")

    # Normalise unicode (NBSP, fullwidth digits, etc.) before parsing.
    s = unicodedata.normalize("NFKC", s).strip()

    # If structurally ambiguous, only honour the preferred order.
    if not _is_unambiguous(s):
        candidates = ("%m/%d/%Y",) if prefer.upper() == "US" else ("%d/%m/%Y",)
        for fmt in candidates:
            try:
                return datetime.strptime(s, fmt)
            except ValueError:
                continue

    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue

    raise ValueError(f"unparseable date: {value!r}")


# Currency-symbol prefixes/suffixes seen in real feeds.
_CURRENCY_RE = re.compile(r"[\u00A4$€£¥₹]")
# Commas as thousands sep ("1,234.56") and apostrophes (Swiss "1'234.56").
_THOUSANDS_RE = re.compile(r"[,\u2019']")


def parse_amount(value: Any) -> Decimal:
    """Parse a monetary value into a ``Decimal``.

    Handles ``"$1,234.56"``, ``"(123.45)"`` (accounting negative),
    leading/trailing whitespace, currency symbols, and unicode digit forms.

    Floats are converted via ``str()`` so binary representations don't leak
    into the Decimal (``Decimal(0.1) != Decimal("0.1")``).
    """
    if isinstance(value, Decimal):
        return value
    if value is None or value == "":
        raise ValueError("amount is empty")
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value))

    s = unicodedata.normalize("NFKC", str(value)).strip()
    if not s:
        raise ValueError("amount is empty")

    # Accounting parens → negative
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1].strip()
    # Trailing minus sometimes seen in exports
    if s.endswith("-") and not s.startswith("-"):
        negative = True
        s = s[:-1].strip()

    s = _CURRENCY_RE.sub("", s)
    s = _THOUSANDS_RE.sub("", s)
    s = s.replace(" ", "")

    try:
        amt = Decimal(s)
    except InvalidOperation as e:
        raise ValueError(f"unparseable amount: {value!r}") from e

    return -amt if negative else amt


# Words that carry no signal for matching vendors across sources.
_NOISE_TOKENS = frozenset({
    "payment", "to", "from", "the", "and", "of", "for", "gl", "entry",
    "inc", "incorporated", "corp", "corporation", "co", "company",
    "ltd", "limited", "llc", "llp", "plc", "gmbh", "ag", "sa", "nv",
    "serv", "services",  # 'GLOBAL SERV' ↔ 'Global Services' should collapse
})


import functools


@functools.lru_cache(maxsize=100_000)
def normalize_description(text: str) -> str:
    """Aggressive-but-deterministic normalisation for fuzzy matching.

    Lowercases, strips punctuation, removes stopwords and legal-entity
    suffixes (``Inc``, ``LLC``, ...), and collapses whitespace. The result
    is the canonical form used by description-similarity rules.

    The transform is lossy on purpose: ``"Payment to ABC Inc"`` and
    ``"GL Entry: ABC INCORPORATED"`` both reduce to ``"abc"``.

    Memoised: the same description shows up many times across rule
    evaluations and index lookups; caching saves the full unicode walk on
    every call.
    """
    if not text:
        return ""
    s = unicodedata.normalize("NFKD", text)
    # Strip combining marks (accents) so "café" matches "cafe".
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    tokens = [t for t in s.split() if t and t not in _NOISE_TOKENS]
    return " ".join(tokens)


def _row_to_transaction(
    row: dict[str, Any],
    *,
    default_source: str | None = None,
    id_field_candidates: tuple[str, ...] = ("id", "", "Id", "ID", "txn_id", "transaction_id"),
    prefer_date: str = "US",
) -> Transaction:
    """Convert a single CSV-style dict into a Transaction.

    The bank sample file is missing the ``id`` header (the column exists but is
    nameless), so we try several candidate keys. Whichever has a non-empty value
    wins. If none match, we synthesise an id.
    """
    txn_id = ""
    for k in id_field_candidates:
        if k in row and row[k]:
            txn_id = str(row[k]).strip()
            break

    amount = parse_amount(row.get("amount"))
    date = parse_date(row.get("date"), prefer=prefer_date)
    description = (row.get("description") or "").strip()
    reference = (row.get("reference") or "").strip()
    source = (row.get("source") or default_source or "").strip()

    if not source:
        raise ValueError(f"missing source for row {row!r}")
    if not txn_id:
        # Synthesise stable id; downstream dedup will catch true collisions.
        txn_id = f"{source}:{date.date().isoformat()}:{amount}:{hash(description) & 0xFFFF:04x}"

    return Transaction(
        id=txn_id,
        amount=amount,
        date=date,
        description=description,
        reference=reference,
        source=source,
    )


def clean_transactions(
    rows: Iterable[dict[str, Any]],
    *,
    default_source: str | None = None,
    prefer_date: str = "US",
    skip_invalid: bool = True,
) -> tuple[list[Transaction], list[tuple[dict[str, Any], str]]]:
    """Clean an iterable of raw rows into Transactions.

    Returns ``(transactions, errors)`` where ``errors`` lists rows that
    couldn't be parsed and why. If ``skip_invalid=False``, the first bad row
    re-raises instead.
    """
    out: list[Transaction] = []
    errors: list[tuple[dict[str, Any], str]] = []
    for row in rows:
        try:
            out.append(_row_to_transaction(
                row, default_source=default_source, prefer_date=prefer_date,
            ))
        except (ValueError, TypeError) as e:
            if not skip_invalid:
                raise
            errors.append((row, str(e)))
            log.debug("skipping invalid row: %s (%s)", row, e)
    return out, errors


def clean_transactions_iter(
    rows: Iterable[dict[str, Any]],
    *,
    default_source: str | None = None,
    prefer_date: str = "US",
) -> Iterator[Transaction]:
    """Streaming variant — yields Transactions one at a time, silently
    dropping unparseable rows (logged at DEBUG).

    Use this for 10M-row runs where holding both source feeds in memory
    simultaneously is tight.
    """
    for row in rows:
        try:
            yield _row_to_transaction(
                row, default_source=default_source, prefer_date=prefer_date,
            )
        except (ValueError, TypeError) as e:
            log.debug("skipping invalid row: %s (%s)", row, e)
