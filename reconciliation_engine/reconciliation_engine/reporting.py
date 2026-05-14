"""Report generation helpers.

The :class:`ReconciliationReport` produced by the matcher is a structured
object; this module turns it into formats humans and downstream systems
need: a concise text summary, a CSV-friendly flat record list, and a JSON
representation suitable for the audit DB.
"""
from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from io import StringIO
from typing import Any

from .models import (
    AnomalyFlag,
    DuplicateGroup,
    MatchedPair,
    ReconciliationReport,
    Transaction,
    UnmatchedTransaction,
)


def build_report(
    matched: Iterable[MatchedPair],
    unmatched: Iterable[UnmatchedTransaction],
    *,
    duplicates: Iterable[DuplicateGroup] = (),
    anomalies: Iterable[AnomalyFlag] = (),
    stats: dict[str, Any] | None = None,
) -> ReconciliationReport:
    """Assemble a :class:`ReconciliationReport` from raw components.

    Useful for callers that want to merge results from multiple matchers
    (e.g. a per-source matcher feeding a top-level aggregator).
    """
    return ReconciliationReport(
        matched_pairs=list(matched),
        unmatched_transactions=list(unmatched),
        duplicate_detections=list(duplicates),
        anomaly_flags=list(anomalies),
        stats=dict(stats or {}),
    )


def report_to_text(r: ReconciliationReport, *, max_show: int = 5) -> str:
    """Render a report as a human-readable text block.

    ``max_show`` caps the number of items shown per section so the output
    stays scannable; the total counts still reflect everything.
    """
    lines = ["=== Reconciliation Report ===", r.summary(), ""]

    lines.append(f"-- Matched pairs (showing {min(max_show, len(r.matched_pairs))}) --")
    for m in r.matched_pairs[:max_show]:
        right_repr = (
            f"[{', '.join(t.id for t in m.right)}]"
            if isinstance(m.right, list)
            else m.right.id
        )
        lines.append(
            f"  {m.left.id} <-> {right_repr} "
            f"({m.match_type.value}, conf={m.confidence:.2f})"
        )
        for r_text in m.reasons:
            lines.append(f"      - {r_text}")

    lines.append("")
    lines.append(f"-- Unmatched (showing {min(max_show, len(r.unmatched_transactions))}) --")
    for u in r.unmatched_transactions[:max_show]:
        lines.append(f"  {u.transaction.id} ({u.transaction.source}): {u.reason}")

    if r.duplicate_detections:
        lines.append("")
        lines.append(f"-- Duplicate groups (showing {min(max_show, len(r.duplicate_detections))}) --")
        for d in r.duplicate_detections[:max_show]:
            ids = ", ".join(t.id for t in d.transactions)
            lines.append(f"  [{ids}]: {d.reason}")

    if r.anomaly_flags:
        lines.append("")
        lines.append(f"-- Anomalies (showing {min(max_show, len(r.anomaly_flags))}) --")
        for a in r.anomaly_flags[:max_show]:
            lines.append(f"  {a.transaction.id} [{a.kind}]: {a.detail}")

    if r.stats:
        lines.append("")
        lines.append("-- Stats --")
        for k, v in r.stats.items():
            lines.append(f"  {k}: {v}")

    return "\n".join(lines)


def report_to_csv(r: ReconciliationReport) -> str:
    """Flatten matched/unmatched pairs to a CSV string.

    Each row represents either one matched pair (with a right_id column
    listing one or many right-side ids) or one unmatched transaction.
    """
    buf = StringIO()
    w = csv.writer(buf)
    w.writerow([
        "kind", "left_id", "right_id", "amount", "date",
        "confidence", "match_type", "reason",
    ])
    for m in r.matched_pairs:
        if isinstance(m.right, list):
            right_id = ";".join(t.id for t in m.right)
        else:
            right_id = m.right.id
        w.writerow([
            "matched", m.left.id, right_id, str(m.left.amount),
            m.left.date.date().isoformat(),
            f"{m.confidence:.3f}", m.match_type.value,
            " | ".join(m.reasons),
        ])
    for u in r.unmatched_transactions:
        t = u.transaction
        w.writerow([
            "unmatched", t.id, "", str(t.amount),
            t.date.date().isoformat(),
            "", "", u.reason,
        ])
    return buf.getvalue()


def _txn_to_dict(t: Transaction) -> dict[str, Any]:
    return {
        "id": t.id,
        "amount": str(t.amount),
        "date": t.date.isoformat(),
        "description": t.description,
        "reference": t.reference,
        "source": t.source,
    }


def report_to_json(r: ReconciliationReport, *, indent: int | None = 2) -> str:
    """Serialise the full report to JSON.

    Suitable for archival, downstream pipeline ingestion, or a UI fetch.
    """
    payload = {
        "summary": r.summary(),
        "stats": r.stats,
        "matched_pairs": [
            {
                "left": _txn_to_dict(m.left),
                "right": (
                    [_txn_to_dict(t) for t in m.right]
                    if isinstance(m.right, list)
                    else _txn_to_dict(m.right)
                ),
                "confidence": m.confidence,
                "match_type": m.match_type.value,
                "reasons": m.reasons,
                "rule_scores": m.rule_scores,
            }
            for m in r.matched_pairs
        ],
        "unmatched_transactions": [
            {"transaction": _txn_to_dict(u.transaction), "reason": u.reason}
            for u in r.unmatched_transactions
        ],
        "duplicate_detections": [
            {
                "transactions": [_txn_to_dict(t) for t in d.transactions],
                "reason": d.reason,
            }
            for d in r.duplicate_detections
        ],
        "anomaly_flags": [
            {
                "transaction": _txn_to_dict(a.transaction),
                "kind": a.kind,
                "detail": a.detail,
            }
            for a in r.anomaly_flags
        ],
    }
    return json.dumps(payload, indent=indent, sort_keys=False)
