"""Performance benchmark for the reconciliation engine.

Generates synthetic fixtures at progressively larger scales and times the
end-to-end reconcile. The spec asks for 10M+ rows in under two minutes; this
script lets you verify it on whatever box you're running on.

Usage:

    # quick smoke (default): 1k / 10k / 100k matched pairs
    python -m reconciliation_engine.examples.benchmark

    # specify scales explicitly
    python -m reconciliation_engine.examples.benchmark 1000 10000 100000 1000000

Each scale doubles the rows (matched + unmatched on each side) so the
quoted ``n`` in the output is the *total* row count.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from reconciliation_engine.matcher import Reconciler
from generate import _gen_pairs, _gen_unmatched
from datetime import datetime


def _build_corpus(n_matched: int, n_unmatched: int = 0):
    """Build in-memory Transaction lists at the requested scale.

    Re-uses the fixture generator but skips disk I/O. The CSV
    parsing+writing detour costs more time than the reconciliation itself
    at small scales, which would muddy the numbers.
    """
    from reconciliation_engine.validators import _row_to_transaction

    start = datetime(2024, 1, 1)
    end = datetime(2024, 12, 31)
    pairs = list(_gen_pairs(n_matched, start, end))
    bank_rows = [p["bank"] for p in pairs]
    gl_rows = [p["gl"] for p in pairs]
    if n_unmatched:
        bank_rows += list(_gen_unmatched(n_unmatched, "bank", "BANK", start, end))
        gl_rows += list(_gen_unmatched(n_unmatched, "gl", "GL", start, end))

    bank = [_row_to_transaction(r, default_source="bank") for r in bank_rows]
    gl = [_row_to_transaction(r, default_source="gl") for r in gl_rows]
    return bank, gl


def _run_one(scale: int) -> tuple[float, int, int]:
    """Return ``(elapsed_seconds, total_rows, matches)``."""
    n_matched = scale
    n_unmatched = scale // 3   # ~25% unmatched, matches generator default ratio
    bank, gl = _build_corpus(n_matched, n_unmatched)
    rec = Reconciler()
    t0 = time.perf_counter()
    report = rec.reconcile(bank, gl)
    elapsed = time.perf_counter() - t0
    total_rows = len(bank) + len(gl)
    return elapsed, total_rows, len(report.matched_pairs)


def main() -> None:
    if len(sys.argv) > 1:
        scales = [int(x) for x in sys.argv[1:]]
    else:
        scales = [1_000, 10_000, 100_000]

    print(f"{'matched pairs':>14}  {'total rows':>12}  {'matches':>10}  "
          f"{'time':>10}  {'rate':>14}")
    print("-" * 70)
    for scale in scales:
        elapsed, total, matches = _run_one(scale)
        rate = total / elapsed if elapsed > 0 else float("inf")
        print(f"{scale:>14,}  {total:>12,}  {matches:>10,}  "
              f"{elapsed:>9.2f}s  {rate:>10,.0f} r/s")


if __name__ == "__main__":
    main()
