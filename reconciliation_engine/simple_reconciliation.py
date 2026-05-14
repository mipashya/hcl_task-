"""
End-to-end demo of the reconciliation engine.

Run from the project root:

    python simple_reconciliation.py

Loads local CSV fixtures, runs reconciliation,
and prints a summary.
"""

from __future__ import annotations

import csv
import logging
import time
from pathlib import Path

from reconciliation_engine.matcher import Reconciler
from reconciliation_engine.validators import clean_transactions
from reconciliation_engine.reporting import report_to_text


def _load(path: Path, default_source: str):
    with path.open() as f:
        rows = list(csv.DictReader(f))

    txns, errors = clean_transactions(
        rows,
        default_source=default_source
    )

    if errors:
        print(f"(skipped {len(errors)} invalid rows from {path.name})")

    return txns


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s"
    )

    here = Path(__file__).resolve().parent

    bank_path = here / "bank.csv"
    gl_path = here / "gl.csv"

    if not bank_path.exists():
        raise FileNotFoundError(f"Missing file: {bank_path}")

    if not gl_path.exists():
        raise FileNotFoundError(f"Missing file: {gl_path}")

    print(f"Loading {bank_path.name} ...")
    bank = _load(bank_path, "bank")
    print(f"  {len(bank)} bank transactions")

    print(f"Loading {gl_path.name} ...")
    gl = _load(gl_path, "gl")
    print(f"  {len(gl)} GL transactions")

    print()

    rec = Reconciler()

    t0 = time.perf_counter()

    report = rec.reconcile(bank, gl)

    elapsed = time.perf_counter() - t0

    print(report_to_text(report, max_show=3))

    print()


    print(
      f"--> reconciliation took {elapsed * 1000:.1f} ms "
      f"for {len(bank) + len(gl)} total transactions"
    )


if __name__ == "__main__":
    main()