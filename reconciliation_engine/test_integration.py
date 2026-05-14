"""End-to-end integration test against the generated fixtures.

The fixture set was built by ``tests/fixtures/generate.py`` and contains
600 paired matches plus 200 unmatched-on-each-side rows, all with the
messiness real feeds carry: dates in different formats, amount rounding,
vendor-name variants, missing references, and one intentional duplicate.

What we assert:
* recall ≥ 98 % on the paired matches
* wall time under a second
* the intentional duplicate is detected
* anomaly flags surface (missing-ref / round-amount / weekend dates)
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import pytest

from reconciliation_engine import Reconciler, clean_transactions

FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def loaded_data():
    """Load and clean the bank/GL fixture pair once per module."""
    with (FIXTURE_DIR / "bank.csv").open() as f:
        bank_rows = list(csv.DictReader(f))
    with (FIXTURE_DIR / "gl.csv").open() as f:
        gl_rows = list(csv.DictReader(f))

    bank_txns, bank_errors = clean_transactions(bank_rows, default_source="bank")
    gl_txns, gl_errors = clean_transactions(gl_rows, default_source="gl")

    assert not bank_errors, f"bank CSV produced parse errors: {bank_errors[:3]}"
    assert not gl_errors, f"gl CSV produced parse errors: {gl_errors[:3]}"
    return bank_txns, gl_txns


def test_fixture_loads(loaded_data):
    bank, gl = loaded_data
    # The generator builds 600 paired + 200 unmatched on each side, plus
    # one duplicate bank row. The order is shuffled.
    assert 750 <= len(bank) <= 850
    assert 750 <= len(gl) <= 850


def test_high_recall_under_a_second(loaded_data):
    """The end-to-end reconciliation should match at least 98 % of the
    pairs in well under a second on this fixture (~1600 rows total).
    """
    bank, gl = loaded_data
    rec = Reconciler()

    t0 = time.perf_counter()
    report = rec.reconcile(bank, gl)
    elapsed = time.perf_counter() - t0

    # The 600 paired transactions all *should* match. Some genuinely
    # ambiguous cases (highly abbreviated names + empty ref + date offset)
    # legitimately miss; recall ≥ 98 % is a known-good bar.
    assert len(report.matched_pairs) >= 588, (
        f"only {len(report.matched_pairs)} matches; expected ≥ 588 (98% of 600)"
    )
    assert elapsed < 1.0, f"reconciliation took {elapsed:.2f}s; expected < 1s"


def test_no_aggregation_matches_when_feature_off(loaded_data):
    """Many-to-one is off by default and the fixture data shouldn't accidentally
    produce aggregated matches. (Random combinations summing to a target
    amount happen, but only when the matcher actively searches for them.)
    """
    bank, gl = loaded_data
    rec = Reconciler()  # enable_many_to_one defaults to False
    report = rec.reconcile(bank, gl)
    assert all(not m.is_many_to_one for m in report.matched_pairs)


def test_intentional_duplicate_detected(loaded_data):
    """``generate.py`` injects one duplicated bank row (id ``BANK_DUP``).
    The duplicate detector should surface it.
    """
    bank, gl = loaded_data
    rec = Reconciler()
    report = rec.reconcile(bank, gl)

    # Find duplicate groups that include the duplicate id.
    dup_groups_with_marker = [
        g for g in report.duplicate_detections
        if any(t.id == "BANK_DUP" for t in g.transactions)
    ]
    assert dup_groups_with_marker, "intentional duplicate BANK_DUP not detected"


def test_anomaly_flags_present(loaded_data):
    """The fixture deliberately includes missing references and some
    weekend dates falling out of the random distribution.
    """
    bank, gl = loaded_data
    rec = Reconciler()
    report = rec.reconcile(bank, gl)

    kinds = {f.kind for f in report.anomaly_flags}
    assert "missing_reference" in kinds  # generate.py drops ~15 % of GL refs
    # weekend_date and possibly round_amount are statistical; weekend_date is
    # near-certain across a year of random dates.
    assert "weekend_date" in kinds


def test_confidence_is_reasonable(loaded_data):
    bank, gl = loaded_data
    rec = Reconciler()
    report = rec.reconcile(bank, gl)

    confidences = [m.confidence for m in report.matched_pairs]
    assert confidences, "expected at least some matches"
    # Every match must clear the fuzzy accept threshold (0.7 default).
    assert min(confidences) >= 0.7
    # Mean should be comfortably high — most matches are clean.
    mean_conf = sum(confidences) / len(confidences)
    assert mean_conf >= 0.85, f"mean confidence {mean_conf:.3f} is suspiciously low"


def test_audit_trail_populated(loaded_data):
    bank, gl = loaded_data
    rec = Reconciler()
    report = rec.reconcile(bank, gl)

    # Every match should have human-readable reasons attached.
    for m in report.matched_pairs[:50]:
        assert m.reasons, f"match {m.left.id} <-> ... has no reasons"
        assert m.rule_scores, f"match {m.left.id} has no rule_scores"
