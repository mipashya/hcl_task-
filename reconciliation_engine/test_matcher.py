"""Tests for the Reconciler.

Cover the three matching passes individually, plus the cross-cutting features:
duplicate detection, anomaly flagging, incremental reconciliation, and the
one-right-side-per-match invariant.
"""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from reconciliation_engine import Reconciler
from reconciliation_engine.models import (
    MatchType,
    Transaction,
)


def _tx(
    *,
    id: str,
    amount: str,
    date: datetime,
    source: str,
    description: str = "",
    reference: str = "",
) -> Transaction:
    return Transaction(
        id=id,
        amount=Decimal(amount),
        date=date,
        description=description,
        reference=reference,
        source=source,
    )


# ── Pass 1: exact matching ──────────────────────────────────────────────────

class TestExactPass:
    def test_perfect_pair_matches(self):
        bank = _tx(id="B1", amount="100.00", date=datetime(2024, 1, 15),
                   source="bank", description="Acme", reference="INV-1")
        gl = _tx(id="G1", amount="100.00", date=datetime(2024, 1, 15),
                 source="gl", description="Acme", reference="INV-1")
        rec = Reconciler()
        report = rec.reconcile([bank], [gl])
        assert len(report.matched_pairs) == 1
        m = report.matched_pairs[0]
        assert m.match_type == MatchType.EXACT
        assert m.left.id == "B1"
        assert m.right.id == "G1"
        assert m.confidence >= 0.95

    def test_different_amount_does_not_exact_match(self):
        bank = _tx(id="B1", amount="100.00", date=datetime(2024, 1, 15),
                   source="bank", reference="INV-1")
        gl = _tx(id="G1", amount="100.01", date=datetime(2024, 1, 15),
                 source="gl", reference="INV-1")
        rec = Reconciler()
        report = rec.reconcile([bank], [gl])
        # Exact pass should miss; fuzzy may catch it depending on description.
        exact = [m for m in report.matched_pairs if m.match_type == MatchType.EXACT]
        assert not exact

    def test_right_side_consumed_only_once(self):
        # Two bank entries, both potential matches for one GL entry.
        # Only one can win — the other must remain unmatched.
        bank1 = _tx(id="B1", amount="50.00", date=datetime(2024, 1, 15),
                    source="bank", description="Acme", reference="R")
        bank2 = _tx(id="B2", amount="50.00", date=datetime(2024, 1, 15),
                    source="bank", description="Acme", reference="R")
        gl = _tx(id="G1", amount="50.00", date=datetime(2024, 1, 15),
                 source="gl", description="Acme", reference="R")
        rec = Reconciler()
        report = rec.reconcile([bank1, bank2], [gl])
        assert len(report.matched_pairs) == 1
        # The other bank txn lands in the unmatched bucket.
        unmatched_left_ids = {
            u.transaction.id for u in report.unmatched_transactions
            if u.transaction.source == "bank"
        }
        assert unmatched_left_ids == {"B2"} or unmatched_left_ids == {"B1"}


# ── Pass 2: fuzzy matching ──────────────────────────────────────────────────

class TestFuzzyPass:
    def test_date_offset_within_window(self):
        bank = _tx(id="B1", amount="100.00", date=datetime(2024, 1, 15),
                   source="bank", description="Acme Inc", reference="CHK1")
        gl = _tx(id="G1", amount="100.00", date=datetime(2024, 1, 16),  # day late
                 source="gl", description="Acme Inc", reference="JE1")  # different ref prefix
        rec = Reconciler()
        report = rec.reconcile([bank], [gl])
        assert len(report.matched_pairs) == 1
        assert report.matched_pairs[0].match_type == MatchType.FUZZY

    def test_amount_rounding_tolerated(self):
        bank = _tx(id="B1", amount="100.00", date=datetime(2024, 1, 15),
                   source="bank", description="Acme", reference="A")
        gl = _tx(id="G1", amount="100", date=datetime(2024, 1, 15),
                 source="gl", description="Acme", reference="B")
        rec = Reconciler()
        report = rec.reconcile([bank], [gl])
        assert len(report.matched_pairs) == 1

    def test_vendor_name_variation(self):
        bank = _tx(id="B1", amount="100", date=datetime(2024, 1, 15),
                   source="bank", description="Payment to Cafe Mocha",
                   reference="A")
        gl = _tx(id="G1", amount="100", date=datetime(2024, 1, 15),
                 source="gl", description="GL Entry: Café Mocha",
                 reference="B")
        rec = Reconciler()
        report = rec.reconcile([bank], [gl])
        assert len(report.matched_pairs) == 1

    def test_too_far_apart_does_not_match(self):
        bank = _tx(id="B1", amount="100", date=datetime(2024, 1, 1),
                   source="bank", description="Acme", reference="A")
        gl = _tx(id="G1", amount="100", date=datetime(2024, 2, 1),  # 31 days
                 source="gl", description="Acme", reference="B")
        rec = Reconciler(fuzzy_date_window=3)
        report = rec.reconcile([bank], [gl])
        assert len(report.matched_pairs) == 0


# ── Pass 3: many-to-one (off by default) ────────────────────────────────────

class TestManyToOne:
    def test_disabled_by_default(self):
        # Three smaller GL entries sum to one bank entry — but feature is off.
        bank = _tx(id="B1", amount="300", date=datetime(2024, 1, 15),
                   source="bank", description="Acme", reference="A")
        g1 = _tx(id="G1", amount="100", date=datetime(2024, 1, 15),
                 source="gl", description="Acme", reference="B")
        g2 = _tx(id="G2", amount="100", date=datetime(2024, 1, 15),
                 source="gl", description="Acme", reference="C")
        g3 = _tx(id="G3", amount="100", date=datetime(2024, 1, 15),
                 source="gl", description="Acme", reference="D")
        rec = Reconciler()  # many_to_one off
        report = rec.reconcile([bank], [g1, g2, g3])
        assert all(not m.is_many_to_one for m in report.matched_pairs)

    def test_enabled_finds_combination(self):
        bank = _tx(id="B1", amount="300", date=datetime(2024, 1, 15),
                   source="bank", description="Acme", reference="A")
        g1 = _tx(id="G1", amount="100", date=datetime(2024, 1, 15),
                 source="gl", description="Acme", reference="B")
        g2 = _tx(id="G2", amount="100", date=datetime(2024, 1, 15),
                 source="gl", description="Acme", reference="C")
        g3 = _tx(id="G3", amount="100", date=datetime(2024, 1, 15),
                 source="gl", description="Acme", reference="D")
        rec = Reconciler(enable_many_to_one=True)
        report = rec.reconcile([bank], [g1, g2, g3])
        m2o = [m for m in report.matched_pairs if m.is_many_to_one]
        assert len(m2o) == 1
        assert sum(t.amount for t in m2o[0].right) == Decimal("300")


# ── Duplicate detection ─────────────────────────────────────────────────────

class TestDuplicates:
    def test_internal_duplicates_flagged(self):
        # Two identical bank entries → one duplicate group.
        a = _tx(id="B1", amount="100", date=datetime(2024, 1, 15),
                source="bank", description="Acme", reference="A")
        b = _tx(id="B2", amount="100", date=datetime(2024, 1, 15),
                source="bank", description="Acme", reference="DIFFERENT_REF")
        rec = Reconciler()
        report = rec.reconcile([a, b], [])
        assert len(report.duplicate_detections) == 1
        assert len(report.duplicate_detections[0].transactions) == 2

    def test_no_false_duplicate_when_descriptions_differ(self):
        a = _tx(id="B1", amount="100", date=datetime(2024, 1, 15),
                source="bank", description="Acme", reference="A")
        b = _tx(id="B2", amount="100", date=datetime(2024, 1, 15),
                source="bank", description="Different Vendor", reference="A")
        rec = Reconciler()
        report = rec.reconcile([a, b], [])
        assert not report.duplicate_detections


# ── Anomaly flags ───────────────────────────────────────────────────────────

class TestAnomalyFlags:
    def test_round_thousand_flagged(self):
        a = _tx(id="B1", amount="5000.00", date=datetime(2024, 1, 15),
                source="bank", description="Acme", reference="A")
        rec = Reconciler()
        report = rec.reconcile([a], [])
        kinds = {f.kind for f in report.anomaly_flags}
        assert "round_amount" in kinds

    def test_missing_reference_flagged(self):
        a = _tx(id="B1", amount="123.45", date=datetime(2024, 1, 15),
                source="bank", description="Acme", reference="")
        rec = Reconciler()
        report = rec.reconcile([a], [])
        kinds = {f.kind for f in report.anomaly_flags}
        assert "missing_reference" in kinds

    def test_weekend_date_flagged(self):
        # 2024-01-13 is a Saturday
        a = _tx(id="B1", amount="123.45", date=datetime(2024, 1, 13),
                source="bank", description="Acme", reference="A")
        rec = Reconciler()
        report = rec.reconcile([a], [])
        kinds = {f.kind for f in report.anomaly_flags}
        assert "weekend_date" in kinds


# ── Incremental reconciliation ──────────────────────────────────────────────

class TestIncremental:
    def test_previous_matches_carried_through(self):
        bank = _tx(id="B1", amount="100", date=datetime(2024, 1, 15),
                   source="bank", description="Acme", reference="A")
        gl = _tx(id="G1", amount="100", date=datetime(2024, 1, 15),
                 source="gl", description="Acme", reference="A")
        rec = Reconciler()

        # First run produces a match.
        first = rec.reconcile([bank], [gl])
        assert len(first.matched_pairs) == 1

        # Add a new transaction and re-run, supplying the previous matches.
        bank2 = _tx(id="B2", amount="200", date=datetime(2024, 1, 16),
                    source="bank", description="Beta", reference="X")
        gl2 = _tx(id="G2", amount="200", date=datetime(2024, 1, 16),
                  source="gl", description="Beta", reference="X")

        second = rec.reconcile(
            [bank, bank2], [gl, gl2],
            previous_matches=first.matched_pairs,
        )
        assert len(second.matched_pairs) == 2
        # The original match is still in the new report, untouched.
        ids = {(m.left.id, m.right.id if not m.is_many_to_one else None)
               for m in second.matched_pairs}
        assert ("B1", "G1") in ids
        assert ("B2", "G2") in ids


# ── Circular detection ──────────────────────────────────────────────────────

class TestCircularDetection:
    def test_sign_flipped_pair_flagged_within_source(self):
        # A +100 and a -100 in the same source within a week.
        a = _tx(id="B1", amount="100", date=datetime(2024, 1, 15),
                source="bank", description="Transfer out", reference="A")
        b = _tx(id="B2", amount="-100", date=datetime(2024, 1, 18),
                source="bank", description="Reversal", reference="B")
        rec = Reconciler()
        report = rec.reconcile([a, b], [])
        kinds = [f.kind for f in report.anomaly_flags if f.kind == "possible_round_trip"]
        assert kinds

    def test_cross_source_not_flagged_as_circular(self):
        # A +100 on bank, -100 on gl: that's a legitimate reconciliation, not a round-trip.
        a = _tx(id="B1", amount="100", date=datetime(2024, 1, 15),
                source="bank", description="x", reference="A")
        b = _tx(id="G1", amount="-100", date=datetime(2024, 1, 15),
                source="gl", description="y", reference="B")
        rec = Reconciler()
        report = rec.reconcile([a], [b])
        round_trips = [f for f in report.anomaly_flags if f.kind == "possible_round_trip"]
        assert not round_trips


# ── Report stats ────────────────────────────────────────────────────────────

class TestReportStats:
    def test_stats_populated(self):
        bank = _tx(id="B1", amount="100", date=datetime(2024, 1, 15),
                   source="bank", description="x", reference="A")
        gl = _tx(id="G1", amount="100", date=datetime(2024, 1, 15),
                 source="gl", description="x", reference="A")
        rec = Reconciler()
        report = rec.reconcile([bank], [gl])
        assert report.stats["total_left"] == 1
        assert report.stats["total_right"] == 1
        assert report.stats["exact_matches"] == 1

    def test_summary_string(self):
        rec = Reconciler()
        report = rec.reconcile([], [])
        s = report.summary()
        assert "matches" in s
        assert "unmatched" in s
