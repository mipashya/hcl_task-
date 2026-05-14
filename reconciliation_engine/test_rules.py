"""Tests for the rules engine.

Each leaf rule is exercised for pass / fail / partial-score paths. Composition
(``AllOf`` / ``AnyOf``, the ``&`` and ``|`` operators) gets its own block.
The two default RuleSet presets are smoke-tested end-to-end.
"""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import pytest

from reconciliation_engine.models import Transaction
from reconciliation_engine.rules import (
    AllOf,
    AmountWithinTolerance,
    AnyOf,
    DateWithinDays,
    ExactAmount,
    FuzzyDescription,
    ReferenceMatch,
    Rule,
    RuleResult,
    RuleSet,
    iter_rules,
)


def _tx(
    *,
    id: str = "T1",
    amount: str = "100.00",
    date: datetime = datetime(2024, 1, 15),
    description: str = "Acme Inc",
    reference: str = "INV-1",
    source: str = "bank",
) -> Transaction:
    return Transaction(
        id=id,
        amount=Decimal(amount),
        date=date,
        description=description,
        reference=reference,
        source=source,
    )


# ── ExactAmount ─────────────────────────────────────────────────────────────

class TestExactAmount:
    def test_passes_on_equal(self):
        r = ExactAmount().evaluate(_tx(), _tx(id="T2"))
        assert r.passed
        assert r.score == 1.0

    def test_fails_on_difference(self):
        r = ExactAmount().evaluate(_tx(), _tx(id="T2", amount="100.01"))
        assert not r.passed
        assert r.score == 0.0

    def test_decimal_precision_respected(self):
        # 100 == 100.00 in Decimal arithmetic
        r = ExactAmount().evaluate(
            _tx(amount="100"), _tx(id="T2", amount="100.00"),
        )
        assert r.passed


# ── AmountWithinTolerance ───────────────────────────────────────────────────

class TestAmountWithinTolerance:
    def test_passes_within_tolerance(self):
        r = AmountWithinTolerance(Decimal("0.05")).evaluate(
            _tx(amount="100.00"), _tx(id="T2", amount="100.03"),
        )
        assert r.passed
        # Linear decay: 0.03 / 0.05 = 0.6 → score = 0.4
        assert 0.35 < r.score < 0.45

    def test_passes_at_zero_diff_with_full_score(self):
        r = AmountWithinTolerance(Decimal("0.05")).evaluate(
            _tx(amount="100"), _tx(id="T2", amount="100"),
        )
        assert r.passed
        assert r.score == 1.0

    def test_fails_outside_tolerance(self):
        r = AmountWithinTolerance(Decimal("0.05")).evaluate(
            _tx(amount="100"), _tx(id="T2", amount="100.10"),
        )
        assert not r.passed

    def test_zero_tolerance(self):
        rule = AmountWithinTolerance(Decimal("0"))
        # Identical → passes with score 1.0
        ok = rule.evaluate(_tx(amount="100"), _tx(id="T2", amount="100"))
        assert ok.passed and ok.score == 1.0
        # Any difference → fails
        bad = rule.evaluate(_tx(amount="100"), _tx(id="T2", amount="100.01"))
        assert not bad.passed

    def test_negative_tolerance_rejected(self):
        with pytest.raises(ValueError):
            AmountWithinTolerance(Decimal("-0.01"))


# ── DateWithinDays ──────────────────────────────────────────────────────────

class TestDateWithinDays:
    def test_same_day(self):
        r = DateWithinDays(3).evaluate(
            _tx(date=datetime(2024, 1, 15)), _tx(id="T2", date=datetime(2024, 1, 15)),
        )
        assert r.passed
        # Same-day on a 3-day window: 1 - 0/4 = 1.0
        assert r.score == 1.0

    def test_within_window(self):
        r = DateWithinDays(3).evaluate(
            _tx(date=datetime(2024, 1, 15)),
            _tx(id="T2", date=datetime(2024, 1, 17)),
        )
        assert r.passed
        # 1 - 2/4 = 0.5
        assert 0.45 < r.score < 0.55

    def test_outside_window(self):
        r = DateWithinDays(3).evaluate(
            _tx(date=datetime(2024, 1, 15)),
            _tx(id="T2", date=datetime(2024, 1, 25)),
        )
        assert not r.passed

    def test_max_days_zero(self):
        rule = DateWithinDays(0)
        same = rule.evaluate(
            _tx(date=datetime(2024, 1, 15)), _tx(id="T2", date=datetime(2024, 1, 15)),
        )
        assert same.passed and same.score == 1.0
        next_day = rule.evaluate(
            _tx(date=datetime(2024, 1, 15)), _tx(id="T2", date=datetime(2024, 1, 16)),
        )
        assert not next_day.passed

    def test_negative_max_days_rejected(self):
        with pytest.raises(ValueError):
            DateWithinDays(-1)


# ── ReferenceMatch ──────────────────────────────────────────────────────────

class TestReferenceMatch:
    def test_passes_on_equal(self):
        r = ReferenceMatch().evaluate(
            _tx(reference="INV-1"), _tx(id="T2", reference="INV-1"),
        )
        assert r.passed
        assert r.score == 1.0

    def test_case_and_whitespace_insensitive(self):
        r = ReferenceMatch().evaluate(
            _tx(reference="inv-1"), _tx(id="T2", reference=" INV-1 "),
        )
        assert r.passed

    def test_fails_on_difference(self):
        r = ReferenceMatch().evaluate(
            _tx(reference="A"), _tx(id="T2", reference="B"),
        )
        assert not r.passed

    def test_absent_ref_is_not_a_match(self):
        # Empty reference must not be treated as 'unknown matches unknown'.
        r = ReferenceMatch().evaluate(
            _tx(reference=""), _tx(id="T2", reference=""),
        )
        assert not r.passed
        assert "missing" in r.reason.lower()


# ── FuzzyDescription ────────────────────────────────────────────────────────

class TestFuzzyDescription:
    def test_identical_after_normalisation(self):
        r = FuzzyDescription().evaluate(
            _tx(description="Acme Inc"),
            _tx(id="T2", description="ACME INCORPORATED"),
        )
        assert r.passed
        assert r.score == 1.0

    def test_substring_with_noise(self):
        r = FuzzyDescription(min_score=0.6).evaluate(
            _tx(description="Payment to ABC Inc"),
            _tx(id="T2", description="GL Entry: ABC INCORPORATED"),
        )
        assert r.passed

    def test_below_threshold(self):
        r = FuzzyDescription(min_score=0.6).evaluate(
            _tx(description="Acme Industries"),
            _tx(id="T2", description="Zebra Holdings"),
        )
        assert not r.passed

    def test_empty_description_fails(self):
        r = FuzzyDescription().evaluate(
            _tx(description=""), _tx(id="T2", description="Acme"),
        )
        assert not r.passed

    def test_threshold_validation(self):
        with pytest.raises(ValueError):
            FuzzyDescription(min_score=1.5)
        with pytest.raises(ValueError):
            FuzzyDescription(min_score=-0.1)


# ── Composition ─────────────────────────────────────────────────────────────

class TestComposition:
    def test_allof_passes_when_all_pass(self):
        rule = ExactAmount() & DateWithinDays(0)
        r = rule.evaluate(_tx(), _tx(id="T2"))
        assert r.passed
        assert r.score == 1.0

    def test_allof_fails_when_one_fails(self):
        rule = ExactAmount() & DateWithinDays(0)
        r = rule.evaluate(_tx(), _tx(id="T2", date=datetime(2024, 1, 20)))
        assert not r.passed

    def test_allof_flattens(self):
        # (a & b) & c should produce a single AllOf with three rules.
        rule = (ExactAmount() & DateWithinDays(0)) & ReferenceMatch()
        assert isinstance(rule, AllOf)
        assert len(rule.rules) == 3

    def test_anyof_passes_if_any(self):
        rule = ExactAmount() | ReferenceMatch()
        # Amount differs but references match -> passes via OR
        r = rule.evaluate(
            _tx(amount="100"), _tx(id="T2", amount="999", reference="INV-1"),
        )
        assert r.passed

    def test_anyof_fails_if_none(self):
        rule = ExactAmount() | ReferenceMatch()
        r = rule.evaluate(
            _tx(amount="100", reference="A"),
            _tx(id="T2", amount="999", reference="B"),
        )
        assert not r.passed

    def test_anyof_flattens(self):
        rule = (ExactAmount() | ReferenceMatch()) | DateWithinDays(0)
        assert isinstance(rule, AnyOf)
        assert len(rule.rules) == 3

    def test_iter_rules_walks_tree(self):
        rule = (ExactAmount() & DateWithinDays(0)) | ReferenceMatch()
        leaves = list(iter_rules(rule))
        assert len(leaves) == 3
        assert all(isinstance(r, Rule) for r in leaves)
        assert {r.name for r in leaves} == {
            "exact_amount", "date_window", "reference_match",
        }


# ── RuleSet ─────────────────────────────────────────────────────────────────

class TestRuleSet:
    def test_evaluate_returns_weighted_average(self):
        rs = RuleSet()
        rs.add(ExactAmount(weight=2.0))   # full score
        rs.add(DateWithinDays(0, weight=1.0))  # full score
        score, reasons, per_rule = rs.evaluate(_tx(), _tx(id="T2"))
        assert score == 1.0
        assert len(reasons) == 2
        assert per_rule == {"exact_amount": 1.0, "date_window": 1.0}

    def test_passes_threshold(self):
        rs = RuleSet(accept_threshold=0.9)
        rs.add(ExactAmount())
        assert rs.passes(_tx(), _tx(id="T2"))
        assert not rs.passes(_tx(), _tx(id="T2", amount="999"))

    def test_default_strict_preset(self):
        rs = RuleSet.default_strict()
        assert rs.name == "strict"
        # Same amount, date, ref → high score
        a = _tx(reference="INV-1")
        b = _tx(id="T2", reference="INV-1")
        assert rs.passes(a, b)
        # Different reference → strict fails
        c = _tx(id="T3", reference="OTHER")
        assert not rs.passes(a, c)

    def test_default_fuzzy_preset_handles_messy_pair(self):
        rs = RuleSet.default_fuzzy()
        a = _tx(
            description="Payment to ABC Inc",
            reference="CHK12345",
            amount="100.00",
            date=datetime(2024, 1, 15),
        )
        b = _tx(
            id="T2",
            description="GL Entry: ABC INCORPORATED",
            reference="JE12345",         # different prefix → ref mismatches
            amount="100",                # rounded
            date=datetime(2024, 1, 16),  # day late
        )
        # Description similarity + amount tolerance + date window should clear
        assert rs.passes(a, b)

    def test_priority_inserts_earlier(self):
        rs = RuleSet()
        rs.add(DateWithinDays(0))
        rs.add(ExactAmount(), priority=10)   # higher priority -> earlier
        assert rs.rules[0].name == "exact_amount"
        assert rs.rules[1].name == "date_window"

    def test_empty_ruleset_zero_score(self):
        rs = RuleSet()
        score, _, _ = rs.evaluate(_tx(), _tx(id="T2"))
        assert score == 0.0
