"""Tests for the validation / cleaning layer.

These cover the edge cases real CSVs throw at us: ambiguous dates that
shouldn't be silently guessed, amounts with currency symbols and accounting
parens, descriptions with unicode and legal-suffix noise.
"""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import pytest

from reconciliation_engine.validators import (
    clean_transactions,
    normalize_description,
    parse_amount,
    parse_date,
)


# ── parse_date ──────────────────────────────────────────────────────────────

class TestParseDate:
    def test_iso_format(self):
        assert parse_date("2024-07-03") == datetime(2024, 7, 3)

    def test_iso_with_time(self):
        assert parse_date("2024-07-03 14:30:00") == datetime(2024, 7, 3, 14, 30, 0)
        assert parse_date("2024-07-03T14:30:00") == datetime(2024, 7, 3, 14, 30, 0)

    def test_us_format_default(self):
        # M/D/Y when ambiguous and prefer=US (the default)
        assert parse_date("07/03/2024") == datetime(2024, 7, 3)

    def test_eu_format_when_preferred(self):
        # Same string, EU preference -> D/M/Y
        assert parse_date("07/03/2024", prefer="EU") == datetime(2024, 3, 7)

    def test_unambiguous_day_first(self):
        # day > 12 means there's no US interpretation; preference is moot
        assert parse_date("13/07/2024") == datetime(2024, 7, 13)
        assert parse_date("13/07/2024", prefer="US") == datetime(2024, 7, 13)

    def test_dash_separator(self):
        assert parse_date("07-03-2024") == datetime(2024, 7, 3)

    def test_textual_month(self):
        assert parse_date("3 Jul 2024") == datetime(2024, 7, 3)
        assert parse_date("July 3, 2024") == datetime(2024, 7, 3)

    def test_datetime_passthrough(self):
        dt = datetime(2024, 1, 15, 9, 0, 0)
        assert parse_date(dt) is dt

    def test_unicode_normalisation(self):
        # NBSP between digits should not break parsing
        assert parse_date("2024-07-03") == datetime(2024, 7, 3)
        # Fullwidth digits → NFKC folds to ASCII
        assert parse_date("\uff12\uff10\uff12\uff14-07-03") == datetime(2024, 7, 3)

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            parse_date("")
        with pytest.raises(ValueError):
            parse_date(None)

    def test_garbage_raises(self):
        with pytest.raises(ValueError):
            parse_date("not a date")
        with pytest.raises(ValueError):
            parse_date("2024/99/99")


# ── parse_amount ────────────────────────────────────────────────────────────

class TestParseAmount:
    def test_plain_decimal_string(self):
        assert parse_amount("123.45") == Decimal("123.45")

    def test_integer_string(self):
        assert parse_amount("100") == Decimal("100")

    def test_currency_symbols(self):
        assert parse_amount("$1234.56") == Decimal("1234.56")
        assert parse_amount("€1234.56") == Decimal("1234.56")
        assert parse_amount("£1,234.56") == Decimal("1234.56")
        assert parse_amount("₹1,234.56") == Decimal("1234.56")

    def test_thousands_separator(self):
        assert parse_amount("1,234,567.89") == Decimal("1234567.89")

    def test_swiss_apostrophe_thousands(self):
        assert parse_amount("1'234.56") == Decimal("1234.56")

    def test_accounting_parens_negative(self):
        assert parse_amount("(123.45)") == Decimal("-123.45")
        assert parse_amount("($1,234.56)") == Decimal("-1234.56")

    def test_trailing_minus(self):
        assert parse_amount("123.45-") == Decimal("-123.45")

    def test_float_via_str(self):
        # 0.1 in float is not exactly 0.1; parse_amount must avoid that trap
        assert parse_amount(0.1) == Decimal("0.1")
        assert parse_amount(0.1) != Decimal(0.1)

    def test_int(self):
        assert parse_amount(100) == Decimal("100")

    def test_decimal_passthrough(self):
        d = Decimal("99.99")
        assert parse_amount(d) is d

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            parse_amount("")
        with pytest.raises(ValueError):
            parse_amount(None)
        with pytest.raises(ValueError):
            parse_amount("   ")

    def test_garbage_raises(self):
        with pytest.raises(ValueError):
            parse_amount("abc")


# ── normalize_description ───────────────────────────────────────────────────

class TestNormalizeDescription:
    def test_lowercase(self):
        assert normalize_description("ACME") == "acme"

    def test_strips_punctuation(self):
        assert normalize_description("Acme, Inc.") == "acme"

    def test_strips_legal_suffix(self):
        assert normalize_description("Acme Inc") == "acme"
        assert normalize_description("Acme LLC") == "acme"
        assert normalize_description("Acme Corporation") == "acme"

    def test_accents_folded(self):
        assert normalize_description("Café Mocha") == "cafe mocha"

    def test_industry_noise_dropped(self):
        # Both should collapse to the same token
        assert normalize_description("Payment to ABC Inc") == normalize_description(
            "GL Entry: ABC INCORPORATED"
        )

    def test_global_services_variations(self):
        # serv / services / inc should all be noise
        a = normalize_description("Global Services Inc")
        b = normalize_description("GLOBAL SERV")
        assert a == b == "global"

    def test_empty(self):
        assert normalize_description("") == ""
        assert normalize_description(None) == ""

    def test_whitespace_collapsed(self):
        assert normalize_description("  Acme    Co  ") == "acme"


# ── clean_transactions ──────────────────────────────────────────────────────

class TestCleanTransactions:
    def test_happy_path(self):
        rows = [
            {
                "id": "T1",
                "amount": "100.00",
                "date": "2024-01-15",
                "description": "Acme Inc",
                "reference": "INV-1",
                "source": "bank",
            },
        ]
        txns, errors = clean_transactions(rows)
        assert len(txns) == 1
        assert len(errors) == 0
        assert txns[0].id == "T1"
        assert txns[0].amount == Decimal("100.00")

    def test_missing_id_column_recovered_via_default(self):
        # bank.csv has a NAMELESS first column — the empty-string key falls in.
        rows = [
            {
                "": "BANK001",
                "amount": "100.00",
                "date": "1/15/2024",
                "description": "Acme",
                "reference": "INV-1",
                "source": "bank",
            },
        ]
        txns, errors = clean_transactions(rows)
        assert len(txns) == 1
        assert txns[0].id == "BANK001"

    def test_id_synthesized_if_all_candidates_empty(self):
        rows = [
            {
                "amount": "100",
                "date": "2024-01-15",
                "description": "Acme",
                "reference": "",
                "source": "bank",
            },
        ]
        txns, _ = clean_transactions(rows)
        assert len(txns) == 1
        # synthetic id encodes source + date + amount
        assert txns[0].id.startswith("bank:2024-01-15:100")

    def test_default_source_supplied(self):
        rows = [{
            "id": "T1",
            "amount": "100", "date": "2024-01-15",
            "description": "x", "reference": "y",
        }]
        txns, _ = clean_transactions(rows, default_source="bank")
        assert txns[0].source == "bank"

    def test_invalid_rows_collected(self):
        rows = [
            {
                "id": "T1", "amount": "100", "date": "2024-01-15",
                "description": "ok", "reference": "x", "source": "bank",
            },
            {
                "id": "T2", "amount": "BAD", "date": "2024-01-16",
                "description": "bad", "reference": "x", "source": "bank",
            },
        ]
        txns, errors = clean_transactions(rows)
        assert len(txns) == 1
        assert len(errors) == 1
        assert "amount" in errors[0][1].lower()

    def test_skip_invalid_false_raises(self):
        rows = [{
            "id": "T1", "amount": "BAD", "date": "2024-01-15",
            "description": "x", "reference": "y", "source": "bank",
        }]
        with pytest.raises(ValueError):
            clean_transactions(rows, skip_invalid=False)

    def test_missing_source_raises(self):
        rows = [{
            "id": "T1", "amount": "100", "date": "2024-01-15",
            "description": "x", "reference": "y",
        }]
        # No source, no default: row is rejected and collected.
        txns, errors = clean_transactions(rows)
        assert txns == []
        assert len(errors) == 1
