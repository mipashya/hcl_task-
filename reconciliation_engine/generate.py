"""Generate paired bank/GL CSV fixtures that exercise reconciliation.

Run as a script to regenerate the fixture files. About 70% of transactions
in each file have a counterpart in the other, with the documented messiness:

* dates in different formats (M/D/YYYY in bank, YYYY-MM-DD in GL)
* amount rounding (bank 100.00, GL 100)
* vendor variations ('ABC Inc' vs 'ABC INCORPORATED')
* missing references in some entries
* duplicates inside one source
* unicode in a few descriptions
"""
from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

random.seed(42)

VENDORS = [
    ("ABC Inc", ["ABC INCORPORATED", "ABC Inc.", "ABC INC", "abc inc"]),
    ("XYZ Corp", ["XYZ CORPORATION", "XYZ Corp.", "Xyz Corp"]),
    ("Smith & Co", ["Smith and Co", "SMITH AND CO", "Smith Co.", "Smith Co"]),
    ("Cafe Mocha", ["Café Mocha", "CAFE MOCHA", "Cafe MochA"]),  # accent variation
    ("Global Services", ["Global Services Inc", "GLOBAL SERV", "GLOBAL SERVICES INC"]),
    ("Tech Solutions", ["Tech Solutions LLC", "TS Inc", "Tech Solutions Limited"]),
]


def _vary_amount(amt: Decimal, *, drop_cents: bool) -> str:
    """GL sometimes shows '100' for what the bank wrote as '100.00'."""
    if drop_cents and amt == amt.to_integral_value():
        return f"{int(amt)}"
    return f"{amt:.2f}"


def _gen_pairs(n: int, start: datetime, end: datetime):
    span = (end - start).days
    for i in range(n):
        canonical, variants = random.choice(VENDORS)
        bank_name = canonical
        gl_name = random.choice([canonical, *variants])
        amount = Decimal(random.randint(100, 100_000)) / Decimal(100)
        # Some GL entries fall a day late
        d = start + timedelta(days=random.randint(0, span - 1))
        bank_date = d
        gl_date = d + timedelta(days=random.choice([0, 0, 0, 1]))
        ref = f"CHK{random.randint(10_000, 99_999)}"
        # ~15% of GL entries have a missing reference
        gl_ref = "" if random.random() < 0.15 else ref.replace("CHK", "JE")
        yield {
            "bank": {
                "id": f"BANK{i:06d}",
                "amount": f"{amount:.2f}",
                "date": bank_date.strftime("%m/%d/%Y"),
                "description": f"Payment to {bank_name}",
                "reference": ref,
                "source": "bank",
            },
            "gl": {
                "id": f"GL{i:06d}",
                "amount": _vary_amount(amount, drop_cents=(random.random() < 0.3)),
                "date": gl_date.strftime("%Y-%m-%d"),
                "description": f"GL Entry: {gl_name}",
                "reference": gl_ref,
                "source": "gl",
            },
            "amount": amount,
        }


def _gen_unmatched(n: int, source: str, prefix: str, start: datetime, end: datetime):
    span = (end - start).days
    for i in range(n):
        canonical = random.choice(VENDORS)[0]
        d = start + timedelta(days=random.randint(0, span - 1))
        date_str = (
            d.strftime("%m/%d/%Y") if source == "bank" else d.strftime("%Y-%m-%d")
        )
        amount = Decimal(random.randint(100, 100_000)) / Decimal(100)
        yield {
            "id": f"{prefix}{1_000_000 + i:06d}",
            "amount": f"{amount:.2f}",
            "date": date_str,
            "description": (
                f"Payment to {canonical}" if source == "bank"
                else f"GL Entry: {canonical}"
            ),
            "reference": f"{'CHK' if source == 'bank' else 'JE'}{random.randint(10_000, 99_999)}",
            "source": source,
        }


def generate(out_dir: Path, n_matched: int = 600, n_unmatched: int = 200) -> None:
    """Write ``bank.csv`` and ``gl.csv`` to ``out_dir``."""
    start = datetime(2024, 1, 1)
    end = datetime(2024, 12, 31)
    pairs = list(_gen_pairs(n_matched, start, end))
    bank_rows = [p["bank"] for p in pairs] + list(
        _gen_unmatched(n_unmatched, "bank", "BANK", start, end)
    )
    gl_rows = [p["gl"] for p in pairs] + list(
        _gen_unmatched(n_unmatched, "gl", "GL", start, end)
    )

    # Insert one intra-source duplicate to exercise dedup
    if bank_rows:
        bank_rows.append({**bank_rows[0], "id": "BANK_DUP"})

    random.shuffle(bank_rows)
    random.shuffle(gl_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "bank.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bank_rows[0].keys()))
        w.writeheader()
        w.writerows(bank_rows)
    with (out_dir / "gl.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(gl_rows[0].keys()))
        w.writeheader()
        w.writerows(gl_rows)


if __name__ == "__main__":
    here = Path(__file__).parent
    generate(here)
    print(f"wrote {here}/bank.csv and {here}/gl.csv")
