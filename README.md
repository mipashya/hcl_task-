# Financial Reconciliation Engine

A Python library for reconciling transactions across ledgers, bank feeds, and
payment processors. Handles the messiness real CSVs throw at you: differing
date formats, amount rounding, vendor-name variation, missing references,
unicode, and duplicates.

## Quickstart

```python
import csv
from reconciliation_engine import Reconciler, clean_transactions

with open("bank.csv") as f:
    bank, _ = clean_transactions(csv.DictReader(f), default_source="bank")
with open("gl.csv") as f:
    gl, _ = clean_transactions(csv.DictReader(f), default_source="gl")

report = Reconciler().reconcile(bank, gl)
print(report.summary())
```

Output (against the bundled fixture):

```
591 matches | 419 unmatched | 1 duplicate groups | 521 anomalies | 1601 transactions processed
```

A runnable end-to-end demo lives at `examples/simple_reconciliation.py`.

## Why another reconciliation library?

Reconciliation is conceptually trivial (match rows by amount and date) and
operationally brutal. The hard part is everything around the match: bank feeds
write `100.00`, GL writes `100`. Bank dates are `M/D/YYYY`, GL dates are
`YYYY-MM-DD`. The bank writes `Payment to ABC Inc`, the GL writes
`GL Entry: ABC INCORPORATED`. A GL entry sometimes posts a day late. References
are populated about 85 % of the time. And once in a while, the same transaction
shows up twice in one feed because a batch got re-posted.

This library treats those as the problem, not as edge cases to apologise for.

## Architecture

Reconciliation runs in three passes over the two transaction sets:

1. **Exact pass.** For each left transaction, look up right candidates with the
   same amount on the same day in `O(1)`. If exactly one passes the strict
   ruleset (exact amount, same day, matching reference), take it. Clears most
   of the volume on clean data at constant cost per transaction.

2. **Fuzzy pass.** For everything still unmatched, widen the lookup with an
   amount tolerance and a date window. Score every candidate with the fuzzy
   ruleset (description similarity earns its keep here) and pick the highest
   above the accept threshold. When amount + date returns nothing, fall back
   to a 3-gram shingle index over normalised descriptions.

3. **Many-to-one pass** (off by default). For still-unmatched left
   transactions, try to find a small group on the right whose amounts sum to
   the left — the classic "one bank deposit covers three invoices". Disabled
   by default because aggregation false positives are easy to manufacture on
   disjoint data and harder to spot than misses.

Consumed right-side transactions are removed from both indexes as they're
matched, so they can't be re-offered to a later left transaction.

### Why O(n) and not O(n²)

The naïve matcher compares every left against every right: 1M × 1M = 10¹²
comparisons. The fix is bucketing.

`AmountDateIndex` stores right transactions keyed by `(rounded_amount, date)`.
A zero-tolerance lookup is a single dict get; a widened lookup walks a small
number of buckets inside the tolerance and window. The exact pass is constant
work per left transaction.

`DescriptionShingleIndex` is an inverted index over character 3-grams of the
normalised description. Candidate lookup walks only the posting lists for the
target's shingles, skipping ones whose posting list exceeds a selectivity cap
(common 3-grams add noise, not signal). Result: candidate retrieval is
bounded regardless of corpus size.

The matcher mutates both indexes as it consumes right transactions, so passes
don't re-offer already-matched candidates.

## Composable rules

A `Rule` examines a pair of transactions and returns a `RuleResult` (passed?,
score, reason). Rules compose with `&` (AND) and `|` (OR):

```python
from decimal import Decimal
from reconciliation_engine.rules import (
    ExactAmount, DateWithinDays, ReferenceMatch,
    AmountWithinTolerance, FuzzyDescription, RuleSet,
)

# Strict: amount, date, reference all align.
strict = RuleSet(name="strict", accept_threshold=0.95)
strict.add(ExactAmount(weight=1.0))
strict.add(DateWithinDays(0, weight=1.0))
strict.add(ReferenceMatch(weight=1.0))

# Fuzzy: penny rounding + 3-day window, fall back to description if no ref.
fuzzy = RuleSet(name="fuzzy", accept_threshold=0.7)
fuzzy.add(AmountWithinTolerance(Decimal("0.01"), weight=2.0))
fuzzy.add(DateWithinDays(3, weight=1.0))
fuzzy.add(ReferenceMatch(weight=1.0) | FuzzyDescription(0.6, weight=1.0))
```

`RuleSet.default_strict()` and `RuleSet.default_fuzzy()` give you both presets.

### Extending with a custom rule

Subclass `Rule` and implement `evaluate`:

```python
from reconciliation_engine.rules import Rule, RuleResult

class SameCounterpartyCode(Rule):
    """Match when both transactions carry the same counterparty code in metadata."""
    name = "counterparty_code"

    def __init__(self, weight: float = 1.0) -> None:
        self.weight = weight

    def evaluate(self, a, b):
        ca = a.metadata.get("counterparty_code")
        cb = b.metadata.get("counterparty_code")
        if not ca or not cb:
            return RuleResult(False, 0.0, "counterparty code missing")
        if ca == cb:
            return RuleResult(True, 1.0, f"counterparty codes equal ({ca})")
        return RuleResult(False, 0.0, f"counterparty codes differ ({ca} vs {cb})")

fuzzy.add(SameCounterpartyCode(weight=0.5))
```

The rule plugs into either the strict or fuzzy pass; the matcher doesn't care.

## Decimal everywhere

All amounts are `decimal.Decimal`. Float arithmetic silently corrupts cents
(0.1 + 0.2 != 0.3), which makes binary-float-based reconciliation accidentally
non-deterministic. `parse_amount` converts via `str()` so binary representations
never leak in (`Decimal(0.1) != Decimal("0.1")` — the library always uses the
latter).

## Validation: refuses to guess

`parse_date("07/03/2024")` is ambiguous: March 7 in Europe, July 3 in the US.
The parser refuses to silently pick one. Callers pass `prefer="US"` (the
default) or `prefer="EU"`; tokens that aren't ambiguous (`13/07/2024`,
`2024-07-03`) ignore the preference. `parse_amount` handles currency symbols,
thousands separators (comma, apostrophe, fullwidth), accounting parens for
negatives, trailing minus, and unicode digit forms.

## Incremental reconciliation

Pass `previous_matches=...` to skip already-matched transactions:

```python
report1 = rec.reconcile(bank, gl)
# next day: more transactions come in
report2 = rec.reconcile(bank + new_bank, gl + new_gl,
                        previous_matches=report1.matched_pairs)
```

Matches from the prior run are carried into the new report unchanged; only
new transactions get re-matched.

## Anomaly flags and duplicates

Beyond matching, the matcher surfaces things a human should look at:

- **Duplicates**: clusters of transactions inside one source sharing amount,
  date, and normalised vendor. References are deliberately *not* compared
  (re-posted batches keep the vendor but get a new journal-entry number).
- **Round-thousand amounts**: often manual entries or test data.
- **Missing references**: limits matchability and worth knowing about.
- **Weekend dates**: rare for business transactions.
- **Far-future dates**: probable data entry error.
- **Possible round-trips**: same absolute amount with flipped sign within one
  source, within a week. Cross-source sign-flips are reconciliations and are
  excluded. Flagged, not matched — the audit team decides.

## Reporting

`reporting.report_to_text(report)` produces a human-readable summary with
audit reasons. `report_to_csv` and `report_to_json` give serialisable forms
for downstream pipelines:

```python
from reconciliation_engine.reporting import report_to_text, report_to_csv, report_to_json

print(report_to_text(report))
csv_str = report_to_csv(report)
json_str = report_to_json(report, indent=2)
```

Each `MatchedPair` carries a list of human-readable reasons and per-rule
scores, so the report is auditable end-to-end.

## Performance

Measured on a single thread with the bundled fixture generator:

| Matched pairs | Total rows | Time | Throughput |
|---:|---:|---:|---:|
| 1,000 | 2,666 | 0.06 s | 41 k r/s |
| 10,000 | 26,666 | 0.72 s | 37 k r/s |
| 100,000 | 266,666 | 11 s | 24 k r/s |
| 500,000 | 1,333,332 | 63 s | 21 k r/s |

Re-run on your hardware with `python -m reconciliation_engine.examples.benchmark`.
Throughput drops gently with scale because of the fuzzy pass's posting-list
walks; the exact pass is constant-time per transaction.

Recall on the bundled fixture is 98.5 % (591 / 600 paired transactions
matched). The remaining 9 are genuine edge cases: GL entries with empty
references, date offset of +1 day, and vendor names abbreviated to two letters
(e.g. `TS Inc` vs `Tech Solutions`). These don't clear the 0.7 fuzzy threshold,
which is the right call — at that point a human should look at it.

## Layout

```
reconciliation_engine/
├── __init__.py            # public API
├── models.py              # Transaction, MatchedPair, ReconciliationReport, ...
├── validators.py          # parse_date, parse_amount, normalize_description
├── rules.py               # Rule ABC, AllOf/AnyOf, leaf rules, RuleSet presets
├── performance.py         # AmountDateIndex, DescriptionShingleIndex
├── matcher.py             # Reconciler — the three-pass orchestrator
├── reporting.py           # report_to_text / _csv / _json
├── tests/
│   ├── test_validators.py
│   ├── test_rules.py
│   ├── test_matcher.py
│   ├── test_integration.py
│   └── fixtures/
│       ├── generate.py    # rebuild fixtures (random.seed(42) for repro)
│       ├── bank.csv
│       └── gl.csv
└── examples/
    ├── simple_reconciliation.py
    └── benchmark.py
```

## Tests

```
python -m pytest reconciliation_engine/tests/ -v
```

99 tests, ~0.5 s. The integration test asserts ≥ 98 % recall and < 1 s wall
time on the bundled fixture.

## Design choices worth flagging

- **Many-to-one off by default.** Aggregation matches are easy to manufacture
  on disjoint data and hard to spot in review. Opt in with
  `Reconciler(enable_many_to_one=True)` when you have a use case for it.
- **`Transaction` is frozen and hashable.** That lets indexes use them as set
  members and lets the matcher reason about identity. `__post_init__` coerces
  `amount` to `Decimal` defensively so callers can pass strings or floats.
- **The audit trail is per-rule.** Each `MatchedPair` carries `reasons` (human
  text) and `rule_scores` (a dict of `rule_name -> score`). The latter is what
  you'd surface in an explainability UI; the former is what you'd put in a
  log line.
- **`normalize_description` is memoised.** The same vendor string shows up
  many times across rule evaluations and index lookups; caching the unicode
  walk pays off immediately.
- **`ReferenceMatch` returns `passed=False` when either side is empty.** It
  refuses to treat "unknown matches unknown" as a positive signal. Higher-level
  logic (the fuzzy ruleset's `Reference | FuzzyDescription` disjunction) treats
  absence-of-reference as a cue to lean on description similarity.




===========================================================

.\venv\Scripts\Activate.ps1
pip install pytest
mkdir fixtures
copy bank.csv .\fixtures\
copy gl.csv .\fixtures\
python simple_reconciliation.py
pytest -v
python benchmark.py
python benchmark.py 1000 10000 100000
dir
dir .\fixtures\

===========================================================# hcl_task-
