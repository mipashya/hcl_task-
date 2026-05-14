"""Indexing for fast candidate retrieval.

The naive matcher is O(n*m): for each left transaction, check every right
transaction. At 1M-row scale that's 10^12 comparisons. The fix is bucketing:
group right-side transactions by features such that, given a left transaction,
we can pull only the *plausible* candidates.

Two indexes live here:

* :class:`AmountDateIndex` -- buckets by ``(rounded_amount, day_offset)``.
  Constant-time exact lookup; widened lookups expand outwards from the
  centre bucket. This is the fast path for the ``EXACT`` matcher pass.

* :class:`DescriptionShingleIndex` -- buckets by character 3-grams of the
  normalised description. Used when amount/date alone don't narrow the
  pool enough.

Both indexes support **incremental removal**: as the matcher consumes
candidates, we ``remove(txn)`` them so they aren't re-offered.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from typing import Iterable

from .models import Transaction
from .validators import normalize_description


def _round_amount(amount: Decimal, *, places: int = 2) -> Decimal:
    """Bucket key for amounts. Quantising to cents merges 100 and 100.00."""
    q = Decimal(10) ** -places
    return amount.quantize(q)


class AmountDateIndex:
    """An index keyed by (rounded amount, date).

    Lookups can request a date window and an amount tolerance; the index
    returns every candidate inside the window. Internal storage is a dict
    of dicts so widening the window is cheap (constant per bucket visited).
    """

    def __init__(self, *, amount_places: int = 2) -> None:
        self._amount_places = amount_places
        # by_amount[rounded_amount][date] -> set[Transaction]
        self._by_amount: dict[Decimal, dict[date, set[Transaction]]] = defaultdict(
            lambda: defaultdict(set)
        )
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, txn: Transaction) -> None:
        key = _round_amount(txn.amount, places=self._amount_places)
        self._by_amount[key][txn.date.date()].add(txn)
        self._size += 1

    def add_many(self, txns: Iterable[Transaction]) -> None:
        for t in txns:
            self.add(t)

    def remove(self, txn: Transaction) -> bool:
        """Remove ``txn`` if present. Returns True iff something was removed.

        Cleans empty inner dicts so memory doesn't grow with churn.
        """
        key = _round_amount(txn.amount, places=self._amount_places)
        bucket = self._by_amount.get(key)
        if not bucket:
            return False
        day_bucket = bucket.get(txn.date.date())
        if not day_bucket or txn not in day_bucket:
            return False
        day_bucket.discard(txn)
        self._size -= 1
        if not day_bucket:
            del bucket[txn.date.date()]
            if not bucket:
                del self._by_amount[key]
        return True

    def lookup(
        self,
        amount: Decimal,
        on_date: date,
        *,
        amount_tolerance: Decimal = Decimal("0"),
        date_window_days: int = 0,
    ) -> list[Transaction]:
        """Return candidates within tolerance of ``(amount, on_date)``.

        Walks the small set of buckets inside the window; cost is O(k*w)
        where k is the number of distinct cent-amounts inside the tolerance
        and w is the date window in days. For zero tolerances this is a
        single dict lookup.
        """
        target = _round_amount(amount, places=self._amount_places)
        out: list[Transaction] = []

        if amount_tolerance == 0:
            amount_keys = [target]
        else:
            step = Decimal(10) ** -self._amount_places
            n_steps = int((amount_tolerance / step).to_integral_value())
            amount_keys = [target + step * i for i in range(-n_steps, n_steps + 1)]

        for amt_key in amount_keys:
            day_buckets = self._by_amount.get(amt_key)
            if not day_buckets:
                continue
            if date_window_days == 0:
                bucket = day_buckets.get(on_date)
                if bucket:
                    out.extend(bucket)
            else:
                for d in range(-date_window_days, date_window_days + 1):
                    bucket = day_buckets.get(on_date + timedelta(days=d))
                    if bucket:
                        out.extend(bucket)
        return out

    def all(self) -> Iterable[Transaction]:
        """Iterate every transaction still in the index (order undefined)."""
        for day_buckets in self._by_amount.values():
            for bucket in day_buckets.values():
                yield from bucket


class DescriptionShingleIndex:
    """Inverted index over character-3-grams of normalised descriptions.

    Given a target description, candidates are the transactions sharing the
    most 3-grams. We rank by overlap count and return the top-N, which keeps
    the fuzzy-match pool small even when amount/date alone don't narrow it.

    This is a *recall* tool, not precision: the fuzzy rules still have to
    confirm each candidate. The index's job is to keep the fuzzy comparison
    from going quadratic.
    """

    def __init__(self, *, shingle_size: int = 3) -> None:
        self._k = shingle_size
        # Posting lists store ids (strings), not Transaction objects, so the
        # inner-loop dict ops in ``candidates`` hit Python's fast string-hash
        # path instead of going through Transaction.__hash__ for every count.
        self._by_shingle: dict[str, set[str]] = defaultdict(set)
        self._by_id: dict[str, Transaction] = {}
        self._tx_shingles: dict[str, set[str]] = {}

    def _shingles(self, text: str) -> set[str]:
        n = normalize_description(text)
        if len(n) < self._k:
            return {n} if n else set()
        return {n[i : i + self._k] for i in range(len(n) - self._k + 1)}

    def add(self, txn: Transaction) -> None:
        sh = self._shingles(txn.description)
        self._tx_shingles[txn.id] = sh
        self._by_id[txn.id] = txn
        for s in sh:
            self._by_shingle[s].add(txn.id)

    def add_many(self, txns: Iterable[Transaction]) -> None:
        for t in txns:
            self.add(t)

    def remove(self, txn: Transaction) -> bool:
        sh = self._tx_shingles.pop(txn.id, None)
        if sh is None:
            return False
        self._by_id.pop(txn.id, None)
        for s in sh:
            bucket = self._by_shingle.get(s)
            if bucket:
                bucket.discard(txn.id)
                if not bucket:
                    del self._by_shingle[s]
        return True

    def candidates(self, description: str, *, top_n: int = 20) -> list[Transaction]:
        """Return the ``top_n`` transactions with the highest shingle overlap.

        Falls back to an empty list if ``description`` has no shingles.

        For selectivity on dense data (e.g. when many transactions share a
        vendor and thus share most shingles), we skip "common" shingles
        whose posting list exceeds ``max_postings_per_shingle``. Very common
        shingles add noise to the overlap score anyway; the rare shingles
        carry the actual signal. This keeps the inner loop bounded
        irrespective of corpus size.
        """
        target = self._shingles(description)
        if not target:
            return []
        # Cap on how many ids we'll walk per shingle. Above this the shingle
        # is "stop-word like" — too common to discriminate, so skip it.
        max_postings_per_shingle = max(top_n * 5, 50)
        counts: dict[str, int] = defaultdict(int)
        for s in target:
            posting = self._by_shingle.get(s)
            if not posting or len(posting) > max_postings_per_shingle:
                continue
            for tid in posting:
                counts[tid] += 1
        if not counts:
            return []
        # Partial sort: only need the top_n. nlargest is heap-based, O(n log k).
        import heapq
        top = heapq.nlargest(top_n, counts.items(), key=lambda kv: kv[1])
        return [self._by_id[tid] for tid, _ in top]
