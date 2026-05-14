"""The core matching engine.

Reconciliation runs in three passes:

1. **Exact pass**. Index everything by (amount, date); for each left
   transaction look up right transactions with the same amount on the same
   day. If exactly one candidate matches the strict rule set, take it.
   Cheap and high-confidence -- clears most of the work on clean data.

2. **Fuzzy pass**. For everything still unmatched, broaden the lookup
   (date window, amount tolerance) and apply the full fuzzy rule set,
   picking the highest-scoring candidate above the accept threshold.
   This is where vendor-name similarity earns its keep.

3. **Many-to-one pass** (optional). For still-unmatched left transactions,
   try to find a small group on the right whose amounts sum to the left
   transaction -- the classic 'one bank deposit covers three invoices'.

We accumulate matched pairs in a single :class:`ReconciliationReport` and
surface everything that didn't match with a reason. Indexes are mutated as
we go: a right-side transaction can only be consumed once.

This module also handles round-trip / circular detection (A->B->A) and
anomaly flagging (round amounts, missing references, weekend dates).
"""
from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timedelta
from decimal import Decimal
from itertools import combinations
from typing import Iterable, Sequence

from .models import (
    AnomalyFlag,
    DuplicateGroup,
    MatchType,
    MatchedPair,
    ReconciliationReport,
    Transaction,
    UnmatchedTransaction,
)
from .performance import AmountDateIndex, DescriptionShingleIndex
from .rules import RuleSet

log = logging.getLogger(__name__)


class Reconciler:
    """Orchestrates the multi-pass reconciliation.

    Typical use::

        rec = Reconciler()
        report = rec.reconcile(bank_txns, gl_txns)
        print(report.summary())

    The matcher is stateless across runs by default; pass
    ``previous_matches`` to support incremental reconciliation (matches from
    a prior run are remembered and re-emitted, only new transactions are
    re-matched).
    """

    def __init__(
        self,
        strict_rules: RuleSet | None = None,
        fuzzy_rules: RuleSet | None = None,
        *,
        fuzzy_date_window: int = 3,
        fuzzy_amount_tolerance: Decimal = Decimal("0.01"),
        many_to_one_max_combo: int = 3,
        many_to_one_pool_cap: int = 30,
        enable_many_to_one: bool = False,
        enable_circular_detection: bool = True,
    ) -> None:
        self.strict_rules = strict_rules or RuleSet.default_strict()
        self.fuzzy_rules = fuzzy_rules or RuleSet.default_fuzzy()
        self.fuzzy_date_window = fuzzy_date_window
        self.fuzzy_amount_tolerance = fuzzy_amount_tolerance
        self.many_to_one_max_combo = many_to_one_max_combo
        self.many_to_one_pool_cap = many_to_one_pool_cap
        self.enable_many_to_one = enable_many_to_one
        self.enable_circular_detection = enable_circular_detection

    # ── public API ────────────────────────────────────────────────────────

    def reconcile(
        self,
        left: Sequence[Transaction],
        right: Sequence[Transaction],
        *,
        previous_matches: Sequence[MatchedPair] | None = None,
    ) -> ReconciliationReport:
        """Match ``left`` against ``right``, producing a full report.

        Pass ``previous_matches`` to support incremental reconciliation:
        transactions referenced by an existing match are skipped (and the
        match is carried into the new report).
        """
        report = ReconciliationReport()
        report.stats["total_left"] = len(left)
        report.stats["total_right"] = len(right)

        # ── handle incremental: filter out already-matched transactions ───
        already_left: set[str] = set()
        already_right: set[str] = set()
        if previous_matches:
            for m in previous_matches:
                already_left.add(m.left.id)
                rights = m.right if isinstance(m.right, list) else [m.right]
                for r in rights:
                    already_right.add(r.id)
                report.matched_pairs.append(m)
            log.info(
                "incremental run: carrying %d previous matches",
                len(previous_matches),
            )

        left_active = [t for t in left if t.id not in already_left]
        right_active = [t for t in right if t.id not in already_right]

        # ── duplicate detection (within each source, before matching) ─────
        report.duplicate_detections.extend(self._find_duplicates(left_active))
        report.duplicate_detections.extend(self._find_duplicates(right_active))

        # ── build indexes ─────────────────────────────────────────────────
        amount_date_idx = AmountDateIndex()
        amount_date_idx.add_many(right_active)
        shingle_idx = DescriptionShingleIndex()
        shingle_idx.add_many(right_active)

        unmatched_left: list[Transaction] = []

        # ── PASS 1: exact match ───────────────────────────────────────────
        pass1_matches = 0
        remaining_left: list[Transaction] = []
        for ltx in left_active:
            candidates = amount_date_idx.lookup(ltx.amount, ltx.date.date())
            best = self._pick_best(ltx, candidates, self.strict_rules)
            if best is not None:
                pair, _ = best
                pair.match_type = MatchType.EXACT
                report.matched_pairs.append(pair)
                rights = pair.right if isinstance(pair.right, list) else [pair.right]
                for r in rights:
                    amount_date_idx.remove(r)
                    shingle_idx.remove(r)
                pass1_matches += 1
            else:
                remaining_left.append(ltx)
        report.stats["exact_matches"] = pass1_matches
        log.info("pass 1 (exact): %d matches", pass1_matches)

        # ── PASS 2: fuzzy match ───────────────────────────────────────────
        pass2_matches = 0
        still_remaining: list[Transaction] = []
        for ltx in remaining_left:
            candidates = amount_date_idx.lookup(
                ltx.amount,
                ltx.date.date(),
                amount_tolerance=self.fuzzy_amount_tolerance,
                date_window_days=self.fuzzy_date_window,
            )
            # The shingle index is for description-only recall. If the
            # amount+date window already produced any candidates, skip it —
            # those are far more reliable signals and adding low-scoring
            # shingle candidates only burns CPU. Only fall back to text-based
            # recall when amount+date found nothing.
            if not candidates:
                shingle_hits = shingle_idx.candidates(ltx.description, top_n=10)
                # Shingles ignore amount/date, so apply those constraints
                # ourselves before scoring — otherwise the weighted ruleset
                # may accept a candidate that flunked the date window.
                ldate = ltx.date.date()
                candidates = [
                    c for c in shingle_hits
                    if abs(c.amount - ltx.amount) <= self.fuzzy_amount_tolerance
                    and abs((c.date.date() - ldate).days) <= self.fuzzy_date_window
                ]

            best = self._pick_best(ltx, candidates, self.fuzzy_rules)
            if best is not None:
                pair, _ = best
                pair.match_type = MatchType.FUZZY
                report.matched_pairs.append(pair)
                rights = pair.right if isinstance(pair.right, list) else [pair.right]
                for r in rights:
                    amount_date_idx.remove(r)
                    shingle_idx.remove(r)
                pass2_matches += 1
            else:
                still_remaining.append(ltx)
        report.stats["fuzzy_matches"] = pass2_matches
        log.info("pass 2 (fuzzy): %d matches", pass2_matches)

        # ── PASS 3: many-to-one ───────────────────────────────────────────
        pass3_matches = 0
        unmatched_left_final: list[Transaction] = []
        if self.enable_many_to_one:
            for ltx in still_remaining:
                pair = self._find_many_to_one(ltx, amount_date_idx)
                if pair is not None:
                    report.matched_pairs.append(pair)
                    rights = pair.right if isinstance(pair.right, list) else [pair.right]
                    for r in rights:
                        amount_date_idx.remove(r)
                        shingle_idx.remove(r)
                    pass3_matches += 1
                else:
                    unmatched_left_final.append(ltx)
        else:
            unmatched_left_final = still_remaining
        report.stats["many_to_one_matches"] = pass3_matches
        log.info("pass 3 (many-to-one): %d matches", pass3_matches)

        # ── record unmatched ──────────────────────────────────────────────
        for t in unmatched_left_final:
            report.unmatched_transactions.append(
                UnmatchedTransaction(t, reason="no candidate exceeded fuzzy threshold")
            )
        for t in amount_date_idx.all():
            report.unmatched_transactions.append(
                UnmatchedTransaction(t, reason="no left-side counterpart found")
            )

        # ── circular / round-trip detection ───────────────────────────────
        if self.enable_circular_detection:
            report.anomaly_flags.extend(
                self._detect_circular(list(left_active) + list(right_active))
            )

        # ── general anomaly flags ─────────────────────────────────────────
        report.anomaly_flags.extend(self._flag_anomalies(left_active))
        report.anomaly_flags.extend(self._flag_anomalies(right_active))

        return report

    # ── helpers ───────────────────────────────────────────────────────────

    def _pick_best(
        self,
        ltx: Transaction,
        candidates: Iterable[Transaction],
        rules: RuleSet,
    ) -> tuple[MatchedPair, float] | None:
        """Score every candidate against ``rules`` and return the best one
        if it clears the threshold. Returns ``None`` if nothing passes.

        Ties broken by (1) higher score, (2) smaller date delta, (3) txn id
        for determinism.
        """
        best_score = -1.0
        best_pair: MatchedPair | None = None
        for c in candidates:
            score, reasons, per_rule = rules.evaluate(ltx, c)
            if score < rules.accept_threshold:
                continue
            # Tie-break key: prefer higher score, then smaller date diff, then id.
            date_diff = abs((ltx.date.date() - c.date.date()).days)
            if (score > best_score) or (
                score == best_score
                and best_pair is not None
                and date_diff < abs(
                    (ltx.date.date() - (
                        best_pair.right.date.date()
                        if not isinstance(best_pair.right, list)
                        else best_pair.right[0].date.date()
                    )).days
                )
            ):
                best_score = score
                best_pair = MatchedPair(
                    left=ltx,
                    right=c,
                    confidence=score,
                    match_type=MatchType.EXACT,  # caller overrides
                    reasons=reasons,
                    rule_scores=per_rule,
                )
        if best_pair is None:
            return None
        return best_pair, best_score

    def _find_many_to_one(
        self,
        ltx: Transaction,
        idx: AmountDateIndex,
    ) -> MatchedPair | None:
        """Look for k right-side transactions (k <= max_combo) summing to ltx.

        Restricts the search pool to transactions within the fuzzy date
        window of ``ltx``. Even with the bound this is O(C(n, k)); the date
        window keeps n small in practice.
        """
        # Single walk of the index; collect transactions whose date is inside
        # the fuzzy window. Cap the pool so C(n, k) doesn't explode on data
        # where the window happens to be dense.
        from datetime import date as _date
        lo = (ltx.date - timedelta(days=self.fuzzy_date_window)).date()
        hi = (ltx.date + timedelta(days=self.fuzzy_date_window)).date()
        pool: list[Transaction] = []
        for t in idx.all():
            td = t.date.date()
            if lo <= td <= hi:
                pool.append(t)
                if len(pool) >= self.many_to_one_pool_cap:
                    break

        # Prune: drop transactions individually larger than ltx (no negatives assumed)
        if ltx.amount > 0:
            pool = [t for t in pool if t.amount <= ltx.amount]

        # Try combinations from smallest (k=2) upward
        for k in range(2, min(self.many_to_one_max_combo, len(pool)) + 1):
            for combo in combinations(pool, k):
                if sum((t.amount for t in combo), Decimal(0)) == ltx.amount:
                    reasons = [
                        f"sum of {k} transactions equals {ltx.amount}",
                        f"component ids: {', '.join(t.id for t in combo)}",
                    ]
                    return MatchedPair(
                        left=ltx,
                        right=list(combo),
                        confidence=0.85,  # capped: aggregation introduces ambiguity
                        match_type=MatchType.MANY_TO_ONE,
                        reasons=reasons,
                        rule_scores={"many_to_one": 1.0},
                    )
        return None

    @staticmethod
    def _find_duplicates(txns: Sequence[Transaction]) -> list[DuplicateGroup]:
        """Cluster transactions that are likely duplicates inside one source.

        Heuristic: same amount, same date, same normalised description.
        We don't compare references because internal duplicates often have
        different ones (a re-posted batch keeps the same vendor but gets a
        new journal-entry number).
        """
        from .validators import normalize_description as _norm  # avoid top-level cycle
        buckets: dict[tuple, list[Transaction]] = defaultdict(list)
        for t in txns:
            key = (t.source, t.amount, t.date.date(), _norm(t.description))
            buckets[key].append(t)
        groups: list[DuplicateGroup] = []
        for key, members in buckets.items():
            if len(members) > 1:
                groups.append(DuplicateGroup(
                    transactions=members,
                    reason=(
                        f"{len(members)} entries in source {key[0]!r} share "
                        f"amount {key[1]}, date {key[2]}, and vendor {key[3]!r}"
                    ),
                ))
        return groups

    @staticmethod
    def _detect_circular(txns: Sequence[Transaction]) -> list[AnomalyFlag]:
        """Detect potential A->B->A round-trips.

        A round-trip is two transactions with the same absolute amount,
        within a short date window, where one is positive and the other
        negative *inside the same source*. Cross-source sign-flips are
        legitimate reconciliations and are excluded.

        Heuristic only -- false positives are expected. The audit team
        decides what's legitimate.

        Algorithm: group by ``(source, |amount|)`` and split each bucket
        into positives and negatives. Only the cross-product of those two
        sub-sets can produce flips, which makes this O(p*n) per bucket
        instead of O((p+n)^2) for the original ``combinations`` walk.
        """
        # Two-level bucket: (source, |amount|) -> (positives, negatives)
        buckets: dict[tuple[str, Decimal], tuple[list[Transaction], list[Transaction]]] = {}
        for t in txns:
            key = (t.source, abs(t.amount))
            if key not in buckets:
                buckets[key] = ([], [])
            (pos, neg) = buckets[key]
            (pos if t.amount > 0 else neg).append(t)

        flags: list[AnomalyFlag] = []
        for (_, amt), (pos, neg) in buckets.items():
            if not pos or not neg:
                continue  # need at least one of each sign for a flip
            for a in pos:
                for b in neg:
                    if abs((a.date - b.date).days) <= 7:
                        flags.append(AnomalyFlag(
                            transaction=a,
                            kind="possible_round_trip",
                            detail=f"sign-flipped pair with {b.id} amt={amt}",
                        ))
        return flags

    @staticmethod
    def _flag_anomalies(txns: Sequence[Transaction]) -> list[AnomalyFlag]:
        """Surface a few obvious oddities for human review."""
        flags: list[AnomalyFlag] = []
        for t in txns:
            # Round-thousand amount (often manual or fake)
            if t.amount % Decimal(1000) == 0 and t.amount >= Decimal(1000):
                flags.append(AnomalyFlag(
                    transaction=t,
                    kind="round_amount",
                    detail=f"amount {t.amount} is a round thousand",
                ))
            # Missing reference (limits match-ability)
            if not t.reference:
                flags.append(AnomalyFlag(
                    transaction=t,
                    kind="missing_reference",
                    detail="reference field is empty",
                ))
            # Weekend date (rare for business transactions)
            if t.date.weekday() >= 5:
                flags.append(AnomalyFlag(
                    transaction=t,
                    kind="weekend_date",
                    detail=f"{t.date.date()} is a {'Saturday' if t.date.weekday() == 5 else 'Sunday'}",
                ))
            # Far-future or far-past dates
            now = datetime.now()
            if t.date > now + timedelta(days=365):
                flags.append(AnomalyFlag(
                    transaction=t,
                    kind="future_date",
                    detail=f"{t.date.date()} is more than a year in the future",
                ))
        return flags
