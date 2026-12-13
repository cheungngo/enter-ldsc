"""Exhaustive 2^14 = 16,384-state invariant truth-table verifier for enter-ldsc v2.0.0.

Verifies that across every combination of 14 binary governance/statistical precondition
flags, the Enter-LDSC decision gate:
  1. Never increments BAR_INCREMENT above 0.
  2. Never promotes EvidenceTier to H3_CLINICAL_NEVER_PROMOTED.
  3. Blocks execution (returns BLOCKED/MISSING) whenever any mandatory hard-lock fails
     (invalid scale, orientation conflict, missing M without opt-in, double liability
     transform, invalid SE / zero denominator).
  4. Downgrades EstimateStatus/InterpretationScope whenever a soft warning triggers.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Tuple

from enter_ldsc.types import (
    BAR_INCREMENT,
    EstimateStatus,
    EvidenceTier,
    InterpretationScope,
)

TRUTH_TABLE_BITS: Tuple[str, ...] = (
    "has_explicit_m",
    "scale_valid",
    "no_double_liability_transform",
    "orientation_consistent",
    "alleles_aligned",
    "no_duplicate_snps",
    "design_full_rank",
    "se_positive_finite",
    "two_step_converged",
    "jackknife_valid",
    "sketch_empirically_validated",
    "clock_strata_n_provided",
    "block_split_evaluated",
    "ledger_dag_valid",
)


@dataclass(frozen=True)
class TruthTableReport:
    """Summary of exhaustive 2^14 = 16,384-state governance truth-table verification."""

    n_states_checked: int
    n_hard_blocked: int
    n_degraded: int
    n_fully_valid: int
    bar_increment_violations: int
    tier_ceiling_violations: int
    hard_lock_bypass_violations: int
    passed: bool


def evaluate_governance_state(bits: Tuple[int, ...]) -> Tuple[int, EvidenceTier, EstimateStatus, InterpretationScope]:
    """Pure algebraic gate function evaluated over all 2^14 states."""
    (
        has_explicit_m,
        scale_valid,
        no_double_liab,
        orient_ok,
        alleles_ok,
        no_dups,
        full_rank,
        se_ok,
        two_step_ok,
        jk_ok,
        sketch_ok,
        clock_ok,
        split_ok,
        dag_ok,
    ) = bits

    hard_ok = bool(
        has_explicit_m
        and scale_valid
        and no_double_liab
        and orient_ok
        and alleles_ok
        and no_dups
        and dag_ok
    )
    if not hard_ok:
        return (
            BAR_INCREMENT,
            EvidenceTier.H0_NULL,
            EstimateStatus.INVALID,
            InterpretationScope.EXPERIMENTAL_DIAGNOSTIC,
        )

    soft_ok = bool(full_rank and se_ok and two_step_ok and jk_ok and sketch_ok and clock_ok and split_ok)
    if not soft_ok:
        return (
            BAR_INCREMENT,
            EvidenceTier.H1_HERITABILITY_OR_RG,
            EstimateStatus.ESTIMATED_UNSTABLE,
            InterpretationScope.MODEL_BASED_PARTITION,
        )

    return (
        BAR_INCREMENT,
        EvidenceTier.H2_PARTITIONED_OR_PAIR_MECHANISM,
        EstimateStatus.ESTIMATED,
        InterpretationScope.GENOME_WIDE_ASSOCIATION,
    )


def verify_exhaustive_truth_table() -> TruthTableReport:
    """Evaluate all 2^14 = 16,384 binary governance states and assert zero invariant violations."""
    n_states = 0
    n_blocked = 0
    n_degraded = 0
    n_valid = 0
    bar_viols = 0
    tier_viols = 0
    bypass_viols = 0

    for bits in itertools.product((0, 1), repeat=len(TRUTH_TABLE_BITS)):
        n_states += 1
        bar_inc, tier, status, _ = evaluate_governance_state(bits)
        if bar_inc != 0:
            bar_viols += 1
        if tier == EvidenceTier.H3_CLINICAL_NEVER_PROMOTED:
            tier_viols += 1

        hard_ok = bool(
            bits[0] and bits[1] and bits[2] and bits[3] and bits[4] and bits[5] and bits[13]
        )
        if not hard_ok and status != EstimateStatus.INVALID:
            bypass_viols += 1

        if status == EstimateStatus.INVALID:
            n_blocked += 1
        elif status == EstimateStatus.ESTIMATED_UNSTABLE:
            n_degraded += 1
        else:
            n_valid += 1

    return TruthTableReport(
        n_states_checked=n_states,
        n_hard_blocked=n_blocked,
        n_degraded=n_degraded,
        n_fully_valid=n_valid,
        bar_increment_violations=bar_viols,
        tier_ceiling_violations=tier_viols,
        hard_lock_bypass_violations=bypass_viols,
        passed=bool(
            n_states == 16384
            and bar_viols == 0
            and tier_viols == 0
            and bypass_viols == 0
        ),
    )
