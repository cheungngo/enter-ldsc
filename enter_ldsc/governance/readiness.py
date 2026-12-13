"""Machine-generated release readiness scorecard for enter-ldsc v2.0.0."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from enter_ldsc.governance.ast_guard import lint_directory
from enter_ldsc.governance.negative_controls import (
    run_monte_carlo_calibration,
    run_vpvnp_bridge0_suite,
)
from enter_ldsc.governance.sheet_registry import audit_sheet_registry
from enter_ldsc.governance.truth_table import verify_exhaustive_truth_table
from enter_ldsc.types import BAR_INCREMENT


@dataclass(frozen=True)
class ReadinessGate:
    """Single machine-verified release gate."""

    gate_id: str
    passed: bool
    summary: str
    metrics: Dict[str, Any]


@dataclass(frozen=True)
class ReleaseReadinessScorecard:
    """Machine-generated v2.0.0 release readiness scorecard."""

    version: str
    overall_passed: bool
    bar_increment: int
    n_gates_passed: int
    n_gates_total: int
    gates: Tuple[ReadinessGate, ...]


def evaluate_release_readiness(
    package_root: Optional[Union[str, Path]] = None,
    calibration_replicates: int = 20,
    seed: int = 2026,
) -> ReleaseReadinessScorecard:
    """Run all automated release gates and return a structured ReleaseReadinessScorecard."""
    from enter_ldsc import __version__

    root = Path(package_root) if package_root is not None else Path(__file__).resolve().parents[1]
    gates: List[ReadinessGate] = []

    # Gate 1: Static AST guard (0 violations)
    ast_viols = lint_directory(root)
    gates.append(
        ReadinessGate(
            gate_id="G1_AST_GOVERNANCE",
            passed=len(ast_viols) == 0,
            summary=f"{len(ast_viols)} AST governance violations across {root.name}/",
            metrics={"n_violations": len(ast_viols)},
        )
    )

    # Gate 2: VPVNP-Bridge-0 negative-control suite
    nc = run_vpvnp_bridge0_suite(seed=seed)
    gates.append(
        ReadinessGate(
            gate_id="G2_VPVNP_BRIDGE0",
            passed=nc.passed,
            summary=f"{nc.n_passed}/{nc.n_total} negative-control stress tests passed",
            metrics={"n_passed": nc.n_passed, "n_total": nc.n_total},
        )
    )

    # Gate 3: Exhaustive 2^14 = 16,384-state truth-table invariant verifier
    tt = verify_exhaustive_truth_table()
    gates.append(
        ReadinessGate(
            gate_id="G3_INVARIANT_TRUTH_TABLE",
            passed=tt.passed,
            summary=(
                f"{tt.n_states_checked} states verified "
                f"(bar_viols={tt.bar_increment_violations}, tier_viols={tt.tier_ceiling_violations})"
            ),
            metrics={
                "n_states_checked": tt.n_states_checked,
                "n_hard_blocked": tt.n_hard_blocked,
                "n_degraded": tt.n_degraded,
                "n_fully_valid": tt.n_fully_valid,
            },
        )
    )

    # Gate 4: Monte Carlo null calibration
    cal = run_monte_carlo_calibration(n_replicates=calibration_replicates, true_h2=0.0, seed=seed)
    gates.append(
        ReadinessGate(
            gate_id="G4_MONTE_CARLO_NULL_CALIBRATION",
            passed=cal.calibrated,
            summary=(
                f"n={cal.n_replicates}: bias={cal.bias:.4f}, rmse={cal.rmse:.4f}, "
                f"se_ratio={cal.se_ratio:.2f}, cov95={cal.coverage_95:.2f}"
            ),
            metrics={
                "bias": cal.bias,
                "rmse": cal.rmse,
                "se_ratio": cal.se_ratio,
                "coverage_95": cal.coverage_95,
                "zero_fp_upper_bound_95": cal.zero_fp_upper_bound_95,
            },
        )
    )

    # Gate 5: Sheet registry aggregate accounting & explicit reconciliation
    reg = audit_sheet_registry()
    gates.append(
        ReadinessGate(
            gate_id="G5_SHEET_REGISTRY_ACCOUNTING",
            passed=bool(reg["aggregate_counts_match"]),
            summary=(
                f"{reg['total_accounted']}/{reg['expected_total']} accounted "
                f"({reg['verification_level']})"
            ),
            metrics={
                "total_accounted": reg["total_accounted"],
                "verification_level": reg["verification_level"],
                "public_catalog_subtotal": reg["public_catalog_subtotal"],
                "auxiliary_delta": reg["auxiliary_unlisted_excerpt_delta"],
            },
        )
    )

    n_passed = sum(1 for g in gates if g.passed)
    return ReleaseReadinessScorecard(
        version=__version__,
        overall_passed=bool(n_passed == len(gates)),
        bar_increment=BAR_INCREMENT,
        n_gates_passed=n_passed,
        n_gates_total=len(gates),
        gates=tuple(gates),
    )
