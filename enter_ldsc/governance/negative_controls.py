"""Phase 5: VPVNP-Bridge-0 mandatory negative-control CI gate & VPVNP-Border-Audit-A variance floor.

Proves zero false positives and strict invariant enforcement across seven stress tests:
  1. Pure-null GWAS trait (h^2 = 0): estimated h^2 consistent with 0, intercept ~ 1.0.
  2. Permuted LD scores: breaks signal slope cleanly (no spurious heritability).
  3. Synthetic sample-overlap intercept injection: absorbed by intercept, not h^2 slope.
  4. Allele-swap injection stress test: detected by Kriging conditional Z-score audit.
  5. LDSPEC+ opposing-sign cancellation trap: RSCI flags OPPOSING_SIGN_CANCELLATION.
  6. AFT-LDSC+ Dual-Ledger orientation trap: blocks silent prospective/retrospective merge.
  7. PHBC Oai282-A scale conflation trap: blocks Z_SCORE or uncalibrated OBSERVED input.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from enter_ldsc.io.harmonize import detect_allele_swaps
from enter_ldsc.pair.ldspec_cancel import relative_sign_cancellation_index
from enter_ldsc.pleiotropy.phbc_jpep import fit_phbc_pleiotropy
from enter_ldsc.regress.segmented_ims import BaselineH2Result, ldsc_h2_baseline
from enter_ldsc.survival.aft_chrono import fit_aft_ldsc_rg
from enter_ldsc.types import EvidenceScale, LedgerOrientation


@dataclass(frozen=True)
class NegativeControlCase:
    """Single negative-control stress test outcome inside VPVNP-Bridge-0."""

    name: str
    passed: bool
    sheet_id: str
    detail: str
    metrics: Dict[str, float]


@dataclass(frozen=True)
class VPVNPBridge0Report:
    """Aggregate result of the mandatory VPVNP-Bridge-0 negative-control CI gate."""

    passed: bool
    n_passed: int
    n_total: int
    cases: Tuple[NegativeControlCase, ...]


def border_audit_variance_floor(
    se_values: np.ndarray,
    floor: float = 1e-6,
) -> Dict[str, object]:
    """VPVNP-Border-Audit-A: Verify jackknife/estimator SEs respect a positive stability floor."""
    arr = np.asarray(se_values, dtype=np.float64)
    min_se = float(np.min(arr)) if len(arr) > 0 else 0.0
    below = int(np.sum(arr < floor))
    return {
        "min_se": min_se,
        "floor": float(floor),
        "n_below_floor": below,
        "passed": bool(below == 0 and np.all(np.isfinite(arr))),
    }


def run_vpvnp_bridge0_suite(seed: int = 2026) -> VPVNPBridge0Report:
    """Execute all seven VPVNP-Bridge-0 negative-control calibration stress tests."""
    rng = np.random.default_rng(seed)
    cases: List[NegativeControlCase] = []

    m = 1200
    ld = rng.uniform(1.0, 20.0, size=m)
    n_vec = np.full(m, 50_000.0, dtype=np.float64)

    # 1. Pure-null trait: Z ~ N(0, 1) independent of LD
    z_null = rng.standard_normal(m)
    h2_null = ldsc_h2_baseline(z_null * z_null, ld, n_vec, m_total=float(m), n_blocks=60).value
    assert isinstance(h2_null, BaselineH2Result)
    z_stat_null = abs(h2_null.h2 / max(h2_null.h2_se, 1e-12))
    cases.append(
        NegativeControlCase(
            name="pure_null_trait_h2",
            passed=bool(z_stat_null < 2.5 and 0.8 <= h2_null.intercept <= 1.2),
            sheet_id="VPVNP-Bridge-0",
            detail=f"h2={h2_null.h2:.4f} (|z|={z_stat_null:.2f}), intercept={h2_null.intercept:.3f}",
            metrics={"h2": h2_null.h2, "abs_z": z_stat_null, "intercept": h2_null.intercept},
        )
    )

    # 2. Permuted LD scores on heritable trait: slope must collapse to ~0
    true_h2 = 0.30
    chi2_sig = rng.chisquare(df=1, size=m) * (1.0 + (n_vec * true_h2 / float(m)) * ld)
    ld_perm = rng.permutation(ld)
    h2_perm = ldsc_h2_baseline(chi2_sig, ld_perm, n_vec, m_total=float(m), n_blocks=60).value
    assert isinstance(h2_perm, BaselineH2Result)
    z_stat_perm = abs(h2_perm.h2 / max(h2_perm.h2_se, 1e-12))
    cases.append(
        NegativeControlCase(
            name="permuted_ld_null",
            passed=bool(z_stat_perm < 2.5),
            sheet_id="VPVNP-Bridge-0",
            detail=f"Permuted LD h2={h2_perm.h2:.4f} (|z|={z_stat_perm:.2f})",
            metrics={"h2": h2_perm.h2, "abs_z": z_stat_perm},
        )
    )

    # 3. Synthetic confounding / sample-overlap intercept injection (+0.40 constant shift)
    chi2_conf = rng.chisquare(df=1, size=m) * 1.40
    h2_conf = ldsc_h2_baseline(chi2_conf, ld, n_vec, m_total=float(m), n_blocks=60).value
    assert isinstance(h2_conf, BaselineH2Result)
    z_stat_conf = abs(h2_conf.h2 / max(h2_conf.h2_se, 1e-12))
    cases.append(
        NegativeControlCase(
            name="sample_overlap_intercept_absorption",
            passed=bool(z_stat_conf < 2.5 and h2_conf.intercept > 1.2),
            sheet_id="VPVNP-Bridge-0",
            detail=f"Confounded null h2={h2_conf.h2:.4f} (|z|={z_stat_conf:.2f}), intercept={h2_conf.intercept:.3f}",
            metrics={"h2": h2_conf.h2, "intercept": h2_conf.intercept},
        )
    )

    # 4. Allele-swap injection stress test
    p_loc = 20
    idx = np.arange(p_loc)
    r_loc = 0.88 ** np.abs(idx[:, None] - idx[None, :])
    z_loc = np.full(p_loc, 4.5, dtype=np.float64)
    z_loc[10] = -4.5  # injected allele swap
    swap_res = detect_allele_swaps(z_loc, r_loc, z_thresh=3.0)
    swapped = swap_res.value["swapped_indices"]  # type: ignore[index]
    cases.append(
        NegativeControlCase(
            name="allele_swap_injection",
            passed=bool(10 in swapped),
            sheet_id="Oai290-A",
            detail=f"Detected swapped indices={swapped}",
            metrics={"n_swapped": float(len(swapped))},
        )
    )

    # 5. LDSPEC+ opposing-sign cancellation trap
    opp_blocks = [0.04, -0.04, 0.035, -0.035, 0.045, -0.045]
    opp_ses = [0.005] * len(opp_blocks)
    cancel = relative_sign_cancellation_index(opp_blocks, opp_ses)
    cases.append(
        NegativeControlCase(
            name="ldspec_opposing_sign_trap",
            passed=bool(cancel.classification == "OPPOSING_SIGN_CANCELLATION" and cancel.rsci > 0.9),
            sheet_id="P2-Rel-Cancel-ST",
            detail=f"RSCI={cancel.rsci:.3f}, class={cancel.classification}",
            metrics={"rsci": cancel.rsci},
        )
    )

    # 6. AFT-LDSC+ Dual-Ledger prospective-vs-retrospective silent merge trap
    aft_block = fit_aft_ldsc_rg(
        z1=z_null[:200],
        z2=z_null[:200],
        ld_scores=ld[:200],
        n1_total=n_vec[:200],
        n2_total=n_vec[:200],
        censoring_rate_1=0.3,
        censoring_rate_2=0.3,
        orientation_1=LedgerOrientation.PROSPECTIVE_HAZARD,
        orientation_2=LedgerOrientation.RETROSPECTIVE_ASCERTAINMENT,
        allow_cross_orientation_contrast=False,
    )
    cases.append(
        NegativeControlCase(
            name="aft_dual_ledger_merge_block",
            passed=bool((not aft_block.ok) and aft_block.has_flag("DUAL_LEDGER_ORIENTATION_CONFLICT")),
            sheet_id="Dual-Ledger-Temporal-A",
            detail=f"ok={aft_block.ok}, blocked={aft_block.has_flag('DUAL_LEDGER_ORIENTATION_CONFLICT')}",
            metrics={"blocked": 1.0 if not aft_block.ok else 0.0},
        )
    )

    # 7. PHBC Oai282-A scale conflation trap (Z_SCORE refused)
    phbc_block = fit_phbc_pleiotropy(
        h2_target=0.25,
        gcov_target_aux=np.array([0.08, 0.05]),
        gcov_aux_aux=np.array([[0.20, 0.05], [0.05, 0.18]]),
        aux_trait_names=("Aux1", "Aux2"),
        input_scale=EvidenceScale.Z_SCORE,
    )
    cases.append(
        NegativeControlCase(
            name="phbc_scale_conflation_block",
            passed=bool((not phbc_block.ok) and phbc_block.has_flag("SCALE_CONFLATION_BLOCKED")),
            sheet_id="Oai282-A",
            detail=f"ok={phbc_block.ok}, blocked={phbc_block.has_flag('SCALE_CONFLATION_BLOCKED')}",
            metrics={"blocked": 1.0 if not phbc_block.ok else 0.0},
        )
    )

    n_passed = sum(1 for c in cases if c.passed)
    return VPVNPBridge0Report(
        passed=bool(n_passed == len(cases)),
        n_passed=n_passed,
        n_total=len(cases),
        cases=tuple(cases),
    )
