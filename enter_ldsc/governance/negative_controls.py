"""Phase 5: VPVNP-Bridge-0 negative-control CI gate & Monte Carlo calibration harness (EL-024).

Upgraded for v2.0.0 (EL-024):
  - Expands VPVNP-Bridge-0 to 9 stress tests (adding J-PEP pure-null unbiasedness and
    signed allele-swap rg protection).
  - Adds `run_monte_carlo_calibration` computing Bias, RMSE, Empirical SD, Mean SE,
    SE ratio (Mean SE / Empirical SD), 95% CI coverage, Type I error rate, and exact
    Clopper-Pearson 95% upper bound `1 - 0.05**(1/n)` for zero-false-positive runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from enter_ldsc.io.harmonize import detect_allele_swaps, harmonize_trait_pair
from enter_ldsc.io.cbiit_compat import LDScoreTable, SumstatsTable
from enter_ldsc.pair.ldspec_cancel import relative_sign_cancellation_index
from enter_ldsc.pleiotropy.phbc_jpep import JPEPResult, fit_jpep_epigenomic_partition, fit_phbc_pleiotropy
from enter_ldsc.regress.segmented_ims import BaselineH2Result, ldsc_h2_baseline
from enter_ldsc.survival.aft_chrono import fit_aft_ldsc_rg
from enter_ldsc.types import EvidenceScale, LedgerOrientation, Lifted, PartitionConstraint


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


@dataclass(frozen=True)
class CalibrationSummary:
    """Monte Carlo calibration metrics for an estimator scenario (EL-024)."""

    scenario: str
    n_replicates: int
    true_value: float
    mean_estimate: float
    bias: float
    rmse: float
    empirical_sd: float
    mean_se: float
    se_ratio: float  # mean_se / empirical_sd; ideal ~ 1.0
    coverage_95: float
    false_positive_rate: float
    zero_fp_upper_bound_95: float  # exact binomial upper bound 1 - 0.05^(1/n) if 0 FPs
    calibrated: bool


def exact_zero_fp_upper_bound(n_replicates: int, alpha: float = 0.05) -> float:
    """Exact one-sided 1 - alpha binomial upper bound when 0 false positives occur in n runs."""
    if n_replicates <= 0:
        return 1.0
    return float(1.0 - (alpha ** (1.0 / float(n_replicates))))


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


def _unwrap_se(val: object) -> float:
    if isinstance(val, Lifted):
        return float(val.unwrap()) if val.is_observed else float("nan")
    return float(val)


def run_vpvnp_bridge0_suite(seed: int = 2026) -> VPVNPBridge0Report:
    """Execute all nine VPVNP-Bridge-0 negative-control calibration stress tests."""
    rng = np.random.default_rng(seed)
    cases: List[NegativeControlCase] = []

    m = 1200
    ld = rng.uniform(1.0, 20.0, size=m)
    n_vec = np.full(m, 50_000.0, dtype=np.float64)

    # 1. Pure-null trait: Z ~ N(0, 1) independent of LD
    z_null = rng.standard_normal(m)
    h2_null = ldsc_h2_baseline(z_null * z_null, ld, n_vec, m_total=float(m), n_blocks=60).value
    assert isinstance(h2_null, BaselineH2Result)
    se_null = _unwrap_se(h2_null.h2_se)
    z_stat_null = abs(h2_null.h2 / se_null) if se_null > 0 else float("inf")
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
    m_tot_sig = 100_000.0
    chi2_sig = rng.chisquare(df=1, size=m) * (1.0 + (n_vec * true_h2 / m_tot_sig) * ld)
    ld_perm = rng.permutation(ld)
    h2_perm = ldsc_h2_baseline(chi2_sig, ld_perm, n_vec, m_total=m_tot_sig, n_blocks=60).value
    assert isinstance(h2_perm, BaselineH2Result)
    se_perm = _unwrap_se(h2_perm.h2_se)
    z_stat_perm = abs(h2_perm.h2 / se_perm) if se_perm > 0 else float("inf")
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
    se_conf = _unwrap_se(h2_conf.h2_se)
    z_stat_conf = abs(h2_conf.h2 / se_conf) if se_conf > 0 else float("inf")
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
    z_loc[10] = -4.5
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
            passed=bool(cancel.classification == "OPPOSING_SIGN_PATTERN" and cancel.rsci > 0.9),
            sheet_id="P2-Rel-Cancel-ST",
            detail=f"RSCI={cancel.rsci:.3f}, Q={cancel.cochran_q:.1f}, class={cancel.classification}",
            metrics={"rsci": cancel.rsci, "cochran_q": cancel.cochran_q},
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

    # 8. EL-019: J-PEP pure-null unbiasedness (no positive-part clipping bias)
    ld_ann = np.column_stack([rng.uniform(1.0, 10.0, size=m), rng.uniform(1.0, 10.0, size=m)])
    jpep_null = fit_jpep_epigenomic_partition(
        chi2=z_null * z_null,
        ld_annotations=ld_ann,
        n_sample=n_vec,
        m_per_annotation=np.array([600.0, 600.0]),
        annotation_names=("AnnA", "AnnB"),
        constraint=PartitionConstraint.UNCONSTRAINED,
    ).value
    assert isinstance(jpep_null, JPEPResult)
    cases.append(
        NegativeControlCase(
            name="jpep_pure_null_unbiased",
            passed=bool(abs(jpep_null.total_partitioned_h2) < 0.08),
            sheet_id="Pos-Split-A",
            detail=f"J-PEP null total_h2={jpep_null.total_partitioned_h2:.4f}",
            metrics={"total_partitioned_h2": jpep_null.total_partitioned_h2},
        )
    )

    # 9. EL-001: Signed allele orientation flips swapped A1/A2 cleanly
    s1 = SumstatsTable(
        snp=("rs1", "rs2", "rs3"),
        a1=("A", "C", "G"),
        a2=("G", "T", "T"),
        z=tuple(Lifted.observed(v) for v in (2.0, -3.0, 1.5)),
        n=tuple(Lifted.observed(v) for v in (10000.0, 10000.0, 10000.0)),
        info=tuple(Lifted.observed(0.95) for _ in range(3)),
        eaf=tuple(Lifted.observed(0.30) for _ in range(3)),
    )
    s2 = SumstatsTable(
        snp=("rs1", "rs2", "rs3"),
        a1=("G", "T", "G"),
        a2=("A", "C", "T"),
        z=tuple(Lifted.observed(v) for v in (-2.0, 3.0, 1.5)),
        n=tuple(Lifted.observed(v) for v in (10000.0, 10000.0, 10000.0)),
        info=tuple(Lifted.observed(0.95) for _ in range(3)),
        eaf=tuple(Lifted.observed(0.30) for _ in range(3)),
    )
    ld_tbl = LDScoreTable(
        chrom=(1, 1, 1),
        snp=("rs1", "rs2", "rs3"),
        bp=(1000, 2000, 3000),
        cm=None,
        scores=np.array([[2.0], [3.0], [4.0]], dtype=np.float64),
        annotation_names=("L2",),
        m_total=np.array([3.0], dtype=np.float64),
    )
    hp = harmonize_trait_pair(s1, s2, ld_tbl).value
    assert hp is not None
    z2_aligned = hp.z2
    n_flipped = hp.alignment_report.n_swapped + hp.alignment_report.n_complement_swapped
    cases.append(
        NegativeControlCase(
            name="trait_pair_signed_allele_flip",
            passed=bool(np.allclose(z2_aligned, np.array([2.0, -3.0, 1.5]))),
            sheet_id="Oai290-A",
            detail=f"n_flipped={n_flipped}, aligned_z2={z2_aligned.tolist()}",
            metrics={"n_flipped": float(n_flipped)},
        )
    )

    n_passed = sum(1 for c in cases if c.passed)
    return VPVNPBridge0Report(
        passed=bool(n_passed == len(cases)),
        n_passed=n_passed,
        n_total=len(cases),
        cases=tuple(cases),
    )


def run_monte_carlo_calibration(
    n_replicates: int = 30,
    n_snps: int = 800,
    true_h2: float = 0.0,
    seed: int = 2026,
) -> CalibrationSummary:
    """Monte Carlo calibration harness reporting Bias, RMSE, SE ratio, Coverage, and FP bound (EL-024)."""
    rng = np.random.default_rng(seed)
    ld = rng.uniform(1.0, 15.0, size=n_snps)
    n_vec = np.full(n_snps, 40_000.0, dtype=np.float64)

    estimates: List[float] = []
    ses: List[float] = []
    covered = 0
    false_positives = 0

    for _ in range(n_replicates):
        expected_chi2 = 1.0 + (n_vec * true_h2 / float(n_snps)) * ld
        chi2 = rng.chisquare(df=1, size=n_snps) * expected_chi2
        res = ldsc_h2_baseline(chi2, ld, n_vec, m_total=float(n_snps), n_blocks=40).value
        assert isinstance(res, BaselineH2Result)
        est = float(res.h2)
        se = _unwrap_se(res.h2_se)
        estimates.append(est)
        ses.append(se)
        if np.isfinite(se) and se > 0.0:
            if abs(est - true_h2) <= 1.96 * se:
                covered += 1
            if true_h2 == 0.0 and abs(est / se) > 1.96:
                false_positives += 1

    est_arr = np.asarray(estimates, dtype=np.float64)
    se_arr = np.asarray(ses, dtype=np.float64)
    mean_est = float(np.mean(est_arr))
    bias = float(mean_est - true_h2)
    rmse = float(np.sqrt(np.mean((est_arr - true_h2) ** 2)))
    emp_sd = float(np.std(est_arr, ddof=1)) if n_replicates > 1 else 0.0
    fin_se = se_arr[np.isfinite(se_arr)]
    mean_se = float(np.mean(fin_se)) if fin_se.size else float('nan')
    se_ratio = float(mean_se / emp_sd) if emp_sd > 1e-12 else float("nan")
    cov95 = float(covered / max(n_replicates, 1))
    fp_rate = float(false_positives / max(n_replicates, 1))
    ub95 = exact_zero_fp_upper_bound(n_replicates)

    # Calibrated if bias is small, SE ratio is reasonable [0.6, 1.5], and coverage >= 0.80
    calibrated = bool(
        abs(bias) < max(0.05, 0.25 * max(abs(true_h2), 0.1))
        and (not np.isfinite(se_ratio) or (0.60 <= se_ratio <= 1.60))
        and cov95 >= 0.80
    )
    return CalibrationSummary(
        scenario=f"ldsc_h2_true_{true_h2:.2f}",
        n_replicates=n_replicates,
        true_value=float(true_h2),
        mean_estimate=mean_est,
        bias=bias,
        rmse=rmse,
        empirical_sd=emp_sd,
        mean_se=mean_se,
        se_ratio=se_ratio,
        coverage_95=cov95,
        false_positive_rate=fp_rate,
        zero_fp_upper_bound_95=ub95,
        calibrated=calibrated,
    )
