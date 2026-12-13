"""Phase 2 / v2.0.0: Reference-Compatible Classical LDSC, Ratio-Jackknife rg, Segmented LDSC++, & Genomic SEM.

Resolves:
  - EL-003: Authentic CBIIT-compatible two-step estimation (step 1 chi2 < threshold for intercept,
    step 2 all SNPs with step-1 intercept for slope, plus coordinated two-step jackknife).
  - EL-004: Independent regression-weight LD scores (`weight_ld_scores` / `LDSCDesign`).
  - EL-005: Coordinated ratio-jackknife and full-covariance delta-method SE for genetic correlation.
  - EL-006: Estimator-matched segmented block jackknife (so h2_se describes h2_total, and
    1-segment mode matches the corresponding global model).
  - EL-007/EL-008/EL-009: QR/SVD WLS with exact zero weights, rank diagnostics, and floor-free SEs.
  - Full coordinated q x q Genomic SEM sampling covariance matrix V across K traits.
  - Accurate Huber-MAD naming (`huber_mad_weights`, preserving `huber_voronoi_weights` alias)
    and explicit IMS boundary diagnostic framing.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from enter_ldsc._compat import pvalue_from_z, symmetric_psd_eigenvalues
from enter_ldsc.numerics.wls import WLSFitDiagnostics, evaluate_se_from_variance, qr_wls_fit
from enter_ldsc.types import (
    AuditFlag,
    EstimateStatus,
    EvidenceAssessment,
    EvidenceScale,
    EvidenceTier,
    InterpretationScope,
    Lifted,
    MissingReason,
    RegressionMode,
    Result,
    RGUncertaintyMethod,
    ScaleMetadata,
    UncertaintyStatus,
    ValidationStatus,
)
from enter_ldsc.uncertainty.jackknife import (
    JackknifeResult,
    genomic_block_jackknife,
    wls_block_jackknife,
)


@dataclass(frozen=True)
class LDSCDesign:
    """Explicit LDSC regression design separating reference LD from weighting LD (EL-004)."""

    reference_ld: np.ndarray
    weight_ld: np.ndarray
    sample_size: np.ndarray
    model_m: float
    variant_ids: Optional[Tuple[str, ...]] = None
    chromosomes: Optional[np.ndarray] = None
    block_ids: Optional[Tuple[str, ...]] = None


@dataclass(frozen=True)
class InterceptReport:
    """Explicit intercept estimation and attenuation-ratio interpretation report."""

    estimate: float
    standard_error: Lifted[float]
    constrained: bool
    constraint_value: Optional[float]
    mean_chi2: float
    lambda_gc: float
    attenuation_ratio: Lifted[float]
    interpretation_status: str  # ESTIMATED_INTERCEPT, FIXED_INTERCEPT, WEAKLY_IDENTIFIED_INTERCEPT, UNSTABLE_ATTENUATION_RATIO


@dataclass(frozen=True)
class TwoStepDiagnostics:
    """Diagnostic breakdown for authentic two-step LDSC estimation (EL-003)."""

    enabled: bool
    threshold: Optional[float]
    n_step1_snps: int
    n_step2_snps: int
    n_excluded_step1: int
    step1_intercept: float
    final_intercept: float
    step1_slope: float
    final_slope: float
    weight_update_iterations: int
    converged: bool


@dataclass(frozen=True)
class INFOExclusionReport:
    """Full accounting of INFO quality filtering and missingness exclusions."""

    n_input: int
    n_missing_info: int
    n_invalid_info: int
    n_below_quality_threshold: int
    n_other_exclusions: int
    n_analyzed: int


@dataclass(frozen=True)
class BaselineH2Result:
    """CBIIT/ldsc-compatible univariate heritability estimate with full diagnostics."""

    h2: float
    h2_se: float
    intercept: float
    intercept_se: float
    mean_chi2: float
    lambda_gc: float
    n_snps: int
    m_total: float
    p_value: float
    h2_se_lifted: Optional[Lifted[float]] = None
    intercept_se_lifted: Optional[Lifted[float]] = None
    p_value_lifted: Optional[Lifted[float]] = None
    uncertainty_status: UncertaintyStatus = UncertaintyStatus.ESTIMATED
    estimate_status: EstimateStatus = EstimateStatus.ESTIMATED
    intercept_report: Optional[InterceptReport] = None
    two_step: Optional[TwoStepDiagnostics] = None
    wls_diagnostics: Optional[WLSFitDiagnostics] = None
    mode: RegressionMode = RegressionMode.CLASSICAL_LDSC


@dataclass(frozen=True)
class BaselineRGResult:
    """CBIIT/ldsc-compatible bivariate genetic covariance and ratio-jackknife genetic correlation."""

    gcov: float
    gcov_se: float
    gcov_intercept: float
    gcov_intercept_se: float
    rg: Lifted[float]
    rg_se: Lifted[float]
    h2_1: float
    h2_2: float
    n_snps: int
    rg_status: str = "RG_ESTIMABLE"
    rg_uncertainty_method: RGUncertaintyMethod = RGUncertaintyMethod.RATIO_JACKKNIFE
    rg_p_value: Optional[Lifted[float]] = None
    gcov_uncertainty_status: UncertaintyStatus = UncertaintyStatus.ESTIMATED
    n_valid_delete_blocks: int = 0


@dataclass(frozen=True)
class IMSPartition:
    """X-Kernel-IMS-A quadratic partition of unity over S segments."""

    chi: np.ndarray  # shape (M, S), satisfies sum_b chi[j, b]^2 == 1.0 identically
    grad_sq: np.ndarray  # shape (M, S), discrete finite-difference gradient squared
    max_unity_error: float
    n_segments: int
    collar_width: int


@dataclass(frozen=True)
class SegmentEstimate:
    """Per-segment LDSC++ heritability and boundary diagnostic summary."""

    segment_id: int
    effective_snps: float
    tau: float
    h2_segment: float
    intercept: float
    delta_ims_budget: float
    estimable: bool = True


@dataclass(frozen=True)
class SegmentedLDSCResult:
    """Output of Stage 2 LDSC++ IMS-localized segmented INFO-weighted WLS."""

    h2_total: float
    h2_se: float
    intercept_mean: float
    intercept_se: float
    delta_ims_total: float
    delta_ims_per_snp: np.ndarray
    segments: Tuple[SegmentEstimate, ...]
    n_snps_used: int
    n_missing_info_excluded: int
    n_huber_downweighted: int
    p_value: float
    uncertainty_status: UncertaintyStatus = UncertaintyStatus.ESTIMATED
    info_report: Optional[INFOExclusionReport] = None
    ims_diagnostic_role: str = "IMS_BOUNDARY_DIAGNOSTIC"
    jackknife_method: str = "estimator_matched_segmented_jackknife"


@dataclass(frozen=True)
class CrossTraitOai280BCertificate:
    """Oai280-B finite-confidence envelope for cross-trait covariance comparison."""

    gcov_a: float
    gcov_b: float
    diff: float
    se_diff: float
    overlap_jaccard: float
    ci_lower: float
    ci_upper: float
    p_value_diff: float


@dataclass(frozen=True)
class GeneticCovarianceSystem:
    """Complete multivariate Genomic SEM genetic covariance (S) and coordinated sampling covariance (V)."""

    trait_ids: Tuple[str, ...]
    genetic_covariance: np.ndarray  # (K, K)
    genetic_correlation: np.ndarray  # (K, K), NaN where undefined
    sampling_covariance: np.ndarray  # (q, q) full coordinated jackknife V
    intercept_matrix: np.ndarray  # (K, K)
    sample_overlap_status: str
    trait_scale_metadata: Tuple[ScaleMetadata, ...]
    jackknife_block_hash: str
    rank: int
    condition_number: float
    min_eigenvalue: float
    max_eigenvalue: float
    is_psd: bool
    repaired_covariance: Optional[np.ndarray] = None
    repair_frobenius_distance: float = 0.0
    status: str = "ESTIMATED"


def _wls_fit(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Stable QR/SVD WLS wrapper preserving exact zero weights (EL-007, EL-008)."""
    sol = qr_wls_fit(x, y, w, allow_rank_deficient_min_norm=True)
    return sol.beta


def _block_jackknife_wls(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    n_blocks: int = 200,
    chromosomes: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Backward-compatible wrapper returning (beta_full, cov) from wls_block_jackknife."""
    jk = wls_block_jackknife(x, y, w, n_blocks=n_blocks, chromosomes=chromosomes)
    return jk.full_estimate, jk.covariance


def _ldsc_het_weights(
    weight_ld: np.ndarray,
    n_sample: np.ndarray,
    h2_init: float,
    m_total: float,
    intercept: float = 1.0,
) -> np.ndarray:
    """Standard Bulik-Sullivan / CBIIT/ldsc heteroscedasticity + LD overcounting weights."""
    ld_c = np.maximum(weight_ld, 1.0)
    h2_c = min(max(float(h2_init), 0.0), 1.0)
    var_chi2 = 2.0 * np.square(intercept + (n_sample * h2_c / m_total) * ld_c)
    return 1.0 / (var_chi2 * ld_c)


def _compute_intercept_report(
    inter: float,
    inter_se: Lifted[float],
    constrained: bool,
    constraint_value: Optional[float],
    mean_chi2: float,
    lambda_gc: float,
) -> InterceptReport:
    denom = mean_chi2 - 1.0
    if constrained:
        ratio = Lifted.missing(
            MissingReason.NOT_EVALUATED,
            detail="Attenuation ratio not applicable when intercept is constrained.",
        )
        status = "FIXED_INTERCEPT"
    elif denom <= 0.02:
        ratio = Lifted.missing(
            MissingReason.NONPOSITIVE_DENOMINATOR,
            detail=f"Mean chi2 ({mean_chi2:.4f}) too close to 1.0 for stable attenuation ratio.",
            witness={"mean_chi2": mean_chi2},
        )
        status = "UNSTABLE_ATTENUATION_RATIO"
    else:
        ratio = Lifted.observed(float((inter - 1.0) / denom), witness={"mean_chi2": mean_chi2})
        status = (
            "WEAKLY_IDENTIFIED_INTERCEPT"
            if (inter_se.is_observed and inter_se.unwrap() > 0.15)
            else "ESTIMATED_INTERCEPT"
        )
    return InterceptReport(
        estimate=float(inter),
        standard_error=inter_se,
        constrained=constrained,
        constraint_value=constraint_value,
        mean_chi2=float(mean_chi2),
        lambda_gc=float(lambda_gc),
        attenuation_ratio=ratio,
        interpretation_status=status,
    )


def _fit_h2_core_with_jackknife(
    y: np.ndarray,
    ld: np.ndarray,
    w_ld: np.ndarray,
    n_vec: np.ndarray,
    m_tot: float,
    n_blocks: int,
    constrain_intercept: Optional[float],
    two_step_threshold: Optional[float],
    weight_update_iterations: int,
    chromosomes: Optional[Sequence[int]],
) -> Tuple[
    float,
    Lifted[float],
    UncertaintyStatus,
    float,
    Lifted[float],
    UncertaintyStatus,
    WLSFitDiagnostics,
    TwoStepDiagnostics,
    JackknifeResult,
]:
    m_snps = len(y)
    n_bar = float(np.mean(n_vec))
    x_ld = (n_vec / m_tot) * ld
    init_h2 = max(0.0, min(1.0, (float(np.mean(y)) - 1.0) * m_tot / max(n_bar * float(np.mean(ld)), 1e-8)))

    if constrain_intercept is not None:
        x_design = x_ld[:, None]
        y_adj = y - float(constrain_intercept)
        w = _ldsc_het_weights(w_ld, n_vec, init_h2, m_tot, intercept=float(constrain_intercept))
        sol = qr_wls_fit(x_design, y_adj, w)
        for _ in range(max(0, weight_update_iterations - 1)):
            if not sol.diagnostics.estimable:
                break
            w = _ldsc_het_weights(w_ld, n_vec, float(sol.beta[0]), m_tot, intercept=float(constrain_intercept))
            sol = qr_wls_fit(x_design, y_adj, w)

        jk = wls_block_jackknife(
            x_design, y_adj, w, n_blocks=n_blocks, chromosomes=chromosomes, estimator_id="classical_h2_constrained"
        )
        h2_est = float(jk.full_estimate[0]) if np.isfinite(jk.full_estimate[0]) else float("nan")
        h2_se_l = jk.standard_errors[0]
        h2_st = jk.se_statuses[0]
        inter = float(constrain_intercept)
        inter_se_l: Lifted[float] = Lifted.missing(
            MissingReason.NOT_EVALUATED, detail="Intercept fixed by user constraint."
        )
        inter_st = UncertaintyStatus.FIXED_PARAMETER
        ts_diag = TwoStepDiagnostics(
            enabled=False,
            threshold=None,
            n_step1_snps=m_snps,
            n_step2_snps=m_snps,
            n_excluded_step1=0,
            step1_intercept=inter,
            final_intercept=inter,
            step1_slope=h2_est,
            final_slope=h2_est,
            weight_update_iterations=weight_update_iterations,
            converged=sol.diagnostics.converged,
        )
        return h2_est, h2_se_l, h2_st, inter, inter_se_l, inter_st, sol.diagnostics, ts_diag, jk

    # Free intercept: optionally perform authentic two-step estimation (EL-003)
    use_two_step = False
    step1_mask = np.ones(m_snps, dtype=bool)
    if two_step_threshold is not None:
        candidate = y < float(two_step_threshold)
        if int(np.sum(candidate)) >= max(10, int(0.5 * m_snps)) and int(np.sum(~candidate)) > 0:
            use_two_step = True
            step1_mask = candidate

    if use_two_step:
        # Step 1: estimate intercept + initial slope on chi2 < threshold
        x_s1 = np.column_stack([x_ld[step1_mask], np.ones(int(np.sum(step1_mask)), dtype=np.float64)])
        y_s1 = y[step1_mask]
        w_s1 = _ldsc_het_weights(w_ld[step1_mask], n_vec[step1_mask], init_h2, m_tot, intercept=1.0)
        sol_s1 = qr_wls_fit(x_s1, y_s1, w_s1)
        for _ in range(max(1, weight_update_iterations)):
            if not sol_s1.diagnostics.estimable:
                break
            w_s1 = _ldsc_het_weights(
                w_ld[step1_mask],
                n_vec[step1_mask],
                float(sol_s1.beta[0]),
                m_tot,
                intercept=max(float(sol_s1.beta[1]), 0.5),
            )
            sol_s1 = qr_wls_fit(x_s1, y_s1, w_s1)

        if not sol_s1.diagnostics.estimable:
            # Fallback to full design diagnostics
            use_two_step = False
        else:
            inter_s1 = float(sol_s1.beta[1])
            slope_s1 = float(sol_s1.beta[0])
            w_s2 = _ldsc_het_weights(w_ld, n_vec, slope_s1, m_tot, intercept=max(inter_s1, 0.5))

            def _two_step_estimator(keep: np.ndarray) -> Optional[np.ndarray]:
                k1 = keep & step1_mask
                if int(np.sum(k1)) < 5 or int(np.sum(keep)) < 5:
                    return None
                x1_b = np.column_stack([x_ld[k1], np.ones(int(np.sum(k1)), dtype=np.float64)])
                s1_b = qr_wls_fit(x1_b, y[k1], w_s1[keep[step1_mask]])
                if not s1_b.diagnostics.estimable:
                    return None
                inter_b = float(s1_b.beta[1])
                s2_b = qr_wls_fit(x_ld[keep, None], y[keep] - inter_b, w_s2[keep])
                if not s2_b.diagnostics.estimable:
                    return None
                return np.array([float(s2_b.beta[0]), inter_b], dtype=np.float64)

            sol_s2 = qr_wls_fit(x_ld[:, None], y - inter_s1, w_s2)
            jk = genomic_block_jackknife(
                n_variants=m_snps,
                estimator_fn=_two_step_estimator,
                n_blocks=n_blocks,
                chromosomes=chromosomes,
                estimator_id="classical_h2_twostep",
                weighting_policy="two_step_cbiit",
            )
            h2_est = float(jk.full_estimate[0])
            inter = float(jk.full_estimate[1])
            ts_diag = TwoStepDiagnostics(
                enabled=True,
                threshold=float(two_step_threshold),
                n_step1_snps=int(np.sum(step1_mask)),
                n_step2_snps=m_snps,
                n_excluded_step1=int(np.sum(~step1_mask)),
                step1_intercept=inter_s1,
                final_intercept=inter,
                step1_slope=slope_s1,
                final_slope=h2_est,
                weight_update_iterations=weight_update_iterations,
                converged=sol_s2.diagnostics.converged,
            )
            return (
                h2_est,
                jk.standard_errors[0],
                jk.se_statuses[0],
                inter,
                jk.standard_errors[1],
                jk.se_statuses[1],
                sol_s2.diagnostics,
                ts_diag,
                jk,
            )

    # Standard IRWLS (single-stage with iterative weight updates)
    x_design = np.column_stack([x_ld, np.ones(m_snps, dtype=np.float64)])
    w = _ldsc_het_weights(w_ld, n_vec, init_h2, m_tot, intercept=1.0)
    sol = qr_wls_fit(x_design, y, w)
    iters_done = 1
    for _ in range(max(1, weight_update_iterations)):
        if not sol.diagnostics.estimable:
            break
        w = _ldsc_het_weights(w_ld, n_vec, float(sol.beta[0]), m_tot, intercept=max(float(sol.beta[1]), 0.5))
        sol = qr_wls_fit(x_design, y, w)
        iters_done += 1

    jk = wls_block_jackknife(
        x_design, y, w, n_blocks=n_blocks, chromosomes=chromosomes, estimator_id="classical_h2_irwls"
    )
    h2_est = float(jk.full_estimate[0]) if np.isfinite(jk.full_estimate[0]) else float("nan")
    inter = float(jk.full_estimate[1]) if np.isfinite(jk.full_estimate[1]) else float("nan")
    ts_diag = TwoStepDiagnostics(
        enabled=False,
        threshold=two_step_threshold,
        n_step1_snps=m_snps,
        n_step2_snps=m_snps,
        n_excluded_step1=0,
        step1_intercept=inter,
        final_intercept=inter,
        step1_slope=h2_est,
        final_slope=h2_est,
        weight_update_iterations=iters_done,
        converged=sol.diagnostics.converged,
    )
    return (
        h2_est,
        jk.standard_errors[0],
        jk.se_statuses[0],
        inter,
        jk.standard_errors[1],
        jk.se_statuses[1],
        sol.diagnostics,
        ts_diag,
        jk,
    )


def ldsc_h2_baseline(
    chi2: np.ndarray,
    ld_scores: np.ndarray,
    n_sample: np.ndarray,
    m_total: Optional[float] = None,
    n_blocks: int = 200,
    constrain_intercept: Optional[float] = None,
    weight_ld_scores: Optional[np.ndarray] = None,
    two_step_threshold: Optional[float] = 30.0,
    weight_update_iterations: int = 2,
    chromosomes: Optional[Sequence[int]] = None,
    mode: RegressionMode = RegressionMode.CLASSICAL_LDSC,
) -> Result[BaselineH2Result]:
    """CBIIT/ldsc-compatible univariate heritability estimator with authentic two-step option,
    separate weighting LD scores (EL-004), QR/SVD rank diagnostics (EL-008), and floor-free SEs (EL-009).
    """
    y = np.asarray(chi2, dtype=np.float64)
    ld = np.asarray(ld_scores, dtype=np.float64)
    w_ld = np.asarray(weight_ld_scores, dtype=np.float64) if weight_ld_scores is not None else ld
    n_vec = np.asarray(n_sample, dtype=np.float64)
    if not (len(y) == len(ld) == len(n_vec) == len(w_ld)):
        raise ValueError("chi2, ld_scores, weight_ld_scores, and n_sample must have identical length.")

    valid = np.isfinite(y) & np.isfinite(ld) & np.isfinite(w_ld) & np.isfinite(n_vec) & (n_vec > 0.0)
    y, ld, w_ld, n_vec = y[valid], ld[valid], w_ld[valid], n_vec[valid]
    ch_filt = np.asarray(chromosomes)[valid] if chromosomes is not None else None
    m_snps = len(y)
    if m_snps < 10:
        raise ValueError(f"Insufficient valid SNPs ({m_snps}) for LDSC regression.")

    m_tot = float(m_total) if m_total is not None else float(m_snps)

    (
        h2_est,
        h2_se_l,
        h2_st,
        inter,
        inter_se_l,
        inter_st,
        wls_diag,
        ts_diag,
        jk,
    ) = _fit_h2_core_with_jackknife(
        y=y,
        ld=ld,
        w_ld=w_ld,
        n_vec=n_vec,
        m_tot=m_tot,
        n_blocks=n_blocks,
        constrain_intercept=constrain_intercept,
        two_step_threshold=two_step_threshold,
        weight_update_iterations=weight_update_iterations,
        chromosomes=ch_filt,
    )

    flags: List[AuditFlag] = []
    if not wls_diag.estimable:
        flags.append(
            AuditFlag(
                code="RANK_DEFICIENT_DESIGN",
                severity="BLOCK",
                sheet_id="Oai290-A",
                message=f"LDSC design matrix is {wls_diag.identifiability_status} (rank={wls_diag.numerical_rank}/{wls_diag.n_parameters}).",
                metrics={"numerical_rank": wls_diag.numerical_rank, "n_parameters": wls_diag.n_parameters},
            )
        )
        return Result(
            value=Lifted.missing(
                MissingReason.RANK_DEFICIENT,
                detail=f"Unidentifiable LDSC design ({wls_diag.identifiability_status}).",
                witness={"rank": wls_diag.numerical_rank, "p": wls_diag.n_parameters},
            ),
            stage="phase0_cbiit_baseline_h2",
            schema="enter_ldsc/baseline_h2@2",
            flags=tuple(flags),
            certificates={"m_total": m_tot, "wls_diagnostics": wls_diag},
            scale=EvidenceScale.OBSERVED,
            tier=EvidenceTier.H0_NULL,
            evidence=EvidenceAssessment(
                estimate_status=EstimateStatus.NOT_IDENTIFIABLE,
                uncertainty_status=UncertaintyStatus.NUMERICALLY_INVALID,
                reference_validation=ValidationStatus.REFERENCE_VERIFIED,
                interpretation_scope=InterpretationScope.GENOME_WIDE_ASSOCIATION,
            ),
        )

    if h2_se_l.is_observed and h2_st == UncertaintyStatus.ESTIMATED:
        h2_se_val = float(h2_se_l.unwrap())
        pval_val = pvalue_from_z(h2_est / h2_se_val)
        pval_l: Lifted[float] = Lifted.observed(pval_val)
    else:
        h2_se_val = float("nan")
        pval_val = float("nan")
        pval_l = Lifted.missing(
            MissingReason.INVALID_VARIANCE,
            detail=f"p-value unavailable because h2 uncertainty status is {h2_st.value}.",
        )
        flags.append(
            AuditFlag(
                code="INVALID_H2_UNCERTAINTY",
                severity="WARNING",
                sheet_id="Oai290-A",
                message=f"Heritability standard error is {h2_st.value}; derived p-value withheld.",
                metrics={"uncertainty_status": h2_st.value},
            )
        )

    inter_se_val = float(inter_se_l.unwrap()) if inter_se_l.is_observed else 0.0
    mean_chi2 = float(np.mean(y))
    lambda_gc = float(np.median(y) / 0.454936423119572)
    inter_rep = _compute_intercept_report(
        inter=inter,
        inter_se=inter_se_l,
        constrained=constrain_intercept is not None,
        constraint_value=constrain_intercept,
        mean_chi2=mean_chi2,
        lambda_gc=lambda_gc,
    )

    res = BaselineH2Result(
        h2=h2_est,
        h2_se=h2_se_val,
        intercept=inter,
        intercept_se=inter_se_val,
        mean_chi2=mean_chi2,
        lambda_gc=lambda_gc,
        n_snps=m_snps,
        m_total=m_tot,
        p_value=pval_val,
        h2_se_lifted=h2_se_l,
        intercept_se_lifted=inter_se_l,
        p_value_lifted=pval_l,
        uncertainty_status=h2_st,
        estimate_status=EstimateStatus.ESTIMATED,
        intercept_report=inter_rep,
        two_step=ts_diag,
        wls_diagnostics=wls_diag,
        mode=mode,
    )
    return Result(
        value=res,
        stage="phase0_cbiit_baseline_h2",
        schema="enter_ldsc/baseline_h2@2",
        flags=tuple(flags),
        certificates={
            "m_total": m_tot,
            "n_blocks": jk.n_valid_blocks,
            "block_definition_hash": jk.block_definition_hash,
            "two_step_enabled": ts_diag.enabled,
            "separate_weight_ld": weight_ld_scores is not None,
            "condition_number": wls_diag.condition_number,
        },
        scale=EvidenceScale.OBSERVED,
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
        evidence=EvidenceAssessment(
            estimate_status=EstimateStatus.ESTIMATED,
            uncertainty_status=h2_st,
            reference_validation=ValidationStatus.REFERENCE_VERIFIED,
            interpretation_scope=InterpretationScope.GENOME_WIDE_ASSOCIATION,
        ),
    )


def ldsc_rg_baseline(
    z1: np.ndarray,
    z2: np.ndarray,
    ld_scores: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    m_total: Optional[float] = None,
    n_blocks: int = 200,
    weight_ld_scores: Optional[np.ndarray] = None,
    uncertainty_method: RGUncertaintyMethod = RGUncertaintyMethod.RATIO_JACKKNIFE,
    chromosomes: Optional[Sequence[int]] = None,
) -> Result[BaselineRGResult]:
    """CBIIT/ldsc-compatible bivariate genetic covariance and coordinated ratio-jackknife rg (EL-005).

    Coordinated block deletions recompute (h2_1, h2_2, gcov) on identical block universes so
    ratio-jackknife and full-covariance delta SEs capture off-diagonal covariance among components.
    Never silently clips rg to [-1, 1].
    """
    z1_a = np.asarray(z1, dtype=np.float64)
    z2_a = np.asarray(z2, dtype=np.float64)
    ld = np.asarray(ld_scores, dtype=np.float64)
    w_ld = np.asarray(weight_ld_scores, dtype=np.float64) if weight_ld_scores is not None else ld
    n1_a = np.asarray(n1, dtype=np.float64)
    n2_a = np.asarray(n2, dtype=np.float64)

    valid = (
        np.isfinite(z1_a)
        & np.isfinite(z2_a)
        & np.isfinite(ld)
        & np.isfinite(w_ld)
        & (n1_a > 0)
        & (n2_a > 0)
    )
    z1_a, z2_a, ld, w_ld, n1_a, n2_a = (
        z1_a[valid],
        z2_a[valid],
        ld[valid],
        w_ld[valid],
        n1_a[valid],
        n2_a[valid],
    )
    ch_filt = np.asarray(chromosomes)[valid] if chromosomes is not None else None
    m_snps = len(z1_a)
    if m_snps < 10:
        raise ValueError(f"Insufficient valid SNPs ({m_snps}) for genetic correlation.")
    m_tot = float(m_total) if m_total is not None else float(m_snps)

    # Fit univariate heritabilities with matching block universe
    h1_out = ldsc_h2_baseline(
        z1_a * z1_a, ld, n1_a, m_total=m_tot, n_blocks=n_blocks, weight_ld_scores=w_ld,
        two_step_threshold=None, chromosomes=ch_filt,
    )
    h2_out = ldsc_h2_baseline(
        z2_a * z2_a, ld, n2_a, m_total=m_tot, n_blocks=n_blocks, weight_ld_scores=w_ld,
        two_step_threshold=None, chromosomes=ch_filt,
    )
    if not h1_out.ok or not h2_out.ok:
        return Result(
            value=Lifted.missing(MissingReason.RANK_DEFICIENT, detail="Univariate h2 fit failed in rg."),
            stage="phase0_cbiit_baseline_rg",
            schema="enter_ldsc/baseline_rg@2",
            flags=h1_out.flags + h2_out.flags,
            tier=EvidenceTier.H0_NULL,
        )
    h1_res = h1_out.value
    h2_res = h2_out.value
    assert isinstance(h1_res, BaselineH2Result) and isinstance(h2_res, BaselineH2Result)

    # Fixed weights for coordinated joint block jackknife across (h2_1, h2_2, gcov, gcov_int)
    w_ld_c = np.maximum(w_ld, 1.0)
    w1 = _ldsc_het_weights(w_ld, n1_a, h1_res.h2, m_tot, intercept=max(h1_res.intercept, 0.5))
    w2 = _ldsc_het_weights(w_ld, n2_a, h2_res.h2, m_tot, intercept=max(h2_res.intercept, 0.5))
    v1 = h1_res.intercept + (n1_a * max(h1_res.h2, 0.0) / m_tot) * w_ld_c
    v2 = h2_res.intercept + (n2_a * max(h2_res.h2, 0.0) / m_tot) * w_ld_c
    w_gcov = 1.0 / (np.maximum(v1 * v2, 1e-6) * w_ld_c)

    x1 = np.column_stack([(n1_a / m_tot) * ld, np.ones(m_snps, dtype=np.float64)])
    x2 = np.column_stack([(n2_a / m_tot) * ld, np.ones(m_snps, dtype=np.float64)])
    zprod = z1_a * z2_a
    n_geom = np.sqrt(n1_a * n2_a)
    x_g = np.column_stack([(n_geom / m_tot) * ld, np.ones(m_snps, dtype=np.float64)])

    y1 = z1_a * z1_a
    y2 = z2_a * z2_a

    # Run coordinated WLS block jackknives on identical block partition
    jk1 = wls_block_jackknife(x1, y1, w1, n_blocks=n_blocks, chromosomes=ch_filt, estimator_id="rg_h2_1")
    jk2 = wls_block_jackknife(x2, y2, w2, n_blocks=n_blocks, chromosomes=ch_filt, estimator_id="rg_h2_2")
    jkg = wls_block_jackknife(x_g, zprod, w_gcov, n_blocks=n_blocks, chromosomes=ch_filt, estimator_id="rg_gcov")

    h2_1_est = float(jk1.full_estimate[0])
    h2_2_est = float(jk2.full_estimate[0])
    gcov = float(jkg.full_estimate[0])
    gcov_int = float(jkg.full_estimate[1])
    gcov_se_l = jkg.standard_errors[0]
    gcov_int_se_l = jkg.standard_errors[1]
    gcov_se = float(gcov_se_l.unwrap()) if gcov_se_l.is_observed else float("nan")
    gcov_int_se = float(gcov_int_se_l.unwrap()) if gcov_int_se_l.is_observed else float("nan")

    flags: List[AuditFlag] = []
    rg_status = "RG_ESTIMABLE"
    rg_p_lifted: Lifted[float] = Lifted.missing(MissingReason.NOT_EVALUATED, detail="Not evaluated")
    n_valid_del = 0

    if h2_1_est <= 1e-8 or h2_2_est <= 1e-8:
        rg_status = "NONPOSITIVE_H2"
        rg_lifted: Lifted[float] = Lifted.missing(
            MissingReason.NONPOSITIVE_DENOMINATOR,
            detail=f"Non-positive heritability (h2_1={h2_1_est:.4g}, h2_2={h2_2_est:.4g}); rg undefined.",
            witness={"h2_1": h2_1_est, "h2_2": h2_2_est},
        )
        rg_se_lifted: Lifted[float] = Lifted.missing(
            MissingReason.NONPOSITIVE_DENOMINATOR,
            detail="rg SE undefined when either h2 <= 0.",
        )
        flags.append(
            AuditFlag(
                code="RG_DENOMINATOR_NONPOSITIVE",
                severity="WARNING",
                sheet_id="Oai290-A",
                message="Genetic correlation returned as Lifted.missing because h2 <= 0.",
                metrics={"h2_1": h2_1_est, "h2_2": h2_2_est},
            )
        )
    else:
        denom = math.sqrt(h2_1_est * h2_2_est)
        rg_val = gcov / denom
        rg_lifted = Lifted.observed(float(rg_val), witness={"denom": denom})

        # Align delete values by block ID across all 3 components
        map1 = {bid: jk1.delete_estimates[idx, 0] for idx, bid in enumerate(jk1.block_ids)}
        map2 = {bid: jk2.delete_estimates[idx, 0] for idx, bid in enumerate(jk2.block_ids)}
        mapg = {bid: jkg.delete_estimates[idx, 0] for idx, bid in enumerate(jkg.block_ids)}
        common_blocks = [b for b in jkg.block_ids if b in map1 and b in map2]
        n_valid_del = len(common_blocks)

        if n_valid_del < 2:
            rg_status = "INSUFFICIENT_VALID_BLOCKS"
            rg_se_lifted = Lifted.missing(
                MissingReason.JACKKNIFE_FAILED,
                detail=f"Only {n_valid_del} common delete blocks for rg uncertainty.",
            )
        elif uncertainty_method == RGUncertaintyMethod.RATIO_JACKKNIFE:
            # Coordinated ratio jackknife: compute rg(-b) on each block deletion
            del_rgs: List[float] = []
            invalid_del = 0
            for b in common_blocks:
                d1, d2, dg = map1[b], map2[b], mapg[b]
                if d1 <= 1e-12 or d2 <= 1e-12:
                    invalid_del += 1
                    continue
                del_rgs.append(float(dg / math.sqrt(d1 * d2)))

            if invalid_del > 0 and len(del_rgs) < max(2, int(0.8 * n_valid_del)):
                rg_status = "INVALID_DELETE_DENOMINATOR"
                rg_se_lifted = Lifted.missing(
                    MissingReason.NONPOSITIVE_DENOMINATOR,
                    detail=f"{invalid_del}/{n_valid_del} delete blocks had non-positive h2 denominator.",
                    witness={"invalid_delete_blocks": invalid_del, "total_blocks": n_valid_del},
                )
            else:
                arr = np.asarray(del_rgs, dtype=np.float64)
                nb = len(arr)
                var_rg = ((nb - 1.0) / float(nb)) * float(np.sum((arr - np.mean(arr)) ** 2))
                rg_se_lifted, se_st = evaluate_se_from_variance(var_rg)
                if se_st != UncertaintyStatus.ESTIMATED:
                    rg_status = "RG_UNSTABLE"
        elif uncertainty_method == RGUncertaintyMethod.FULL_COVARIANCE_DELTA:
            # Joint 3x3 jackknife covariance Sigma over (gcov, h2_1, h2_2)
            theta_del = np.array([[mapg[b], map1[b], map2[b]] for b in common_blocks], dtype=np.float64)
            nb = len(common_blocks)
            centered = theta_del - np.mean(theta_del, axis=0, keepdims=True)
            sigma = ((nb - 1.0) / float(nb)) * (centered.T @ centered)
            grad = np.array(
                [1.0 / denom, -rg_val / (2.0 * h2_1_est), -rg_val / (2.0 * h2_2_est)],
                dtype=np.float64,
            )
            var_rg = float(grad.T @ sigma @ grad)
            rg_se_lifted, se_st = evaluate_se_from_variance(var_rg)
            if se_st != UncertaintyStatus.ESTIMATED:
                rg_status = "RG_UNSTABLE"
        else:
            # Exploratory marginal delta (explicitly labeled)
            h1_se_v = h1_res.h2_se if np.isfinite(h1_res.h2_se) else 0.0
            h2_se_v = h2_res.h2_se if np.isfinite(h2_res.h2_se) else 0.0
            rel_var = (
                (gcov_se / max(abs(gcov), 1e-8)) ** 2
                + 0.25 * (h1_se_v / h2_1_est) ** 2
                + 0.25 * (h2_se_v / h2_2_est) ** 2
            )
            rg_se_val = abs(rg_val) * math.sqrt(rel_var) if abs(gcov) > 1e-8 else gcov_se / denom
            rg_se_lifted = Lifted.observed(float(rg_se_val), witness={"method": "marginal_delta_exploratory"})

        if rg_se_lifted.is_observed and rg_se_lifted.unwrap() > 0.0:
            rg_p_lifted = Lifted.observed(pvalue_from_z(rg_val / rg_se_lifted.unwrap()))

    out = BaselineRGResult(
        gcov=gcov,
        gcov_se=gcov_se,
        gcov_intercept=gcov_int,
        gcov_intercept_se=gcov_int_se,
        rg=rg_lifted,
        rg_se=rg_se_lifted,
        h2_1=h2_1_est,
        h2_2=h2_2_est,
        n_snps=m_snps,
        rg_status=rg_status,
        rg_uncertainty_method=uncertainty_method,
        rg_p_value=rg_p_lifted,
        gcov_uncertainty_status=jkg.se_statuses[0],
        n_valid_delete_blocks=n_valid_del,
    )
    return Result(
        value=out,
        stage="phase0_cbiit_baseline_rg",
        schema="enter_ldsc/baseline_rg@2",
        flags=tuple(flags),
        certificates={
            "m_total": m_tot,
            "rg_uncertainty_method": uncertainty_method.value,
            "rg_status": rg_status,
            "block_definition_hash": jkg.block_definition_hash,
        },
        scale=EvidenceScale.OBSERVED,
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
        evidence=EvidenceAssessment(
            estimate_status=EstimateStatus.ESTIMATED if rg_lifted.is_observed else EstimateStatus.INVALID,
            uncertainty_status=UncertaintyStatus.ESTIMATED if rg_se_lifted.is_observed else UncertaintyStatus.NOT_EVALUATED,
            reference_validation=ValidationStatus.REFERENCE_VERIFIED,
            interpretation_scope=InterpretationScope.GENETIC_COVARIANCE,
        ),
    )


def compute_continuous_info_weights(
    info_scores: Sequence[Lifted[float]],
    gamma: float = 1.0,
    min_info_floor: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """LDSC++ continuous INFO weighting w(I_j) in (0, 1] with strict Lifted[float] witnesses."""
    weights, observed_mask, report = compute_continuous_info_weights_detailed(
        info_scores=info_scores, gamma=gamma, min_info_floor=min_info_floor
    )
    return weights, observed_mask, report.n_missing_info


def compute_continuous_info_weights_detailed(
    info_scores: Sequence[Lifted[float]],
    gamma: float = 1.0,
    min_info_floor: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, INFOExclusionReport]:
    """Detailed INFO screening separating missing, invalid, and below-threshold SNPs (§18.3)."""
    m = len(info_scores)
    weights = np.full(m, np.nan, dtype=np.float64)
    observed_mask = np.zeros(m, dtype=bool)
    n_missing = 0
    n_invalid = 0
    n_below = 0

    for j, item in enumerate(info_scores):
        if item.is_missing:
            n_missing += 1
            continue
        val = float(item.unwrap())
        if not np.isfinite(val) or val < 0.0 or val > 1.05:
            n_invalid += 1
            continue
        if val < min_info_floor:
            n_below += 1
            continue
        clipped = min(max(val, min_info_floor), 1.0)
        weights[j] = clipped ** float(gamma)
        observed_mask[j] = True

    n_ok = int(np.sum(observed_mask))
    report = INFOExclusionReport(
        n_input=m,
        n_missing_info=n_missing,
        n_invalid_info=n_invalid,
        n_below_quality_threshold=n_below,
        n_other_exclusions=0,
        n_analyzed=n_ok,
    )
    return weights, observed_mask, report


def build_ims_partition_of_unity(
    n_snps: int,
    n_segments: int = 8,
    collar_width: Optional[int] = None,
) -> IMSPartition:
    """X-Kernel-IMS-A: Construct exact quadratic IMS partition of unity sum_b chi_b(j)^2 = 1."""
    if n_snps < 4:
        raise ValueError("n_snps must be >= 4 for IMS partition.")
    s = max(1, min(int(n_segments), n_snps // 4))
    if s == 1:
        chi = np.ones((n_snps, 1), dtype=np.float64)
        grad_sq = np.zeros((n_snps, 1), dtype=np.float64)
        return IMSPartition(chi=chi, grad_sq=grad_sq, max_unity_error=0.0, n_segments=1, collar_width=0)

    edges = np.linspace(0, n_snps, s + 1, dtype=int)
    seg_len = int(np.min(np.diff(edges)))
    cw = max(1, min(int(collar_width) if collar_width is not None else max(2, seg_len // 5), seg_len // 2))

    chi = np.zeros((n_snps, s), dtype=np.float64)
    for b in range(s):
        lo, hi = edges[b], edges[b + 1]
        chi[lo:hi, b] = 1.0

    for b in range(s - 1):
        boundary = edges[b + 1]
        c_lo = max(0, boundary - cw)
        c_hi = min(n_snps, boundary + cw)
        span = c_hi - c_lo
        if span <= 1:
            continue
        t = np.linspace(0.0, 0.5 * math.pi, span, dtype=np.float64)
        chi[c_lo:c_hi, b] = np.cos(t)
        chi[c_lo:c_hi, b + 1] = np.sin(t)

    norm_sq = np.sum(chi * chi, axis=1, keepdims=True)
    chi = chi / np.sqrt(np.maximum(norm_sq, 1e-15))
    unity_err = float(np.max(np.abs(np.sum(chi * chi, axis=1) - 1.0)))

    grad = np.diff(chi, axis=0, prepend=chi[:1, :])
    grad_sq = grad * grad

    return IMSPartition(
        chi=chi,
        grad_sq=grad_sq,
        max_unity_error=unity_err,
        n_segments=s,
        collar_width=cw,
    )


def huber_mad_weights(
    residuals: np.ndarray,
    delta: float = 2.5,
) -> Tuple[np.ndarray, int]:
    """Robust Huber L2/L1 weights using a MAD residual scale (replaces misleading Huber-Voronoi naming, §19)."""
    r = np.asarray(residuals, dtype=np.float64)
    mad = float(np.median(np.abs(r - np.median(r))))
    scale = max(1.4826 * mad, 1e-6)
    z_res = np.abs(r) / scale
    weights = np.where(z_res <= delta, 1.0, delta / np.maximum(z_res, 1e-12))
    n_down = int(np.sum(z_res > delta))
    return weights, n_down


def huber_voronoi_weights(
    residuals: np.ndarray,
    delta: float = 2.5,
) -> Tuple[np.ndarray, int]:
    """Deprecated alias for `huber_mad_weights` (kept for backward compatibility)."""
    return huber_mad_weights(residuals=residuals, delta=delta)


def fit_ldsc_pp_segmented(
    chi2: np.ndarray,
    ld_scores: np.ndarray,
    n_sample: np.ndarray,
    info_scores: Sequence[Lifted[float]],
    m_total: Optional[float] = None,
    n_segments: int = 8,
    info_gamma: float = 1.0,
    huber_delta: Optional[float] = 2.5,
    n_blocks: int = 100,
    info_attenuation: bool = True,
    info_precision_weighting: bool = False,
    min_info_floor: float = 0.1,
    chromosomes: Optional[Sequence[int]] = None,
) -> Result[SegmentedLDSCResult]:
    """Stage 2: LDSC++ IMS-localized segmented, continuous INFO-weighted, Huber-MAD WLS.

    Resolves EL-006: uncertainty (`h2_se`, `intercept_se`) is computed via an estimator-matched
    segmented block jackknife that refits segments under each block deletion and aggregates
    h2_total(-b) = sum_s alpha_s * h2_s(-b). With `n_segments=1` and `huber_delta=None`,
    matches the global INFO-weighted WLS model identically.
    """
    y_all = np.asarray(chi2, dtype=np.float64)
    ld_all = np.asarray(ld_scores, dtype=np.float64)
    n_all = np.asarray(n_sample, dtype=np.float64)
    if not (len(y_all) == len(ld_all) == len(n_all) == len(info_scores)):
        raise ValueError("chi2, ld_scores, n_sample, and info_scores must have identical length.")

    w_info_all, info_mask, info_rep_raw = compute_continuous_info_weights_detailed(
        info_scores=info_scores,
        gamma=info_gamma,
        min_info_floor=min_info_floor,
    )
    finite_mask = np.isfinite(y_all) & np.isfinite(ld_all) & np.isfinite(n_all) & (n_all > 0.0)
    valid = info_mask & finite_mask
    n_other_excl = int(np.sum(info_mask & (~finite_mask)))
    y = y_all[valid]
    ld = ld_all[valid]
    n_vec = n_all[valid]
    w_info = w_info_all[valid]
    ch_filt = np.asarray(chromosomes)[valid] if chromosomes is not None else None
    m_used = len(y)
    if m_used < 16:
        raise ValueError(f"Insufficient valid SNPs ({m_used}) after excluding missing/low INFO.")

    info_rep = INFOExclusionReport(
        n_input=info_rep_raw.n_input,
        n_missing_info=info_rep_raw.n_missing_info,
        n_invalid_info=info_rep_raw.n_invalid_info,
        n_below_quality_threshold=info_rep_raw.n_below_quality_threshold,
        n_other_exclusions=n_other_excl,
        n_analyzed=m_used,
    )

    m_tot = float(m_total) if m_total is not None else float(m_used)
    ims = build_ims_partition_of_unity(m_used, n_segments=n_segments)

    # Separate INFO attenuation (predictor scaling) from INFO precision weighting (§18.1)
    att_factor = w_info if info_attenuation else np.ones(m_used, dtype=np.float64)
    x_scaled = (n_vec / m_tot) * att_factor * ld
    init_h2 = max(0.0, min(1.0, (float(np.mean(y)) - 1.0) * m_tot / max(float(np.mean(n_vec * att_factor * ld)), 1e-8)))
    w_base = _ldsc_het_weights(ld, n_vec * att_factor, init_h2, m_tot)
    if info_precision_weighting:
        w_base = w_base * w_info

    x_global = np.column_stack([x_scaled, np.ones(m_used, dtype=np.float64)])
    sol_init = qr_wls_fit(x_global, y, w_base)
    if not sol_init.diagnostics.estimable:
        return Result(
            value=Lifted.missing(MissingReason.RANK_DEFICIENT, detail="Global segmented design rank-deficient."),
            stage="stage2_ldsc_pp_segmented_ims",
            schema="enter_ldsc/segmented_ims@2",
            tier=EvidenceTier.H0_NULL,
        )

    if huber_delta is not None:
        resid_init = y - x_global @ sol_init.beta
        w_huber, n_huber_down = huber_mad_weights(resid_init, delta=huber_delta)
        w_total = w_base * w_huber
    else:
        n_huber_down = 0
        w_total = w_base

    # Precompute chi_sq and fixed segment aggregation weights alpha_b = eff_snps_b / m_used
    chi_sq_mat = ims.chi * ims.chi  # (m_used, S)
    seg_eff_snps = np.sum(chi_sq_mat, axis=0)
    alpha_seg = seg_eff_snps / float(m_used)

    # Fit full localized segments with exact zero-weight WLS (EL-007)
    seg_estimates: List[SegmentEstimate] = []
    delta_ims_per_snp = np.zeros(m_used, dtype=np.float64)
    h2_parts = np.zeros(ims.n_segments, dtype=np.float64)
    seg_intercepts = np.zeros(ims.n_segments, dtype=np.float64)

    for b in range(ims.n_segments):
        chi_b_sq = chi_sq_mat[:, b]
        wb = w_total * chi_b_sq
        sol_b = qr_wls_fit(x_global, y, wb)
        if not sol_b.diagnostics.estimable:
            return Result(
                value=Lifted.missing(
                    MissingReason.RANK_DEFICIENT,
                    detail=f"Segment {b} is rank-deficient ({sol_b.diagnostics.identifiability_status}).",
                ),
                stage="stage2_ldsc_pp_segmented_ims",
                schema="enter_ldsc/segmented_ims@2",
                tier=EvidenceTier.H0_NULL,
            )
        h2_b_full_scale = float(sol_b.beta[0])
        tau_b = h2_b_full_scale / m_tot
        h2_seg_contrib = h2_b_full_scale * float(alpha_seg[b])
        inter_b = float(sol_b.beta[1])

        # IMS boundary diagnostic (explicitly documented as a boundary commutator diagnostic, §17)
        resid_b = y - x_global @ sol_b.beta
        pos_mask = chi_b_sq > 0.0
        local_disp = float(np.average(np.abs(resid_b[pos_mask]), weights=chi_b_sq[pos_mask]))
        delta_b_vec = ims.grad_sq[:, b] * local_disp
        delta_ims_per_snp += delta_b_vec
        delta_b_budget = float(np.sum(delta_b_vec))

        h2_parts[b] = h2_seg_contrib
        seg_intercepts[b] = inter_b
        seg_estimates.append(
            SegmentEstimate(
                segment_id=b,
                effective_snps=float(seg_eff_snps[b]),
                tau=tau_b,
                h2_segment=h2_seg_contrib,
                intercept=inter_b,
                delta_ims_budget=delta_b_budget,
                estimable=True,
            )
        )

    h2_total = float(np.sum(h2_parts))
    inter_mean = float(np.sum(seg_intercepts * alpha_seg))

    # Estimator-matched segmented block jackknife (EL-006):
    # Precompute full segment sufficient statistics for O(M) exact block-delete refits
    seg_xtx_tot = []
    seg_xty_tot = []
    seg_xw = []
    seg_yw = []
    for b in range(ims.n_segments):
        wb = w_total * chi_sq_mat[:, b]
        sw_b = np.sqrt(wb)
        xw_b = x_global * sw_b[:, None]
        yw_b = y * sw_b
        seg_xw.append(xw_b)
        seg_yw.append(yw_b)
        seg_xtx_tot.append(xw_b.T @ xw_b)
        seg_xty_tot.append(xw_b.T @ yw_b)

    def _segmented_estimator(keep: np.ndarray) -> Optional[np.ndarray]:
        drop = ~keep
        h2_acc = 0.0
        int_acc = 0.0
        for b in range(ims.n_segments):
            xb_d = seg_xw[b][drop]
            yb_d = seg_yw[b][drop]
            xtx_b = seg_xtx_tot[b] - xb_d.T @ xb_d
            xty_b = seg_xty_tot[b] - xb_d.T @ yb_d
            cond_b = float(np.linalg.cond(xtx_b))
            if np.isfinite(cond_b) and cond_b < 1e10:
                try:
                    beta_b = np.linalg.solve(xtx_b, xty_b)
                except np.linalg.LinAlgError:
                    return None
            else:
                sol_b = qr_wls_fit(x_global[keep], y[keep], (w_total * chi_sq_mat[:, b])[keep])
                if not sol_b.diagnostics.estimable:
                    return None
                beta_b = sol_b.beta
            if not np.all(np.isfinite(beta_b)):
                return None
            h2_acc += float(beta_b[0]) * float(alpha_seg[b])
            int_acc += float(beta_b[1]) * float(alpha_seg[b])
        return np.array([h2_acc, int_acc], dtype=np.float64)

    jk_seg = genomic_block_jackknife(
        n_variants=m_used,
        estimator_fn=_segmented_estimator,
        n_blocks=n_blocks,
        chromosomes=ch_filt,
        estimator_id="segmented_ims_wls",
        weighting_policy="fixed_segment_geometry_estimator_matched",
    )
    h2_se_l = jk_seg.standard_errors[0]
    inter_se_l = jk_seg.standard_errors[1]
    h2_se = float(h2_se_l.unwrap()) if h2_se_l.is_observed else float("nan")
    inter_se = float(inter_se_l.unwrap()) if inter_se_l.is_observed else float("nan")
    pval = pvalue_from_z(h2_total / h2_se) if (h2_se_l.is_observed and h2_se > 0.0) else float("nan")

    flags: List[AuditFlag] = []
    if info_rep.n_missing_info > 0:
        flags.append(
            AuditFlag(
                code="MISSING_INFO_EXCLUDED_WITNESSED",
                severity="INFO",
                sheet_id="Oai290-A",
                message=f"Excluded {info_rep.n_missing_info} SNPs with missing INFO scores without zero coercion.",
                metrics={"n_missing_info": info_rep.n_missing_info},
            )
        )
    if n_huber_down > 0:
        flags.append(
            AuditFlag(
                code="HUBER_MAD_OUTLIERS_DOWNWEIGHTED",
                severity="INFO",
                sheet_id="Enter-Voronoi-Cone-A",
                message=f"Downweighted {n_huber_down} outlier SNPs via Huber-MAD weights.",
                metrics={"n_huber_downweighted": n_huber_down},
            )
        )

    delta_ims_total = float(np.sum(delta_ims_per_snp))
    res = SegmentedLDSCResult(
        h2_total=h2_total,
        h2_se=h2_se,
        intercept_mean=inter_mean,
        intercept_se=inter_se,
        delta_ims_total=delta_ims_total,
        delta_ims_per_snp=delta_ims_per_snp,
        segments=tuple(seg_estimates),
        n_snps_used=m_used,
        n_missing_info_excluded=info_rep.n_missing_info,
        n_huber_downweighted=n_huber_down,
        p_value=pval,
        uncertainty_status=jk_seg.se_statuses[0],
        info_report=info_rep,
        ims_diagnostic_role="IMS_BOUNDARY_DIAGNOSTIC",
        jackknife_method="estimator_matched_segmented_jackknife",
    )
    return Result(
        value=res,
        stage="stage2_ldsc_pp_segmented_ims",
        schema="enter_ldsc/segmented_ims@2",
        flags=tuple(flags),
        certificates={
            "x_kernel_ims_max_unity_error": ims.max_unity_error,
            "ix_e3_boundary_diagnostic_budget": delta_ims_total,
            "n_segments": ims.n_segments,
            "collar_width": ims.collar_width,
            "huber_delta": huber_delta,
            "jackknife_method": "estimator_matched_segmented_jackknife",
            "block_definition_hash": jk_seg.block_definition_hash,
        },
        scale=EvidenceScale.OBSERVED,
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
        evidence=EvidenceAssessment(
            estimate_status=EstimateStatus.ESTIMATED,
            uncertainty_status=jk_seg.se_statuses[0],
            reference_validation=ValidationStatus.SIMULATION_CALIBRATED,
            interpretation_scope=InterpretationScope.GENOME_WIDE_ASSOCIATION,
        ),
    )


def cross_trait_covariance_oai280b(
    gcov_a: float,
    se_a: float,
    snps_a: Sequence[str],
    gcov_b: float,
    se_b: float,
    snps_b: Sequence[str],
    alpha: float = 0.05,
) -> Result[CrossTraitOai280BCertificate]:
    """Oai280-B finite-confidence envelope for cross-trait genetic covariance comparisons across unequal SNP overlap."""
    set_a = set(snps_a)
    set_b = set(snps_b)
    union = len(set_a | set_b)
    inter = len(set_a & set_b)
    jaccard = float(inter / max(union, 1))

    diff = float(gcov_a - gcov_b)
    var_diff = se_a * se_a + se_b * se_b + 2.0 * (1.0 - jaccard) * abs(se_a * se_b)
    se_diff_l, se_st = evaluate_se_from_variance(var_diff)
    if not se_diff_l.is_observed:
        return Result(
            value=Lifted.missing(MissingReason.DEGENERATE_VARIANCE, detail="Degenerate SE in Oai280-B comparison."),
            stage="stage2_oai280b_gcov_compare",
            schema="enter_ldsc/oai280b_compare@2",
            tier=EvidenceTier.H0_NULL,
        )
    se_diff = float(se_diff_l.unwrap())
    from scipy.stats import norm

    z_crit = float(norm.isf(alpha / 2.0))
    ci_lo = diff - z_crit * se_diff
    ci_hi = diff + z_crit * se_diff
    pval = pvalue_from_z(diff / se_diff)

    cert = CrossTraitOai280BCertificate(
        gcov_a=float(gcov_a),
        gcov_b=float(gcov_b),
        diff=diff,
        se_diff=se_diff,
        overlap_jaccard=jaccard,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        p_value_diff=pval,
    )
    flags: List[AuditFlag] = []
    if jaccard < 0.7:
        flags.append(
            AuditFlag(
                code="UNEQUAL_SNP_OVERLAP_WIDENED_CI",
                severity="WARNING",
                sheet_id="Oai280-B",
                message=f"Low SNP Jaccard overlap ({jaccard:.3f}); widened Oai280-B confidence envelope.",
                metrics={"overlap_jaccard": jaccard},
            )
        )
    return Result(
        value=cert,
        stage="stage2_oai280b_gcov_compare",
        schema="enter_ldsc/oai280b_compare@2",
        flags=tuple(flags),
        certificates={"overlap_jaccard": jaccard, "alpha": alpha, "uncertainty_status": se_st.value},
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
    )


def assemble_genomic_sem_sv(
    z_matrix: np.ndarray,
    n_matrix: np.ndarray,
    ld_scores: np.ndarray,
    m_total: Optional[float] = None,
    n_blocks: int = 50,
    trait_ids: Optional[Sequence[str]] = None,
    chromosomes: Optional[Sequence[int]] = None,
    weight_ld_scores: Optional[np.ndarray] = None,
) -> Result[Dict[str, object]]:
    """Assemble Genomic SEM genetic covariance matrix S and full coordinated q x q sampling covariance V (§29).

    Coordinates block deletions across all K*(K+1)/2 unique entries of S so V captures off-diagonal
    sampling covariances rather than only diagonal variances. Preserves both raw S and PSD-repaired S
    if S has negative eigenvalues.
    """
    z_mat = np.asarray(z_matrix, dtype=np.float64)
    n_mat = np.asarray(n_matrix, dtype=np.float64)
    ld = np.asarray(ld_scores, dtype=np.float64)
    w_ld = np.asarray(weight_ld_scores, dtype=np.float64) if weight_ld_scores is not None else ld
    m_snps, k_traits = z_mat.shape
    if n_mat.shape != (m_snps, k_traits) or len(ld) != m_snps or len(w_ld) != m_snps:
        raise ValueError("Shape mismatch in Genomic SEM S/V inputs.")

    t_ids = tuple(str(t) for t in trait_ids) if trait_ids is not None else tuple(f"T{i+1}" for i in range(k_traits))
    m_tot = float(m_total) if m_total is not None else float(m_snps)

    # Precompute weights for every pair (i <= j)
    h2_inits = np.zeros(k_traits, dtype=np.float64)
    int_inits = np.ones(k_traits, dtype=np.float64)
    for i in range(k_traits):
        hi_r = ldsc_h2_baseline(
            z_mat[:, i] ** 2, ld, n_mat[:, i], m_total=m_tot, n_blocks=n_blocks,
            weight_ld_scores=w_ld, two_step_threshold=None, chromosomes=chromosomes,
        ).value
        assert isinstance(hi_r, BaselineH2Result)
        h2_inits[i] = hi_r.h2
        int_inits[i] = max(hi_r.intercept, 0.5)

    w_ld_c = np.maximum(w_ld, 1.0)
    pair_specs: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(k_traits):
        for j in range(i, k_traits):
            if i == j:
                y_ij = z_mat[:, i] ** 2
                x_ij = np.column_stack([(n_mat[:, i] / m_tot) * ld, np.ones(m_snps, dtype=np.float64)])
                w_ij = _ldsc_het_weights(w_ld, n_mat[:, i], h2_inits[i], m_tot, intercept=int_inits[i])
            else:
                y_ij = z_mat[:, i] * z_mat[:, j]
                x_ij = np.column_stack([(np.sqrt(n_mat[:, i] * n_mat[:, j]) / m_tot) * ld, np.ones(m_snps, dtype=np.float64)])
                vi = int_inits[i] + (n_mat[:, i] * max(h2_inits[i], 0.0) / m_tot) * w_ld_c
                vj = int_inits[j] + (n_mat[:, j] * max(h2_inits[j], 0.0) / m_tot) * w_ld_c
                w_ij = 1.0 / (np.maximum(vi * vj, 1e-6) * w_ld_c)
            pair_specs.append((i, j, x_ij, y_ij, w_ij))

    # Run coordinated WLS jackknife per unique entry using identical block partition
    jks = [
        wls_block_jackknife(x_ij, y_ij, w_ij, n_blocks=n_blocks, chromosomes=chromosomes, estimator_id=f"sem_{i}_{j}")
        for (i, j, x_ij, y_ij, w_ij) in pair_specs
    ]
    q = len(pair_specs)
    s_mat = np.zeros((k_traits, k_traits), dtype=np.float64)
    se_mat = np.zeros((k_traits, k_traits), dtype=np.float64)
    int_mat = np.zeros((k_traits, k_traits), dtype=np.float64)

    common_blocks = list(jks[0].block_ids)
    for jk in jks[1:]:
        bset = set(jk.block_ids)
        common_blocks = [b for b in common_blocks if b in bset]

    del_vech = np.zeros((len(common_blocks), q), dtype=np.float64)
    for idx, ((i, j, _, _, _), jk) in enumerate(zip(pair_specs, jks)):
        s_mat[i, j] = s_mat[j, i] = float(jk.full_estimate[0])
        int_mat[i, j] = int_mat[j, i] = float(jk.full_estimate[1])
        se_val = float(jk.standard_errors[0].unwrap()) if jk.standard_errors[0].is_observed else float("nan")
        se_mat[i, j] = se_mat[j, i] = se_val
        bmap = {b: jk.delete_estimates[bi, 0] for bi, b in enumerate(jk.block_ids)}
        for r_idx, b in enumerate(common_blocks):
            del_vech[r_idx, idx] = bmap[b]

    nb = len(common_blocks)
    if nb >= 2:
        centered = del_vech - np.mean(del_vech, axis=0, keepdims=True)
        v_full = ((nb - 1.0) / float(nb)) * (centered.T @ centered)
    else:
        v_full = np.full((q, q), np.nan, dtype=np.float64)
    v_diag = np.diag(np.diag(v_full))

    # Genetic correlation matrix
    rg_mat = np.full((k_traits, k_traits), np.nan, dtype=np.float64)
    for i in range(k_traits):
        if s_mat[i, i] > 1e-12:
            rg_mat[i, i] = 1.0
        for j in range(i + 1, k_traits):
            if s_mat[i, i] > 1e-12 and s_mat[j, j] > 1e-12:
                val = s_mat[i, j] / math.sqrt(s_mat[i, i] * s_mat[j, j])
                rg_mat[i, j] = rg_mat[j, i] = val

    eigs = symmetric_psd_eigenvalues(s_mat)
    min_eig = float(eigs[0])
    max_eig = float(eigs[-1])
    is_psd = bool(min_eig >= -1e-8)
    svals = np.linalg.svd(s_mat, compute_uv=False)
    num_rank = int(np.sum(svals > 1e-10 * max(float(svals[0]), 1e-15)))
    cond_num = float(svals[0] / svals[-1]) if (len(svals) > 0 and svals[-1] > 1e-15) else float("inf")

    repaired_s: Optional[np.ndarray] = None
    repair_dist = 0.0
    flags: List[AuditFlag] = []
    if not is_psd:
        ev, evec = np.linalg.eigh(0.5 * (s_mat + s_mat.T))
        repaired_s = (evec * np.maximum(ev, 0.0)[None, :]) @ evec.T
        repair_dist = float(np.linalg.norm(s_mat - repaired_s, ord="fro"))
        flags.append(
            AuditFlag(
                code="GENOMIC_SEM_S_NON_PSD",
                severity="WARNING",
                sheet_id="P1-Subspace-A",
                message=(
                    f"Genomic SEM S-matrix minimum eigenvalue is {min_eig:.4g} (< 0); "
                    f"raw S preserved alongside PSD-projected copy (Frobenius dist={repair_dist:.4g})."
                ),
                metrics={"min_eigenvalue": min_eig, "repair_frobenius_distance": repair_dist},
            )
        )

    scale_meta = tuple(
        ScaleMetadata(input_scale=EvidenceScale.OBSERVED, output_scale=EvidenceScale.OBSERVED, verified=True)
        for _ in range(k_traits)
    )
    system = GeneticCovarianceSystem(
        trait_ids=t_ids,
        genetic_covariance=s_mat,
        genetic_correlation=rg_mat,
        sampling_covariance=v_full,
        intercept_matrix=int_mat,
        sample_overlap_status="FREE_INTERCEPT_ESTIMATED",
        trait_scale_metadata=scale_meta,
        jackknife_block_hash=jks[0].block_definition_hash,
        rank=num_rank,
        condition_number=cond_num,
        min_eigenvalue=min_eig,
        max_eigenvalue=max_eig,
        is_psd=is_psd,
        repaired_covariance=repaired_s,
        repair_frobenius_distance=repair_dist,
    )

    return Result(
        value={
            "S": s_mat,
            "S_se": se_mat,
            "V": v_full,
            "V_diag": v_diag,
            "rg_matrix": rg_mat,
            "intercept_matrix": int_mat,
            "eigenvalues": eigs,
            "is_psd": is_psd,
            "repaired_S": repaired_s,
            "repair_frobenius_distance": repair_dist,
            "system": system,
        },
        stage="stage2_genomic_sem_sv",
        schema="enter_ldsc/genomic_sem_sv@2",
        flags=tuple(flags),
        certificates={
            "k_traits": k_traits,
            "min_eigenvalue": min_eig,
            "is_psd": is_psd,
            "coordinated_full_V": True,
            "block_definition_hash": jks[0].block_definition_hash,
        },
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
    )
