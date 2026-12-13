"""Phase 3 / Stage 3: Dual-Ledger Chrono-AFT Survival Extension (AFT-LDSC+).

Upgraded for v2.0.0 (EL-014, EL-015):
  - EL-014: Removes dead `shape_k <= 0.0` ternary branch, enforces `shape_k > 0.0`,
    and explicitly labels the log-normal censoring efficiency factor as an
    experimental approximation rather than exact asymptotic theory.
  - EL-015: Removes silent `0.5 * n_eff` split in `fit_aft_ldsc_h2`; requires explicit
    `early_n_eff` and `late_n_eff` (returning `Lifted.missing(CLOCK_COMPARISON_NOT_EVALUABLE)`
    when omitted, unless `allow_equal_split_demo=True`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np

from enter_ldsc._compat import pvalue_from_z
from enter_ldsc.numerics.wls import evaluate_se_from_variance
from enter_ldsc.regress.segmented_ims import (
    BaselineH2Result,
    BaselineRGResult,
    ldsc_h2_baseline,
    ldsc_rg_baseline,
)
from enter_ldsc.types import (
    AuditFlag,
    EstimateStatus,
    EvidenceAssessment,
    EvidenceScale,
    EvidenceTier,
    InterpretationScope,
    LedgerOrientation,
    Lifted,
    MissingReason,
    Result,
    UncertaintyStatus,
    ValidationStatus,
)


@dataclass(frozen=True)
class ClockDriftAudit:
    """X-Fisher-Clock-ST & P1-TwoClock-A clock-rate roughness and drift diagnostic."""

    fisher_info_ratio_early_vs_late: float
    clock_roughness: float
    drift_threshold: float
    clock_drift_detected: bool
    equal_split_demo_used: bool = False


@dataclass(frozen=True)
class ChronoCalibrationSnapshot:
    """Chrono-Extract-A finite calibration snapshot for survival LDSC."""

    distribution: str  # "weibull" or "lognormal"
    censoring_rate: float
    shape_k: float
    mean_n_total: float
    mean_n_effective: float
    fisher_efficiency_factor: float
    censoring_factor_validation: ValidationStatus
    orientation: LedgerOrientation
    tail_instability_flagged: bool


@dataclass(frozen=True)
class AFTH2Result:
    """Output of Stage 3 Chrono-AFT survival heritability estimation."""

    h2_aft: float
    h2_aft_se: Lifted[float]
    intercept: float
    intercept_se: Lifted[float]
    p_value: Lifted[float]
    orientation: LedgerOrientation
    snapshot: ChronoCalibrationSnapshot
    clock_audit: Optional[Union[ClockDriftAudit, Lifted[ClockDriftAudit]]] = None


@dataclass(frozen=True)
class AFTRGResult:
    """Output of Stage 3 Chrono-AFT cross-trait survival genetic correlation."""

    gcov_aft: float
    gcov_aft_se: Lifted[float]
    rg_aft: Lifted[float]
    rg_aft_se: Lifted[float]
    orientation_1: LedgerOrientation
    orientation_2: LedgerOrientation
    cross_orientation_contrast: bool


def aft_effective_sample_size(
    n_total: np.ndarray,
    censoring_rate: float,
    distribution: str = "weibull",
    shape_k: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Compute AFT Fisher-information effective sample size under right censoring (EL-014).

    Validates `shape_k > 0.0` and `0.0 <= censoring_rate < 1.0`.
    - For Weibull AFT, standardized log-time Fisher information scales linearly with (1 - c).
    - For log-normal AFT, uses an experimental Mills-ratio approximation
      `(1 - c) * (1 + 0.35 * c) / (1 + 0.85 * c)` (tagged EXPERIMENTAL_DIAGNOSTIC in snapshots).
    """
    if not (0.0 <= censoring_rate < 1.0):
        raise ValueError(f"censoring_rate must lie in [0, 1), got {censoring_rate}")
    if not np.isfinite(shape_k) or float(shape_k) <= 0.0:
        raise ValueError(f"shape_k must be finite and strictly positive, got {shape_k}")

    event_frac = 1.0 - float(censoring_rate)
    if distribution == "weibull":
        fisher_factor = event_frac
    elif distribution == "lognormal":
        # Experimental approximation for censored log-normal Fisher efficiency
        fisher_factor = event_frac * (1.0 + 0.35 * censoring_rate) / (1.0 + 0.85 * censoring_rate)
    else:
        raise ValueError(f"Unsupported AFT distribution {distribution!r}; use 'weibull' or 'lognormal'.")

    n_arr = np.asarray(n_total, dtype=np.float64)
    return n_arr * fisher_factor, float(fisher_factor)


def audit_fisher_clock_drift(
    early_chi2: np.ndarray,
    late_chi2: np.ndarray,
    ld_scores: np.ndarray,
    early_n_eff: np.ndarray,
    late_n_eff: np.ndarray,
    drift_threshold: float = 0.25,
    m_total: Optional[float] = None,
    equal_split_demo_used: bool = False,
) -> ClockDriftAudit:
    """X-Fisher-Clock-ST & P1-TwoClock-A: Audit clock-rate distortion between early and late onset strata."""
    e_h2 = ldsc_h2_baseline(
        early_chi2,
        ld_scores,
        early_n_eff,
        m_total=m_total,
        n_blocks=40,
    ).value
    l_h2 = ldsc_h2_baseline(
        late_chi2,
        ld_scores,
        late_n_eff,
        m_total=m_total,
        n_blocks=40,
    ).value
    assert isinstance(e_h2, BaselineH2Result) and isinstance(l_h2, BaselineH2Result)

    denom = max(abs(e_h2.h2) + abs(l_h2.h2), 1e-6)
    slope_asym = abs(e_h2.h2 - l_h2.h2) / denom
    intercept_asym = abs(e_h2.intercept - l_h2.intercept) / max(
        0.5 * (abs(e_h2.intercept) + abs(l_h2.intercept)), 1.0
    )
    roughness = float(0.6 * slope_asym + 0.4 * intercept_asym)
    ratio = float(max(e_h2.h2, 1e-8) / max(l_h2.h2, 1e-8))

    return ClockDriftAudit(
        fisher_info_ratio_early_vs_late=ratio,
        clock_roughness=roughness,
        drift_threshold=float(drift_threshold),
        clock_drift_detected=bool(roughness > drift_threshold),
        equal_split_demo_used=equal_split_demo_used,
    )


def fit_aft_ldsc_h2(
    chi2: np.ndarray,
    ld_scores: np.ndarray,
    n_total: np.ndarray,
    censoring_rate: float,
    orientation: LedgerOrientation = LedgerOrientation.PROSPECTIVE_HAZARD,
    distribution: str = "weibull",
    shape_k: float = 1.0,
    m_total: Optional[float] = None,
    allow_inferred_m: bool = True,
    n_blocks: int = 100,
    early_strata_chi2: Optional[np.ndarray] = None,
    late_strata_chi2: Optional[np.ndarray] = None,
    early_n_eff: Optional[np.ndarray] = None,
    late_n_eff: Optional[np.ndarray] = None,
    allow_equal_split_demo: bool = False,
    drift_threshold: float = 0.25,
    tail_censoring_limit: float = 0.65,
) -> Result[AFTH2Result]:
    """Stage 3: Dual-Ledger Chrono-AFT survival heritability estimator (EL-014, EL-015)."""
    n_eff, fisher_factor = aft_effective_sample_size(
        n_total=n_total,
        censoring_rate=censoring_rate,
        distribution=distribution,
        shape_k=shape_k,
    )
    base_res = ldsc_h2_baseline(
        chi2=chi2,
        ld_scores=ld_scores,
        n_sample=n_eff,
        m_total=m_total,
        n_blocks=n_blocks,
    ).value
    assert isinstance(base_res, BaselineH2Result)

    flags: List[AuditFlag] = []
    if distribution == "lognormal":
        censor_val = ValidationStatus.UNVALIDATED
        flags.append(
            AuditFlag(
                code="LOGNORMAL_CENSORING_APPROXIMATION",
                severity="INFO",
                sheet_id="Chrono-Extract-A",
                message=(
                    "Log-normal AFT censoring efficiency factor uses an experimental rational "
                    "approximation rather than exact Mills-ratio quadrature."
                ),
                metrics={"censoring_rate": censoring_rate, "fisher_factor": fisher_factor},
            )
        )
    else:
        censor_val = ValidationStatus.INTERNAL_TESTED

    tail_unstable = bool(censoring_rate > tail_censoring_limit or float(np.mean(n_eff)) < 200.0)
    if tail_unstable:
        flags.append(
            AuditFlag(
                code="STOKES_TAIL_CENSORING_INSTABILITY",
                severity="WARNING",
                sheet_id="X-Stokes-Resurgence-GS-A",
                message=(
                    f"Heavy right censoring ({censoring_rate:.1%}) exceeds stability threshold "
                    f"({tail_censoring_limit:.1%}); AFT tail variance may be inflated."
                ),
                metrics={"censoring_rate": censoring_rate, "mean_n_eff": float(np.mean(n_eff))},
            )
        )

    # EL-015: Never silently split n_eff 50/50 for early vs late clock audit
    clock_audit: Optional[Union[ClockDriftAudit, Lifted[ClockDriftAudit]]] = None
    if early_strata_chi2 is not None and late_strata_chi2 is not None:
        if early_n_eff is not None and late_n_eff is not None:
            clock_audit = audit_fisher_clock_drift(
                early_chi2=early_strata_chi2,
                late_chi2=late_strata_chi2,
                ld_scores=ld_scores,
                early_n_eff=np.asarray(early_n_eff, dtype=np.float64),
                late_n_eff=np.asarray(late_n_eff, dtype=np.float64),
                drift_threshold=drift_threshold,
                m_total=m_total,
                equal_split_demo_used=False,
            )
        elif allow_equal_split_demo:
            flags.append(
                AuditFlag(
                    code="CLOCK_AUDIT_EQUAL_SPLIT_DEMO",
                    severity="WARNING",
                    sheet_id="P1-TwoClock-A",
                    message="Using 0.5 * n_eff equal-split demo assumption because early_n_eff/late_n_eff were omitted.",
                )
            )
            clock_audit = audit_fisher_clock_drift(
                early_chi2=early_strata_chi2,
                late_chi2=late_strata_chi2,
                ld_scores=ld_scores,
                early_n_eff=0.5 * n_eff,
                late_n_eff=0.5 * n_eff,
                drift_threshold=drift_threshold,
                m_total=m_total,
                equal_split_demo_used=True,
            )
        else:
            clock_audit = Lifted.missing(
                MissingReason.CLOCK_COMPARISON_NOT_EVALUABLE,
                detail="Explicit early_n_eff and late_n_eff are required for early-vs-late clock drift audit.",
            )
            flags.append(
                AuditFlag(
                    code="CLOCK_COMPARISON_NOT_EVALUABLE",
                    severity="WARNING",
                    sheet_id="P1-TwoClock-A",
                    message=(
                        "Refused silent 50/50 n_eff split for early-vs-late clock audit; "
                        "provide explicit early_n_eff and late_n_eff."
                    ),
                )
            )

        if isinstance(clock_audit, ClockDriftAudit) and clock_audit.clock_drift_detected:
            flags.append(
                AuditFlag(
                    code="CLOCK_DRIFT_DETECTED",
                    severity="WARNING",
                    sheet_id="X-Fisher-Clock-ST",
                    message=(
                        f"Early-vs-late clock roughness {clock_audit.clock_roughness:.3f} exceeds "
                        f"threshold {drift_threshold:.3f}; ascertainment or hazard-rate drift suspected."
                    ),
                    metrics={
                        "clock_roughness": clock_audit.clock_roughness,
                        "early_vs_late_ratio": clock_audit.fisher_info_ratio_early_vs_late,
                    },
                )
            )

    snapshot = ChronoCalibrationSnapshot(
        distribution=distribution,
        censoring_rate=float(censoring_rate),
        shape_k=float(shape_k),
        mean_n_total=float(np.mean(n_total)),
        mean_n_effective=float(np.mean(n_eff)),
        fisher_efficiency_factor=fisher_factor,
        censoring_factor_validation=censor_val,
        orientation=orientation,
        tail_instability_flagged=tail_unstable,
    )

    h2_se_lifted = (
        base_res.h2_se
        if isinstance(base_res.h2_se, Lifted)
        else evaluate_se_from_variance(float(base_res.h2_se) ** 2)[0]
    )
    int_se_lifted = (
        base_res.intercept_se
        if isinstance(base_res.intercept_se, Lifted)
        else evaluate_se_from_variance(float(base_res.intercept_se) ** 2)[0]
    )
    if h2_se_lifted.is_observed and h2_se_lifted.unwrap() > 0.0:
        pval_lifted: Lifted[float] = Lifted.observed(pvalue_from_z(base_res.h2 / h2_se_lifted.unwrap()))
    else:
        pval_lifted = Lifted.missing(MissingReason.INVALID_VARIANCE, detail="h2_aft SE unavailable.")

    out = AFTH2Result(
        h2_aft=base_res.h2,
        h2_aft_se=h2_se_lifted,
        intercept=base_res.intercept,
        intercept_se=int_se_lifted,
        p_value=pval_lifted,
        orientation=orientation,
        snapshot=snapshot,
        clock_audit=clock_audit,
    )
    ev = EvidenceAssessment(
        estimate_status=EstimateStatus.ESTIMATED_UNSTABLE if tail_unstable else EstimateStatus.ESTIMATED,
        uncertainty_status=UncertaintyStatus.ESTIMATED if h2_se_lifted.is_observed else UncertaintyStatus.NUMERICALLY_INVALID,
        reference_validation=censor_val,
        interpretation_scope=(
            InterpretationScope.EXPERIMENTAL_DIAGNOSTIC
            if distribution == "lognormal"
            else InterpretationScope.MODEL_BASED_PARTITION
        ),
    )
    return Result(
        value=out,
        stage="stage3_aft_chrono_h2",
        schema="enter_ldsc/aft_chrono_h2@2",
        flags=tuple(flags),
        certificates={
            "chrono_extract_snapshot": snapshot,
            "dual_ledger_orientation": orientation.value,
            "clock_audit": clock_audit,
        },
        scale=EvidenceScale.OBSERVED,
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
        evidence=ev,
    )


def fit_aft_ldsc_rg(
    z1: np.ndarray,
    z2: np.ndarray,
    ld_scores: np.ndarray,
    n1_total: np.ndarray,
    n2_total: np.ndarray,
    censoring_rate_1: float,
    censoring_rate_2: float,
    orientation_1: LedgerOrientation = LedgerOrientation.PROSPECTIVE_HAZARD,
    orientation_2: LedgerOrientation = LedgerOrientation.PROSPECTIVE_HAZARD,
    allow_cross_orientation_contrast: bool = False,
    distribution: str = "weibull",
    shape_k: float = 1.0,
    m_total: Optional[float] = None,
    allow_inferred_m: bool = True,
    n_blocks: int = 100,
) -> Result[AFTRGResult]:
    """Stage 3: Chrono-AFT cross-trait genetic correlation with Dual-Ledger orientation guard."""
    cross_orient = orientation_1 != orientation_2
    if cross_orient and not allow_cross_orientation_contrast:
        block_flag = AuditFlag(
            code="DUAL_LEDGER_ORIENTATION_CONFLICT",
            severity="BLOCK",
            sheet_id="Dual-Ledger-Temporal-A",
            message=(
                f"Blocked silent merge of {orientation_1.value} with {orientation_2.value}; "
                "set allow_cross_orientation_contrast=True for explicit dual-ledger contrast."
            ),
            metrics={
                "orientation_1": orientation_1.value,
                "orientation_2": orientation_2.value,
            },
        )
        return Result(
            value=Lifted.missing(
                MissingReason.LEDGER_ORIENTATION_CONFLICT,
                detail="Prospective hazard ledger cannot be silently merged with retrospective ascertainment ledger.",
            ),
            stage="stage3_aft_chrono_rg",
            schema="enter_ldsc/aft_chrono_rg@2",
            flags=(block_flag,),
            certificates={"dual_ledger_non_identification_enforced": True},
            tier=EvidenceTier.H0_NULL,
        )

    n1_eff, _ = aft_effective_sample_size(
        n1_total, censoring_rate_1, distribution=distribution, shape_k=shape_k
    )
    n2_eff, _ = aft_effective_sample_size(
        n2_total, censoring_rate_2, distribution=distribution, shape_k=shape_k
    )

    rg_res = ldsc_rg_baseline(
        z1=z1,
        z2=z2,
        ld_scores=ld_scores,
        n1=n1_eff,
        n2=n2_eff,
        m_total=m_total,
        n_blocks=n_blocks,
    )
    rg_val = rg_res.value
    assert isinstance(rg_val, BaselineRGResult)

    flags = list(rg_res.flags)
    if cross_orient:
        flags.append(
            AuditFlag(
                code="EXPLICIT_DUAL_LEDGER_CONTRAST",
                severity="INFO",
                sheet_id="Dual-Ledger-Chrono-DM-Backward-A",
                message="Cross-orientation prospective vs retrospective contrast explicitly authorized.",
                metrics={
                    "orientation_1": orientation_1.value,
                    "orientation_2": orientation_2.value,
                },
            )
        )

    gcov_se_lifted = (
        rg_val.gcov_se
        if isinstance(rg_val.gcov_se, Lifted)
        else evaluate_se_from_variance(float(rg_val.gcov_se) ** 2)[0]
    )
    out = AFTRGResult(
        gcov_aft=rg_val.gcov,
        gcov_aft_se=gcov_se_lifted,
        rg_aft=rg_val.rg,
        rg_aft_se=rg_val.rg_se,
        orientation_1=orientation_1,
        orientation_2=orientation_2,
        cross_orientation_contrast=cross_orient,
    )
    return Result(
        value=out,
        stage="stage3_aft_chrono_rg",
        schema="enter_ldsc/aft_chrono_rg@2",
        flags=tuple(flags),
        certificates={
            "orientation_1": orientation_1.value,
            "orientation_2": orientation_2.value,
            "cross_orientation_contrast": cross_orient,
        },
        scale=EvidenceScale.OBSERVED,
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
        evidence=rg_res.evidence,
    )
