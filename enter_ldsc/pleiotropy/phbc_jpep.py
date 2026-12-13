"""Phase 4 / Stage 5: Subspace-Certified Pleiotropy & Epigenomic Partitioning (PHBC + J-PEP).

Upgraded for v2.0.0 (EL-019, EL-020, EL-021, EL-022):
  - EL-019: Removes biased `np.maximum(y - 1.0, 0.0)` target clipping in J-PEP; regresses
    on centered `(chi2 - 1.0)` (with optional free intercept and unconstrained WLS mode).
  - EL-020: Adds AnnotationDesignDiagnostics (rank/collinearity check) and overlap-aware
    accounting via O = A^T A (h^2(C_c) = sum_d O_{cd} tau_d).
  - EL-021: Separates unconstrained shared variance g_TA^T G_AA^+ g_TA from nonnegative
    cone attribution; solves bounded simplex QP directly when sum exceeds h2_target_liability
    so ConeDualCertificate verifies the ACTUAL returned solution (`postprocessing_applied`,
    `final_solution_verified`).
  - EL-022: Returns Lifted.missing(SHARED_FRACTION_UNDEFINED) when h2_target_liability <= 0,
    and guards against double liability transformation via ScaleMetadata.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize, nnls
from scipy.stats import norm

from enter_ldsc.numerics.wls import qr_wls_fit
from enter_ldsc.types import (
    AuditFlag,
    EstimateStatus,
    EvidenceAssessment,
    EvidenceScale,
    EvidenceTier,
    InterpretationScope,
    Lifted,
    MissingReason,
    PartitionConstraint,
    Result,
    ScaleMetadata,
    UncertaintyStatus,
    ValidationStatus,
)


@dataclass(frozen=True)
class SubspaceRankAudit:
    """P1-Subspace-A codimension-bounded subspace rank-collapse audit."""

    n_auxiliary_traits: int
    effective_rank: int
    condition_number: float
    min_singular_value: float
    rank_collapsed: bool


@dataclass(frozen=True)
class SeesawLeakageCertificate:
    """X-Horizon-Slack-ST & P12-Seesaw-ST cross-trait intercept-vs-slope seesaw bound."""

    max_sample_overlap_intercept: float
    slope_leakage_upper_bound: float
    slack_budget: float
    confined: bool


@dataclass(frozen=True)
class ConeDualCertificate:
    """Pos-Split-A & I-C-CERT KKT dual certificate for positivity-cone-constrained variance (EL-021)."""

    primal_nonnegative: bool
    dual_slack_nonnegative: bool
    complementarity_residual: float
    n_active_boundary_constraints: int
    postprocessing_applied: bool = False
    final_solution_verified: bool = True
    simplex_cap_active: bool = False


@dataclass(frozen=True)
class AnnotationDesignDiagnostics:
    """Rank and collinearity diagnostics for J-PEP / S-LDSC annotation design (EL-020)."""

    n_annotations: int
    effective_rank: int
    condition_number: float
    max_pairwise_corr: float
    rank_deficient: bool
    coefficients_identifiable: bool


@dataclass(frozen=True)
class PHBCResult:
    """Output of Stage 5 PHBC liability-scale pleiotropic shared heritability partitioning."""

    h2_target_liability: float
    h2_shared_unconstrained: float
    h2_shared_pleiotropic: float
    h2_unique_target: float
    shared_fraction: Lifted[float]
    auxiliary_contributions: Dict[str, float]
    scale: EvidenceScale
    scale_metadata: ScaleMetadata
    subspace_audit: SubspaceRankAudit
    seesaw_cert: SeesawLeakageCertificate
    cone_cert: ConeDualCertificate


@dataclass(frozen=True)
class JPEPResult:
    """Output of Stage 5 J-PEP joint pleiotropy + epigenomic annotation partitioning."""

    annotation_names: Tuple[str, ...]
    retained_annotations: Tuple[str, ...]
    pruned_annotations: Tuple[str, ...]
    tau_coefficients: Dict[str, float]
    partitioned_h2: Dict[str, float]
    enrichment: Dict[str, float]
    total_partitioned_h2: float
    intercept: float
    constraint: PartitionConstraint
    overlap_aware: bool
    scale: EvidenceScale
    design_diagnostics: AnnotationDesignDiagnostics
    cone_cert: Optional[ConeDualCertificate]


def observed_to_liability_h2(
    h2_obs: float,
    pop_prevalence_k: float,
    sample_prevalence_p: float,
) -> float:
    """Robertson-Lee observed-to-liability scale transform (Oai282-A)."""
    if not (0.0 < pop_prevalence_k < 1.0) or not (0.0 < sample_prevalence_p < 1.0):
        raise ValueError("Prevalences K and P must lie strictly in (0, 1).")
    t = float(norm.isf(pop_prevalence_k))
    z_height = float(norm.pdf(t))
    factor = (pop_prevalence_k * (1.0 - pop_prevalence_k)) ** 2 / (
        sample_prevalence_p * (1.0 - sample_prevalence_p) * z_height * z_height
    )
    return float(h2_obs * factor)


def audit_subspace_rank(
    aux_cov_matrix: np.ndarray,
    cond_threshold: float = 50.0,
    rel_sv_tol: float = 0.05,
) -> SubspaceRankAudit:
    """P1-Subspace-A: Detect low-rank subspace collapse among collinear auxiliary traits."""
    mat = np.asarray(aux_cov_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected square auxiliary covariance matrix, got shape {mat.shape}")
    k = mat.shape[0]
    sym = 0.5 * (mat + mat.T)
    svals = np.linalg.svd(sym, compute_uv=False)
    s_max = float(svals[0]) if k > 0 else 0.0
    s_min = float(svals[-1]) if k > 0 else 0.0
    cond = float(s_max / max(s_min, 1e-15)) if s_max > 0.0 else float("inf")
    eff_rank = int(np.sum(svals > rel_sv_tol * max(s_max, 1e-15)))
    collapsed = bool(eff_rank < k or cond > cond_threshold)
    return SubspaceRankAudit(
        n_auxiliary_traits=k,
        effective_rank=eff_rank,
        condition_number=cond,
        min_singular_value=s_min,
        rank_collapsed=collapsed,
    )


def audit_annotation_design(
    ld_annotations: np.ndarray,
    cond_threshold: float = 1e4,
    corr_threshold: float = 0.995,
) -> AnnotationDesignDiagnostics:
    """Audit rank and collinearity of multi-annotation LD design matrix (EL-020)."""
    mat = np.asarray(ld_annotations, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    n_ann = mat.shape[1]
    col_norms = np.linalg.norm(mat, axis=0)
    nonzero = col_norms > 1e-12
    scaled = np.zeros_like(mat)
    scaled[:, nonzero] = mat[:, nonzero] / col_norms[nonzero]
    svals = np.linalg.svd(scaled, compute_uv=False)
    s_max = float(svals[0]) if len(svals) > 0 else 0.0
    s_min = float(svals[-1]) if len(svals) > 0 else 0.0
    cond = float(s_max / s_min) if (s_max > 0.0 and s_min > 0.0) else float("inf")
    eff_rank = int(np.sum(svals > 1e-8 * max(s_max, 1e-12)))

    max_corr = 0.0
    if n_ann > 1:
        centered = mat - np.mean(mat, axis=0, keepdims=True)
        stds = np.std(centered, axis=0)
        valid = stds > 1e-12
        if int(np.sum(valid)) > 1:
            c_mat = np.corrcoef(centered[:, valid], rowvar=False)
            np.fill_diagonal(c_mat, 0.0)
            max_corr = float(np.max(np.abs(c_mat)))

    rank_def = bool(eff_rank < n_ann or cond > cond_threshold)
    identifiable = bool(not rank_def and max_corr < corr_threshold)
    return AnnotationDesignDiagnostics(
        n_annotations=n_ann,
        effective_rank=eff_rank,
        condition_number=cond,
        max_pairwise_corr=max_corr,
        rank_deficient=rank_def,
        coefficients_identifiable=identifiable,
    )


def seesaw_intercept_slope_bound(
    overlap_intercepts: Sequence[float],
    mean_ld: float,
    mean_n_eff: float,
    m_total: float,
    slack_budget: float = 0.05,
) -> SeesawLeakageCertificate:
    """X-Horizon-Slack-ST & P12-Seesaw-ST: Bound cross-trait intercept-to-slope seesaw leakage."""
    ints = np.asarray(overlap_intercepts, dtype=np.float64)
    max_int = float(np.max(np.abs(ints))) if len(ints) > 0 else 0.0
    denom = max(mean_n_eff * mean_ld / max(m_total, 1.0), 1e-6)
    leakage = float(max_int / denom)
    return SeesawLeakageCertificate(
        max_sample_overlap_intercept=max_int,
        slope_leakage_upper_bound=leakage,
        slack_budget=float(slack_budget),
        confined=bool(leakage <= slack_budget),
    )


def pos_split_cone_project(
    design: np.ndarray,
    target: np.ndarray,
    sum_upper_bound: Optional[float] = None,
) -> Tuple[np.ndarray, ConeDualCertificate]:
    """Pos-Split-A & I-C-CERT: Solve min_{x >= 0} ||A x - b||_2^2 (optional sum(x) <= cap) with KKT certificate."""
    a = np.asarray(design, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    x_hat, _ = nnls(a, b)
    cap_active = False

    if sum_upper_bound is not None and float(np.sum(x_hat)) > float(sum_upper_bound) + 1e-12:
        cap = max(float(sum_upper_bound), 0.0)
        cap_active = True
        if cap == 0.0:
            x_hat = np.zeros_like(x_hat)
            grad = a.T @ (a @ x_hat - b)
            cert = ConeDualCertificate(
                primal_nonnegative=True,
                dual_slack_nonnegative=True,
                complementarity_residual=0.0,
                n_active_boundary_constraints=len(x_hat),
                postprocessing_applied=False,
                final_solution_verified=True,
                simplex_cap_active=True,
            )
            return x_hat, cert

        # Solve bounded simplex QP directly: min 0.5 ||A x - b||^2 s.t. x >= 0, sum(x) <= cap
        def _obj(x: np.ndarray) -> float:
            r = a @ x - b
            return 0.5 * float(np.dot(r, r))

        def _jac(x: np.ndarray) -> np.ndarray:
            return a.T @ (a @ x - b)

        x0 = x_hat * (cap / max(float(np.sum(x_hat)), 1e-15))
        res = minimize(
            _obj,
            x0,
            jac=_jac,
            method="SLSQP",
            bounds=[(0.0, cap)] * len(x_hat),
            constraints=[{"type": "ineq", "fun": lambda x: cap - float(np.sum(x))}],
            options={"ftol": 1e-12, "maxiter": 500},
        )
        x_hat = np.maximum(res.x, 0.0)
        # KKT with simplex multiplier lambda >= 0: grad + lambda * 1 >= 0, x^T (grad + lambda * 1) = 0
        grad = a.T @ (a @ x_hat - b)
        pos_mask = x_hat > 1e-10
        lam = float(-np.mean(grad[pos_mask])) if np.any(pos_mask) else 0.0
        lam = max(lam, 0.0)
        eff_grad = grad + lam
        scale_ref = max(float(np.linalg.norm(a.T @ b)), 1.0)
        primal_ok = bool(np.all(x_hat >= -1e-10) and float(np.sum(x_hat)) <= cap + 1e-8)
        dual_ok = bool(np.all(eff_grad >= -1e-5 * scale_ref))
        comp_res = float(abs(np.dot(x_hat, eff_grad)))
        n_active = int(np.sum(x_hat <= 1e-10))
        cert = ConeDualCertificate(
            primal_nonnegative=primal_ok,
            dual_slack_nonnegative=dual_ok,
            complementarity_residual=comp_res,
            n_active_boundary_constraints=n_active,
            postprocessing_applied=False,
            final_solution_verified=bool(primal_ok and dual_ok),
            simplex_cap_active=True,
        )
        return x_hat, cert

    grad = a.T @ (a @ x_hat - b)
    primal_ok = bool(np.all(x_hat >= -1e-12))
    dual_ok = bool(np.all(grad >= -1e-6 * max(float(np.linalg.norm(a.T @ b)), 1.0)))
    comp_res = float(abs(np.dot(x_hat, grad)))
    n_active = int(np.sum(x_hat <= 1e-12))
    cert = ConeDualCertificate(
        primal_nonnegative=primal_ok,
        dual_slack_nonnegative=dual_ok,
        complementarity_residual=comp_res,
        n_active_boundary_constraints=n_active,
        postprocessing_applied=False,
        final_solution_verified=bool(primal_ok and dual_ok),
        simplex_cap_active=cap_active,
    )
    return np.maximum(x_hat, 0.0), cert


def dyadic_tower_cut_prune(
    scores: np.ndarray,
    names: Sequence[str],
    min_relative_energy: float = 0.02,
    max_keep: Optional[int] = None,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """VPVNP-Tower-Cut-A: Dyadic tower-cut pruning for multi-annotation J-PEP / S-LDSC."""
    s = np.abs(np.asarray(scores, dtype=np.float64))
    total = float(np.sum(s))
    if total <= 1e-15:
        return tuple(names), ()

    order = np.argsort(-s)
    retained: List[str] = []
    pruned: List[str] = []
    for idx in order:
        rel = float(s[idx] / total)
        within_cap = max_keep is None or len(retained) < max_keep
        if rel >= min_relative_energy and within_cap:
            retained.append(str(names[idx]))
        else:
            pruned.append(str(names[idx]))

    if not retained and len(names) > 0:
        retained.append(str(names[int(order[0])]))
        pruned = [str(names[int(i)]) for i in order[1:]]

    return tuple(retained), tuple(pruned)


def fit_phbc_pleiotropy(
    h2_target: float,
    gcov_target_aux: np.ndarray,
    gcov_aux_aux: np.ndarray,
    aux_trait_names: Sequence[str],
    input_scale: EvidenceScale = EvidenceScale.LIABILITY,
    pop_prevalence_k: Optional[float] = None,
    sample_prevalence_p: Optional[float] = None,
    scale_metadata: Optional[ScaleMetadata] = None,
    sample_overlap_intercepts: Optional[Sequence[float]] = None,
    mean_ld: float = 5.0,
    mean_n_eff: float = 50_000.0,
    m_total: float = 1_000_000.0,
    cond_threshold: float = 50.0,
) -> Result[PHBCResult]:
    """Stage 5: Subspace-certified PHBC liability-scale pleiotropic shared heritability (EL-021, EL-022)."""
    if input_scale == EvidenceScale.Z_SCORE:
        flag = AuditFlag(
            code="SCALE_CONFLATION_BLOCKED",
            severity="BLOCK",
            sheet_id="Oai282-A",
            message="PHBC refuses Z_SCORE inputs; provide OBSERVED (with K, P) or LIABILITY scale.",
        )
        return Result(
            value=Lifted.missing(MissingReason.SCALE_CONFLATION_BLOCKED, detail="Z_SCORE forbidden in PHBC."),
            stage="stage5_phbc",
            schema="enter_ldsc/phbc@2",
            flags=(flag,),
            scale=EvidenceScale.Z_SCORE,
            tier=EvidenceTier.H0_NULL,
        )

    # EL-022: Guard against double liability transformation
    if (
        scale_metadata is not None
        and scale_metadata.output_scale == EvidenceScale.LIABILITY
        and scale_metadata.transformation_name is not None
        and input_scale == EvidenceScale.OBSERVED
    ):
        flag = AuditFlag(
            code="DOUBLE_LIABILITY_TRANSFORM_BLOCKED",
            severity="BLOCK",
            sheet_id="Oai282-A",
            message="Refused double observed-to-liability conversion: ScaleMetadata marks input as already transformed.",
        )
        return Result(
            value=Lifted.missing(
                MissingReason.DOUBLE_LIABILITY_TRANSFORM_BLOCKED,
                detail="Input already transformed to liability scale.",
            ),
            stage="stage5_phbc",
            schema="enter_ldsc/phbc@2",
            flags=(flag,),
            scale=EvidenceScale.LIABILITY,
            tier=EvidenceTier.H0_NULL,
        )

    if input_scale == EvidenceScale.OBSERVED:
        if pop_prevalence_k is None or sample_prevalence_p is None:
            flag = AuditFlag(
                code="SCALE_CONVERSION_PARAMS_MISSING",
                severity="BLOCK",
                sheet_id="Oai282-A",
                message="OBSERVED scale requires explicit pop_prevalence_k and sample_prevalence_p for liability conversion.",
            )
            return Result(
                value=Lifted.missing(
                    MissingReason.SCALE_CONFLATION_BLOCKED,
                    detail="Missing K, P prevalences for observed-to-liability conversion.",
                ),
                stage="stage5_phbc",
                schema="enter_ldsc/phbc@2",
                flags=(flag,),
                scale=EvidenceScale.OBSERVED,
                tier=EvidenceTier.H0_NULL,
            )
        scale_mult = observed_to_liability_h2(1.0, pop_prevalence_k, sample_prevalence_p)
        out_scale_meta = ScaleMetadata(
            input_scale=EvidenceScale.OBSERVED,
            output_scale=EvidenceScale.LIABILITY,
            transformation_name="robertson_lee_2011",
            population_prevalence=pop_prevalence_k,
            sample_prevalence=sample_prevalence_p,
            transformation_factor=scale_mult,
            verified=True,
        )
    else:
        scale_mult = 1.0
        out_scale_meta = scale_metadata or ScaleMetadata(
            input_scale=EvidenceScale.LIABILITY,
            output_scale=EvidenceScale.LIABILITY,
            transformation_name=None,
            population_prevalence=pop_prevalence_k,
            sample_prevalence=sample_prevalence_p,
            transformation_factor=1.0,
            verified=True,
        )

    h2_liab_raw = float(h2_target) * scale_mult
    h2_liab = max(h2_liab_raw, 0.0)
    g_ta = np.asarray(gcov_target_aux, dtype=np.float64) * math.sqrt(scale_mult)
    g_aa = np.asarray(gcov_aux_aux, dtype=np.float64)
    k = len(aux_trait_names)
    if g_ta.shape != (k,) or g_aa.shape != (k, k):
        raise ValueError("Dimension mismatch between aux_trait_names, gcov_target_aux, and gcov_aux_aux.")

    subspace = audit_subspace_rank(g_aa, cond_threshold=cond_threshold)
    overlaps = sample_overlap_intercepts if sample_overlap_intercepts is not None else [0.0] * k
    seesaw = seesaw_intercept_slope_bound(overlaps, mean_ld=mean_ld, mean_n_eff=mean_n_eff, m_total=m_total)

    correction = np.asarray(overlaps, dtype=np.float64) / max(mean_n_eff * mean_ld / max(m_total, 1.0), 1.0)
    g_ta_corr = g_ta - 0.5 * correction

    eigvals, eigvecs = np.linalg.eigh(0.5 * (g_aa + g_aa.T))
    floor = max(1e-6 * float(np.max(eigvals)) if len(eigvals) > 0 else 1e-6, 1e-8)
    eigvals_pos = np.maximum(eigvals, floor)
    g_aa_inv = (eigvecs * (1.0 / eigvals_pos)[None, :]) @ eigvecs.T

    # EL-021: Separate unconstrained shared variance from bounded nonnegative cone attribution
    raw_weights = g_aa_inv @ g_ta_corr
    h2_shared_unconstrained = float(g_ta_corr @ raw_weights)
    raw_contrib = g_ta_corr * raw_weights

    design = np.eye(k, dtype=np.float64)
    contrib_cone, cone_cert = pos_split_cone_project(
        design,
        raw_contrib,
        sum_upper_bound=h2_liab,
    )
    h2_shared = float(np.sum(contrib_cone))
    h2_unique = max(h2_liab - h2_shared, 0.0)

    # EL-022: Lifted missing shared_fraction when h2_target_liability <= 0
    if h2_liab_raw > 1e-12:
        shared_frac: Lifted[float] = Lifted.observed(float(h2_shared / h2_liab_raw))
    else:
        shared_frac = Lifted.missing(
            MissingReason.SHARED_FRACTION_UNDEFINED,
            detail=f"Target liability h2 ({h2_liab_raw:.4g}) is non-positive; shared fraction undefined.",
        )

    flags: List[AuditFlag] = []
    if h2_liab_raw <= 1e-12:
        flags.append(
            AuditFlag(
                code="SHARED_FRACTION_UNDEFINED",
                severity="WARNING",
                sheet_id="Pos-Split-A",
                message="Target liability h2 is <= 0; shared_fraction returned as Lifted.missing.",
                metrics={"h2_target_liability": h2_liab_raw},
            )
        )
    if subspace.rank_collapsed:
        flags.append(
            AuditFlag(
                code="SUBSPACE_RANK_COLLAPSE",
                severity="WARNING",
                sheet_id="P1-Subspace-A",
                message=(
                    f"Auxiliary trait covariance matrix is rank-deficient "
                    f"(eff_rank={subspace.effective_rank}/{k}, cond={subspace.condition_number:.1f})."
                ),
                metrics={
                    "effective_rank": subspace.effective_rank,
                    "condition_number": subspace.condition_number,
                },
            )
        )
    if not seesaw.confined:
        flags.append(
            AuditFlag(
                code="SEESAW_INTERCEPT_LEAKAGE_EXCEEDED",
                severity="WARNING",
                sheet_id="P12-Seesaw-ST",
                message=f"Sample-overlap seesaw bound {seesaw.slope_leakage_upper_bound:.4f} exceeds slack {seesaw.slack_budget:.4f}.",
                metrics={"leakage_bound": seesaw.slope_leakage_upper_bound},
            )
        )

    out = PHBCResult(
        h2_target_liability=h2_liab_raw,
        h2_shared_unconstrained=h2_shared_unconstrained,
        h2_shared_pleiotropic=h2_shared,
        h2_unique_target=h2_unique,
        shared_fraction=shared_frac,
        auxiliary_contributions={str(name): float(val) for name, val in zip(aux_trait_names, contrib_cone)},
        scale=EvidenceScale.LIABILITY,
        scale_metadata=out_scale_meta,
        subspace_audit=subspace,
        seesaw_cert=seesaw,
        cone_cert=cone_cert,
    )
    ev = EvidenceAssessment(
        estimate_status=EstimateStatus.ESTIMATED_UNSTABLE if subspace.rank_collapsed else EstimateStatus.ESTIMATED,
        uncertainty_status=UncertaintyStatus.NOT_EVALUATED,
        reference_validation=ValidationStatus.INTERNAL_TESTED,
        interpretation_scope=InterpretationScope.MODEL_BASED_PARTITION,
    )
    return Result(
        value=out,
        stage="stage5_phbc",
        schema="enter_ldsc/phbc@2",
        flags=tuple(flags),
        certificates={
            "p1_subspace": subspace,
            "p12_seesaw": seesaw,
            "pos_split_cone": cone_cert,
            "oai282_scale": EvidenceScale.LIABILITY.value,
        },
        scale=EvidenceScale.LIABILITY,
        tier=EvidenceTier.H2_PARTITIONED_OR_PAIR_MECHANISM,
        evidence=ev,
    )


def fit_jpep_epigenomic_partition(
    chi2: np.ndarray,
    ld_annotations: np.ndarray,
    n_sample: np.ndarray,
    m_per_annotation: np.ndarray,
    annotation_names: Sequence[str],
    min_relative_energy: float = 0.01,
    input_scale: EvidenceScale = EvidenceScale.LIABILITY,
    constraint: PartitionConstraint = PartitionConstraint.NONNEGATIVE_COMPONENTS,
    free_intercept: bool = False,
    overlap_matrix: Optional[np.ndarray] = None,
) -> Result[JPEPResult]:
    """Stage 5: J-PEP epigenomic annotation partitioning (EL-019, EL-020).

    Uses centered response `(chi2 - 1.0)` WITHOUT positive-part clipping (EL-019),
    audits annotation collinearity/rank (EL-020), and supports overlap-aware accounting
    h^2(C_c) = sum_d O_{cd} tau_d when `overlap_matrix` is supplied.
    """
    if input_scale == EvidenceScale.Z_SCORE:
        raise ValueError("Oai282-A scale violation: J-PEP requires OBSERVED or LIABILITY scale, not Z_SCORE.")

    y = np.asarray(chi2, dtype=np.float64)
    ld_a = np.asarray(ld_annotations, dtype=np.float64)
    if ld_a.ndim == 1:
        ld_a = ld_a[:, None]
    n_vec = np.asarray(n_sample, dtype=np.float64)
    m_vec = np.asarray(m_per_annotation, dtype=np.float64)
    m_snps, n_ann = ld_a.shape
    if len(annotation_names) != n_ann or len(m_vec) != n_ann:
        raise ValueError("Annotation metadata length mismatch in fit_jpep_epigenomic_partition.")

    design_diag = audit_annotation_design(ld_a)
    flags: List[AuditFlag] = []
    if design_diag.rank_deficient:
        flags.append(
            AuditFlag(
                code="ANNOTATION_RANK_DEFICIENT",
                severity="WARNING",
                sheet_id="P1-Subspace-A",
                message=(
                    f"Annotation LD design is rank-deficient "
                    f"(eff_rank={design_diag.effective_rank}/{n_ann}, cond={design_diag.condition_number:.1f})."
                ),
                metrics={
                    "effective_rank": design_diag.effective_rank,
                    "condition_number": design_diag.condition_number,
                },
            )
        )
    if not design_diag.coefficients_identifiable:
        flags.append(
            AuditFlag(
                code="INDIVIDUAL_COEFFICIENTS_UNIDENTIFIABLE",
                severity="WARNING",
                sheet_id="P1-Subspace-A",
                message=(
                    f"High annotation collinearity (max |r|={design_diag.max_pairwise_corr:.4f}); "
                    "individual annotation tau_c may not be separately identifiable."
                ),
                metrics={"max_pairwise_corr": design_diag.max_pairwise_corr},
            )
        )

    ld_tot = np.maximum(np.sum(ld_a, axis=1), 1.0)
    w = 1.0 / ld_tot
    sw = np.sqrt(w)
    x_ann = ld_a * n_vec[:, None]

    # EL-019: Centered response (y - 1.0) with NO np.maximum(..., 0.0) clipping
    cone_cert: Optional[ConeDualCertificate] = None
    if constraint == PartitionConstraint.UNCONSTRAINED:
        if free_intercept:
            x_fit = np.column_stack([x_ann, np.ones(m_snps, dtype=np.float64)])
            fit = qr_wls_fit(x_fit, y, w)
            tau_hat = fit.beta[:n_ann]
            intercept = float(fit.beta[-1])
        else:
            fit = qr_wls_fit(x_ann, y - 1.0, w)
            tau_hat = fit.beta[:n_ann]
            intercept = 1.0
    else:
        if free_intercept:
            # Profile out the unconstrained intercept via weighted centering before NNLS
            w_sum = float(np.sum(w))
            y_bar = float(np.sum(w * y) / max(w_sum, 1e-12))
            x_bar = np.sum(w[:, None] * x_ann, axis=0) / max(w_sum, 1e-12)
            design_w = (x_ann - x_bar[None, :]) * sw[:, None]
            target_w = (y - y_bar) * sw
            tau_hat, cone_cert = pos_split_cone_project(design_w, target_w)
            intercept = float(y_bar - np.dot(x_bar, tau_hat))
        else:
            design_w = x_ann * sw[:, None]
            target_w = (y - 1.0) * sw
            tau_hat, cone_cert = pos_split_cone_project(design_w, target_w)
            intercept = 1.0

    # EL-020: Overlap-aware accounting h^2(C_c) = sum_d O_{cd} tau_d when overlap_matrix provided
    if overlap_matrix is not None:
        o_mat = np.asarray(overlap_matrix, dtype=np.float64)
        if o_mat.shape != (n_ann, n_ann):
            raise ValueError(f"overlap_matrix shape {o_mat.shape} != ({n_ann}, {n_ann})")
        h2_parts = o_mat @ tau_hat
        total_h2 = float(np.sum(tau_hat * m_vec))
        overlap_aware = True
    else:
        h2_parts = tau_hat * m_vec
        total_h2 = float(np.sum(h2_parts))
        overlap_aware = False

    retained, pruned = dyadic_tower_cut_prune(
        scores=h2_parts,
        names=annotation_names,
        min_relative_energy=min_relative_energy,
    )

    total_m = float(np.sum(m_vec))
    tau_dict: Dict[str, float] = {}
    part_dict: Dict[str, float] = {}
    enrich_dict: Dict[str, float] = {}
    for name, tau_c, h2_c, m_c in zip(annotation_names, tau_hat, h2_parts, m_vec):
        tau_dict[str(name)] = float(tau_c)
        part_dict[str(name)] = float(h2_c)
        prop_h2 = float(h2_c / total_h2) if abs(total_h2) > 1e-12 else 0.0
        prop_m = float(m_c / total_m) if total_m > 1e-12 else 1.0
        enrich_dict[str(name)] = float(prop_h2 / max(prop_m, 1e-12))

    out = JPEPResult(
        annotation_names=tuple(str(x) for x in annotation_names),
        retained_annotations=retained,
        pruned_annotations=pruned,
        tau_coefficients=tau_dict,
        partitioned_h2=part_dict,
        enrichment=enrich_dict,
        total_partitioned_h2=total_h2,
        intercept=intercept,
        constraint=constraint,
        overlap_aware=overlap_aware,
        scale=input_scale,
        design_diagnostics=design_diag,
        cone_cert=cone_cert,
    )
    ev = EvidenceAssessment(
        estimate_status=EstimateStatus.ESTIMATED_UNSTABLE if design_diag.rank_deficient else EstimateStatus.ESTIMATED,
        uncertainty_status=UncertaintyStatus.NOT_EVALUATED,
        reference_validation=ValidationStatus.INTERNAL_TESTED,
        interpretation_scope=(
            InterpretationScope.EXPERIMENTAL_DIAGNOSTIC
            if not design_diag.coefficients_identifiable
            else InterpretationScope.MODEL_BASED_PARTITION
        ),
    )
    return Result(
        value=out,
        stage="stage5_jpep",
        schema="enter_ldsc/jpep@2",
        flags=tuple(flags),
        certificates={
            "pos_split_cone": cone_cert,
            "annotation_design": design_diag,
            "tower_cut_retained": len(retained),
            "tower_cut_pruned": len(pruned),
            "zero_negative_h2_violations": (
                bool(all(v >= -1e-12 for v in part_dict.values()))
                if constraint == PartitionConstraint.NONNEGATIVE_COMPONENTS
                else True
            ),
        },
        scale=input_scale,
        tier=EvidenceTier.H2_PARTITIONED_OR_PAIR_MECHANISM,
        evidence=ev,
    )
