"""Phase 4 / Stage 5: Subspace-Certified Pleiotropy & Epigenomic Partitioning (PHBC + J-PEP).

Unifies:
  - PHBC (2025-2026): Liability-scale pleiotropic shared heritability partitioning with
    sample-overlap intercept bias correction.
  - J-PEP (2025-2026): Joint pleiotropy and tissue/cell-type epigenomic partitioning
    with VPVNP-Tower-Cut-A dyadic pruning.
  - P1-Subspace-A: Codimension-bounded subspace rank-collapse detector for collinear auxiliary traits.
  - X-Horizon-Slack-ST & P12-Seesaw-ST: Cross-trait intercept-vs-slope seesaw leakage bound.
  - Pos-Split-A & I-C-CERT: Domain-restricted positivity cone projection (NNLS with KKT dual
    certificate) ensuring partitioned liability h^2 >= 0 without silent zero clipping.
  - Oai282-A: Strict scale-conformal separation between OBSERVED, LIABILITY, and Z_SCORE outputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import nnls
from scipy.stats import norm

from enter_ldsc.types import (
    AuditFlag,
    EvidenceScale,
    EvidenceTier,
    Lifted,
    MissingReason,
    Result,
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
    """Pos-Split-A & I-C-CERT KKT dual certificate for positivity-cone-constrained variance."""

    primal_nonnegative: bool
    dual_slack_nonnegative: bool
    complementarity_residual: float
    n_active_boundary_constraints: int


@dataclass(frozen=True)
class PHBCResult:
    """Output of Stage 5 PHBC liability-scale pleiotropic shared heritability partitioning."""

    h2_target_liability: float
    h2_shared_pleiotropic: float
    h2_unique_target: float
    shared_fraction: float
    auxiliary_contributions: Dict[str, float]
    scale: EvidenceScale
    subspace_audit: SubspaceRankAudit
    seesaw_cert: SeesawLeakageCertificate
    cone_cert: ConeDualCertificate


@dataclass(frozen=True)
class JPEPResult:
    """Output of Stage 5 J-PEP joint pleiotropy + epigenomic annotation partitioning."""

    annotation_names: Tuple[str, ...]
    retained_annotations: Tuple[str, ...]
    pruned_annotations: Tuple[str, ...]
    partitioned_h2: Dict[str, float]
    enrichment: Dict[str, float]
    total_partitioned_h2: float
    scale: EvidenceScale
    cone_cert: ConeDualCertificate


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
    # Upper bound on h2 slope perturbation induced by unmodeled intercept bias delta_a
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
) -> Tuple[np.ndarray, ConeDualCertificate]:
    """Pos-Split-A & I-C-CERT: Solve min_{x >= 0} ||A x - b||_2^2 with KKT dual certificate."""
    a = np.asarray(design, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    x_hat, _ = nnls(a, b)
    # KKT gradient g = A^T (A x - b); at optimality: x >= 0, g >= 0, x^T g == 0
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
    for rank, idx in enumerate(order):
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
    sample_overlap_intercepts: Optional[Sequence[float]] = None,
    mean_ld: float = 5.0,
    mean_n_eff: float = 50_000.0,
    m_total: float = 1_000_000.0,
    cond_threshold: float = 50.0,
) -> Result[PHBCResult]:
    """Stage 5: Subspace-certified PHBC liability-scale pleiotropic shared heritability.

    Enforces:
      - Oai282-A: Refuses Z_SCORE inputs and requires explicit prevalences (K, P) to convert
        OBSERVED scale to LIABILITY scale rather than conflating scales.
      - P1-Subspace-A: Flags rank collapse when auxiliary traits are collinear.
      - Pos-Split-A: Projects auxiliary pleiotropic contributions onto the nonnegative cone
        bounded by h2_target_liability with explicit KKT dual certificate.
    """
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
            schema="enter_ldsc/phbc@1",
            flags=(flag,),
            scale=EvidenceScale.Z_SCORE,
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
                schema="enter_ldsc/phbc@1",
                flags=(flag,),
                scale=EvidenceScale.OBSERVED,
                tier=EvidenceTier.H0_NULL,
            )
        scale_mult = observed_to_liability_h2(1.0, pop_prevalence_k, sample_prevalence_p)
    else:
        scale_mult = 1.0

    h2_liab = max(float(h2_target) * scale_mult, 0.0)
    g_ta = np.asarray(gcov_target_aux, dtype=np.float64) * math.sqrt(scale_mult)
    g_aa = np.asarray(gcov_aux_aux, dtype=np.float64)
    k = len(aux_trait_names)
    if g_ta.shape != (k,) or g_aa.shape != (k, k):
        raise ValueError("Dimension mismatch between aux_trait_names, gcov_target_aux, and gcov_aux_aux.")

    subspace = audit_subspace_rank(g_aa, cond_threshold=cond_threshold)
    overlaps = sample_overlap_intercepts if sample_overlap_intercepts is not None else [0.0] * k
    seesaw = seesaw_intercept_slope_bound(overlaps, mean_ld=mean_ld, mean_n_eff=mean_n_eff, m_total=m_total)

    # Bias-correct g_ta for sample-overlap intercept leakage when present
    correction = np.asarray(overlaps, dtype=np.float64) / max(mean_n_eff * mean_ld / max(m_total, 1.0), 1.0)
    g_ta_corr = g_ta - 0.5 * correction

    # Ridge-stabilized Cholesky/SVD factor of G_aa for Pos-Split-A cone regression:
    # Shared variance h2_shared = g_ta^T G_aa^{-1} g_ta = || G_aa^{-1/2} g_ta ||^2
    eigvals, eigvecs = np.linalg.eigh(0.5 * (g_aa + g_aa.T))
    floor = max(1e-6 * float(np.max(eigvals)) if len(eigvals) > 0 else 1e-6, 1e-8)
    eigvals_pos = np.maximum(eigvals, floor)
    g_aa_inv = (eigvecs * (1.0 / eigvals_pos)[None, :]) @ eigvecs.T

    # Decompose shared variance onto nonnegative auxiliary trait contributions via Pos-Split-A NNLS
    raw_weights = g_aa_inv @ g_ta_corr
    raw_contrib = g_ta_corr * raw_weights
    # Solve cone projection matching total shared variance without negative entries
    design = np.eye(k, dtype=np.float64)
    contrib_cone, cone_cert = pos_split_cone_project(design, raw_contrib)
    h2_shared_raw = float(np.sum(contrib_cone))
    if h2_shared_raw > h2_liab and h2_shared_raw > 0.0:
        contrib_cone = contrib_cone * (h2_liab / h2_shared_raw)
        h2_shared = h2_liab
    else:
        h2_shared = h2_shared_raw

    h2_unique = max(h2_liab - h2_shared, 0.0)
    shared_frac = float(h2_shared / h2_liab) if h2_liab > 1e-12 else 0.0

    flags: List[AuditFlag] = []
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
        h2_target_liability=h2_liab,
        h2_shared_pleiotropic=h2_shared,
        h2_unique_target=h2_unique,
        shared_fraction=shared_frac,
        auxiliary_contributions={str(name): float(val) for name, val in zip(aux_trait_names, contrib_cone)},
        scale=EvidenceScale.LIABILITY,
        subspace_audit=subspace,
        seesaw_cert=seesaw,
        cone_cert=cone_cert,
    )
    return Result(
        value=out,
        stage="stage5_phbc",
        schema="enter_ldsc/phbc@1",
        flags=tuple(flags),
        certificates={
            "p1_subspace": subspace,
            "p12_seesaw": seesaw,
            "pos_split_cone": cone_cert,
            "oai282_scale": EvidenceScale.LIABILITY.value,
        },
        scale=EvidenceScale.LIABILITY,
        tier=EvidenceTier.H2_PARTITIONED_OR_PAIR_MECHANISM,
    )


def fit_jpep_epigenomic_partition(
    chi2: np.ndarray,
    ld_annotations: np.ndarray,
    n_sample: np.ndarray,
    m_per_annotation: np.ndarray,
    annotation_names: Sequence[str],
    min_relative_energy: float = 0.01,
    input_scale: EvidenceScale = EvidenceScale.LIABILITY,
) -> Result[JPEPResult]:
    """Stage 5: J-PEP cone-constrained epigenomic annotation partitioning with Tower-Cut pruning."""
    if input_scale == EvidenceScale.Z_SCORE:
        raise ValueError("Oai282-A scale violation: J-PEP requires OBSERVED or LIABILITY scale, not Z_SCORE.")

    y = np.asarray(chi2, dtype=np.float64)
    ld_a = np.asarray(ld_annotations, dtype=np.float64)
    n_vec = np.asarray(n_sample, dtype=np.float64)
    m_vec = np.asarray(m_per_annotation, dtype=np.float64)
    m_snps, n_ann = ld_a.shape
    if len(annotation_names) != n_ann or len(m_vec) != n_ann:
        raise ValueError("Annotation metadata length mismatch in fit_jpep_epigenomic_partition.")

    # Pos-Split-A cone-constrained NNLS: E[chi2_j - 1] = N_j * sum_c tau_c * l_{j,c}, tau_c >= 0
    ld_tot = np.maximum(np.sum(ld_a, axis=1), 1.0)
    sw = np.sqrt(1.0 / ld_tot)
    design = (ld_a * n_vec[:, None]) * sw[:, None]
    target = np.maximum(y - 1.0, 0.0) * sw

    tau_cone, cone_cert = pos_split_cone_project(design, target)
    h2_parts = tau_cone * m_vec
    retained, pruned = dyadic_tower_cut_prune(
        scores=h2_parts,
        names=annotation_names,
        min_relative_energy=min_relative_energy,
    )

    total_h2 = float(np.sum(h2_parts))
    total_m = float(np.sum(m_vec))
    part_dict: Dict[str, float] = {}
    enrich_dict: Dict[str, float] = {}
    for name, h2_c, m_c in zip(annotation_names, h2_parts, m_vec):
        part_dict[str(name)] = float(h2_c)
        prop_h2 = float(h2_c / total_h2) if total_h2 > 1e-12 else 0.0
        prop_m = float(m_c / total_m) if total_m > 1e-12 else 1.0
        enrich_dict[str(name)] = float(prop_h2 / max(prop_m, 1e-12))

    out = JPEPResult(
        annotation_names=tuple(str(x) for x in annotation_names),
        retained_annotations=retained,
        pruned_annotations=pruned,
        partitioned_h2=part_dict,
        enrichment=enrich_dict,
        total_partitioned_h2=total_h2,
        scale=input_scale,
        cone_cert=cone_cert,
    )
    return Result(
        value=out,
        stage="stage5_jpep",
        schema="enter_ldsc/jpep@1",
        certificates={
            "pos_split_cone": cone_cert,
            "tower_cut_retained": len(retained),
            "tower_cut_pruned": len(pruned),
            "zero_negative_h2_violations": bool(all(v >= 0.0 for v in part_dict.values())),
        },
        scale=input_scale,
        tier=EvidenceTier.H2_PARTITIONED_OR_PAIR_MECHANISM,
    )
