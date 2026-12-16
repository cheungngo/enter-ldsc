"""LDSC-02 & LDSC-03: Annotation construction contract and genuine stratified LDSC (S-LDSC).

Implements Finucane et al. (2015) stratified LD score regression:
    E[chi_j^2] = 1 + N * a + N * sum_c tau_c * l(j, c)
where annotation-specific LD scores are:
    l(j, c) = sum_k a_c(k) * r_{jk}^2

Includes:
  - LDSC-02: `AnnotationDefinition` contract capturing genomic build, selection basis,
    selection independence (prior disease association circularity check), overlap policy,
    and scientific scope.
  - LDSC-03: Two-stage WLS S-LDSC with block-jackknife SEs, regression intercept,
    overlap-aware partitioned heritability h^2_c = sum_{c'} M_{c,c'} tau_{c'}, and
    small-annotation identifiability gates returning `INSUFFICIENT_EFFECTIVE_LD_BLOCKS`
    or `ANNOTATION_EFFECT_UNIDENTIFIABLE` instead of forcing unidentifiable estimates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from enter_ldsc._compat import pvalue_from_z
from enter_ldsc.enrichment_engines import (
    BackendExecutionStatus,
    LDReferenceAudit,
    validate_ld_reference_usage,
)
from enter_ldsc.numerics.wls import evaluate_se_from_variance, qr_wls_fit
from enter_ldsc.types import (
    BAR_INCREMENT,
    AuditFlag,
    EstimateStatus,
    EvidenceAssessment,
    EvidenceScale,
    EvidenceTier,
    InterpretationScope,
    Lifted,
    MissingReason,
    MissingSentinel,
    Result,
    UncertaintyStatus,
    ValidationStatus,
)
from enter_ldsc.uncertainty.jackknife import assign_genomic_blocks, wls_block_jackknife

VALID_GENOMIC_BUILDS: Tuple[str, ...] = ("GRCh37", "GRCh38", "hg19", "hg38")


class SelectionIndependence(str, Enum):
    """Whether annotation gene selection is independent of the tested outcome GWAS."""

    INDEPENDENT_OF_OUTCOME = "independent_of_outcome"
    CELL_MARKER_DERIVED_NO_GWAS = "cell_marker_derived_no_gwas"
    PRIOR_DISEASE_ASSOCIATION_INFORMED = "prior_disease_association_informed"
    UNKNOWN = "unknown"


class OverlapPolicy(str, Enum):
    """Policy for overlapping genomic annotations in stratified LDSC."""

    ALLOW_OVERLAP_JOINT_MODEL = "allow_overlap_joint_model"
    EXCLUSIVE_PRIORITY = "exclusive_priority"
    CONDITION_ON_BASELINE = "condition_on_baseline"


class IdentifiabilityStatus(str, Enum):
    """Small-annotation and design-matrix identifiability state for S-LDSC (LDSC-03)."""

    IDENTIFIABLE = "IDENTIFIABLE"
    INSUFFICIENT_EFFECTIVE_LD_BLOCKS = "INSUFFICIENT_EFFECTIVE_LD_BLOCKS"
    ANNOTATION_EFFECT_UNIDENTIFIABLE = "ANNOTATION_EFFECT_UNIDENTIFIABLE"
    COLLINEAR_ANNOTATIONS = "COLLINEAR_ANNOTATIONS"
    LD_REFERENCE_MISSING = "LD_REFERENCE_MISSING"


@dataclass(frozen=True)
class AnnotationDefinition:
    """LDSC-02 machine-verifiable annotation definition contract."""

    name: str
    version: str
    construction_method: str
    genomic_build: str
    gene_source: str
    gene_selection_basis: str
    selection_independence: SelectionIndependence
    interval_definition: str
    ancestry: str
    reference_panel: str
    overlap_policy: OverlapPolicy
    excluded_regions: Tuple[str, ...]
    scientific_scope: str
    is_baseline: bool = False

    def validate(self) -> Tuple[AuditFlag, ...]:
        """Audit annotation metadata for missing provenance, build mismatch, or selection circularity."""
        flags: List[AuditFlag] = []
        required_text = (
            ("name", self.name),
            ("version", self.version),
            ("construction_method", self.construction_method),
            ("gene_source", self.gene_source),
            ("gene_selection_basis", self.gene_selection_basis),
            ("interval_definition", self.interval_definition),
            ("ancestry", self.ancestry),
            ("reference_panel", self.reference_panel),
            ("scientific_scope", self.scientific_scope),
        )
        for field_name, val in required_text:
            if not str(val).strip():
                flags.append(
                    AuditFlag(
                        code="ANNOTATION_CONTRACT_INCOMPLETE",
                        severity="BLOCK",
                        sheet_id="LDSC-02",
                        message=f"AnnotationDefinition.{field_name} must be non-empty.",
                        metrics={"annotation": self.name, "field": field_name},
                    )
                )

        if self.genomic_build not in VALID_GENOMIC_BUILDS:
            flags.append(
                AuditFlag(
                    code="ANNOTATION_BUILD_UNRECOGNIZED",
                    severity="BLOCK",
                    sheet_id="LDSC-02",
                    message=(
                        f"Genomic build {self.genomic_build!r} not in {VALID_GENOMIC_BUILDS}."
                    ),
                    metrics={"annotation": self.name, "genomic_build": self.genomic_build},
                )
            )

        if self.selection_independence == SelectionIndependence.PRIOR_DISEASE_ASSOCIATION_INFORMED:
            flags.append(
                AuditFlag(
                    code="SELECTION_CIRCULARITY_RISK",
                    severity="WARNING",
                    sheet_id="LDSC-02",
                    message=(
                        f"Annotation {self.name!r} was informed by prior disease associations; "
                        "enrichment p-values are not independent of discovery selection."
                    ),
                    metrics={"annotation": self.name},
                )
            )
        elif self.selection_independence == SelectionIndependence.UNKNOWN:
            flags.append(
                AuditFlag(
                    code="SELECTION_INDEPENDENCE_UNKNOWN",
                    severity="WARNING",
                    sheet_id="LDSC-02",
                    message=f"Selection independence is UNKNOWN for annotation {self.name!r}.",
                    metrics={"annotation": self.name},
                )
            )

        return tuple(flags)


@dataclass(frozen=True)
class StratifiedCategoryEstimate:
    """Per-annotation S-LDSC tau, partitioned heritability, enrichment, and identifiability."""

    name: str
    tau: Lifted[float]
    tau_se: Lifted[float]
    tau_z: Lifted[float]
    tau_p: Lifted[float]
    prop_snps: float
    h2_part: Lifted[float]
    h2_part_se: Lifted[float]
    prop_h2: Lifted[float]
    enrichment: Lifted[float]
    enrichment_se: Lifted[float]
    n_annotated_snps: int
    effective_ld_blocks: float
    identifiability_status: IdentifiabilityStatus


@dataclass(frozen=True)
class StratifiedLDSCResult:
    """Complete S-LDSC regression output with jackknife SEs and identifiability status."""

    intercept: Lifted[float]
    intercept_se: Lifted[float]
    total_h2: Lifted[float]
    total_h2_se: Lifted[float]
    categories: Tuple[StratifiedCategoryEstimate, ...]
    annotation_definitions: Tuple[AnnotationDefinition, ...]
    identifiability_status: IdentifiabilityStatus
    n_regression_snps: int
    n_blocks: int
    condition_number: float
    overlap_matrix: np.ndarray
    ld_audit: LDReferenceAudit
    bar_increment: int = BAR_INCREMENT

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError("BAR_INCREMENT must remain 0 in StratifiedLDSCResult.")


def compute_annotation_ld_scores(
    r_matrix: np.ndarray,
    annotation_matrix: np.ndarray,
    unbiased_n: Optional[int] = None,
) -> np.ndarray:
    """Compute exact annotation-specific LD scores l(j, c) = sum_k a_c(k) r_{jk}^2."""
    r_arr = np.asarray(r_matrix, dtype=np.float64)
    a_arr = np.asarray(annotation_matrix, dtype=np.float64)
    if r_arr.ndim != 2 or r_arr.shape[0] != r_arr.shape[1]:
        raise ValueError(f"r_matrix must be square 2D, got shape {r_arr.shape}")
    if a_arr.ndim == 1:
        a_arr = a_arr[:, None]
    if a_arr.shape[0] != r_arr.shape[0]:
        raise ValueError(
            f"annotation_matrix rows ({a_arr.shape[0]}) != r_matrix size ({r_arr.shape[0]})"
        )
    if not (np.all(np.isfinite(r_arr)) and np.all(np.isfinite(a_arr))):
        raise ValueError("r_matrix and annotation_matrix must be finite.")

    r2 = r_arr * r_arr
    if unbiased_n is not None:
        if unbiased_n <= 2:
            raise ValueError("unbiased_n must be > 2 for finite-sample r^2 bias adjustment.")
        r2_adj = r2 - (1.0 - r2) / float(unbiased_n - 2)
        np.fill_diagonal(r2_adj, 1.0)
        r2 = r2_adj
    return r2 @ a_arr


def _effective_blocks_for_annotation(annot_col: np.ndarray, block_codes: np.ndarray, n_blocks: int) -> float:
    """Compute inverse-HHI effective number of LD blocks carrying a non-zero annotation."""
    block_counts = np.zeros(n_blocks, dtype=np.float64)
    for b in range(n_blocks):
        block_counts[b] = float(np.sum(annot_col[block_codes == b] > 0.0))
    total = float(np.sum(block_counts))
    if total <= 0.0:
        return 0.0
    denom = float(np.sum(block_counts * block_counts))
    if denom <= 0.0:
        return 0.0
    return float((total * total) / denom)


def _slsc_weights(
    chi2: np.ndarray,
    total_ld: np.ndarray,
    weight_ld: np.ndarray,
    n_sample: np.ndarray,
    init_h2: Optional[float] = None,
    m_total: float = 1.0,
) -> np.ndarray:
    """Compute classical Finucane et al. (2015) heteroskedasticity + LD correlation weights."""
    if init_h2 is None:
        h2_est = float(np.clip((np.mean(chi2) - 1.0) * m_total / max(float(np.mean(n_sample * total_ld)), 1.0), 0.0, 1.0))
    else:
        h2_est = float(np.clip(init_h2, 0.0, 1.0))
    pred_chi2 = 1.0 + (n_sample * h2_est / max(m_total, 1.0)) * np.maximum(total_ld, 1.0)
    het_w = 1.0 / (2.0 * pred_chi2 * pred_chi2)
    ld_w = 1.0 / np.maximum(weight_ld, 1.0)
    return het_w * ld_w


def _missing_category(
    name: str,
    prop_snps: float,
    n_annotated: int,
    eff_blocks: float,
    status: IdentifiabilityStatus,
    detail: str,
) -> StratifiedCategoryEstimate:
    reason = (
        MissingReason.INSUFFICIENT_SNPS
        if status == IdentifiabilityStatus.INSUFFICIENT_EFFECTIVE_LD_BLOCKS
        else MissingReason.RANK_DEFICIENT
    )
    m = Lifted.missing(reason, detail)
    return StratifiedCategoryEstimate(
        name=name,
        tau=m,
        tau_se=m,
        tau_z=m,
        tau_p=m,
        prop_snps=prop_snps,
        h2_part=m,
        h2_part_se=m,
        prop_h2=m,
        enrichment=m,
        enrichment_se=m,
        n_annotated_snps=n_annotated,
        effective_ld_blocks=eff_blocks,
        identifiability_status=status,
    )


def run_stratified_ldsc(
    chi2: np.ndarray,
    n_sample: np.ndarray,
    annotation_matrix: np.ndarray,
    annotation_definitions: Sequence[AnnotationDefinition],
    annot_ld_scores: Optional[np.ndarray] = None,
    r_matrix: Optional[np.ndarray] = None,
    weight_ld_scores: Optional[np.ndarray] = None,
    chromosomes: Optional[Sequence[int]] = None,
    explicit_block_ids: Optional[Sequence[str]] = None,
    n_blocks: int = 200,
    min_effective_blocks: float = 10.0,
    min_annotated_snps: int = 20,
    max_condition_number: float = 1e8,
    reference_panel: Optional[str] = None,
) -> Result[StratifiedLDSCResult]:
    """Fit genuine stratified LDSC: E[chi_j^2] = 1 + N*a + N * sum_c tau_c * l(j, c).

    Requires actual LD scores (`annot_ld_scores`) or an LD correlation matrix (`r_matrix`).
    Applies small-annotation identifiability gates (LDSC-03) so small gene panels with too
    few effective LD blocks return `INSUFFICIENT_EFFECTIVE_LD_BLOCKS` or
    `ANNOTATION_EFFECT_UNIDENTIFIABLE` rather than forcing an unidentifiable estimate.
    """
    c_arr = np.asarray(chi2, dtype=np.float64).ravel()
    n_arr = np.asarray(n_sample, dtype=np.float64).ravel()
    if len(n_arr) == 1 and len(c_arr) > 1:
        n_arr = np.full(len(c_arr), float(n_arr[0]), dtype=np.float64)
    a_arr = np.asarray(annotation_matrix, dtype=np.float64)
    if a_arr.ndim == 1:
        a_arr = a_arr[:, None]

    n_snps, n_cats = a_arr.shape
    flags: List[AuditFlag] = []

    if len(c_arr) != n_snps or len(n_arr) != n_snps:
        return Result(
            value=MissingSentinel(MissingReason.INVALID_INPUT, "Input length mismatch in S-LDSC."),
            stage="stratified_ldsc",
            schema="enter-ldsc/stratified/v3.0",
            tier=EvidenceTier.H0_NULL,
        )
    if len(annotation_definitions) != n_cats:
        return Result(
            value=MissingSentinel(
                MissingReason.INVALID_INPUT,
                f"annotation_definitions ({len(annotation_definitions)}) != n_categories ({n_cats}).",
            ),
            stage="stratified_ldsc",
            schema="enter-ldsc/stratified/v3.0",
            tier=EvidenceTier.H0_NULL,
        )

    for adef in annotation_definitions:
        flags.extend(adef.validate())
    if any(f.severity == "BLOCK" for f in flags):
        return Result(
            value=MissingSentinel(MissingReason.INVALID_INPUT, "AnnotationDefinition contract failed validation."),
            stage="stratified_ldsc",
            schema="enter-ldsc/stratified/v3.0",
            flags=tuple(flags),
            tier=EvidenceTier.H0_NULL,
        )

    # Validate LD reference data
    if annot_ld_scores is None and r_matrix is None:
        ld_audit = validate_ld_reference_usage(reference_panel=reference_panel)
        flags.append(
            AuditFlag(
                code="LD_REFERENCE_MISSING",
                severity="BLOCK",
                sheet_id="LDSC-03",
                message="Stratified LDSC requires validated annot_ld_scores or r_matrix.",
            )
        )
        return Result(
            value=MissingSentinel(
                MissingReason.LD_REFERENCE_UNAVAILABLE,
                "Stratified LDSC cannot run without LD scores or an LD matrix.",
            ),
            stage="stratified_ldsc",
            schema="enter-ldsc/stratified/v3.0",
            flags=tuple(flags),
            certificates={"ld_audit": ld_audit, "identifiability_status": IdentifiabilityStatus.LD_REFERENCE_MISSING.value},
            tier=EvidenceTier.H0_NULL,
        )

    if annot_ld_scores is not None:
        l_mat = np.asarray(annot_ld_scores, dtype=np.float64)
        if l_mat.ndim == 1:
            l_mat = l_mat[:, None]
        ld_audit = validate_ld_reference_usage(
            reference_panel=reference_panel,
            ld_scores=l_mat,
            ld_block_ids=explicit_block_ids,
        )
    else:
        assert r_matrix is not None
        ld_audit = validate_ld_reference_usage(
            reference_panel=reference_panel,
            r_matrix=r_matrix,
            ld_block_ids=explicit_block_ids,
        )
        if not ld_audit.ld_data_validated:
            return Result(
                value=MissingSentinel(MissingReason.LD_REFERENCE_UNAVAILABLE, ld_audit.reason or "Invalid r_matrix."),
                stage="stratified_ldsc",
                schema="enter-ldsc/stratified/v3.0",
                flags=tuple(flags),
                certificates={"ld_audit": ld_audit},
                tier=EvidenceTier.H0_NULL,
            )
        l_mat = compute_annotation_ld_scores(r_matrix, a_arr)

    if not ld_audit.ld_data_validated or l_mat.shape != (n_snps, n_cats):
        return Result(
            value=MissingSentinel(MissingReason.INVALID_INPUT, "Annotation LD score matrix shape or validity error."),
            stage="stratified_ldsc",
            schema="enter-ldsc/stratified/v3.0",
            flags=tuple(flags),
            certificates={"ld_audit": ld_audit},
            tier=EvidenceTier.H0_NULL,
        )

    # Filter finite rows
    finite_rows = np.isfinite(c_arr) & np.isfinite(n_arr) & (n_arr > 0.0) & np.all(np.isfinite(l_mat), axis=1)
    if weight_ld_scores is not None:
        w_ld_raw = np.asarray(weight_ld_scores, dtype=np.float64).ravel()
        finite_rows = finite_rows & np.isfinite(w_ld_raw)
    else:
        w_ld_raw = np.sum(l_mat, axis=1)

    c_v = c_arr[finite_rows]
    n_v = n_arr[finite_rows]
    a_v = a_arr[finite_rows]
    l_v = l_mat[finite_rows]
    w_ld_v = w_ld_raw[finite_rows]
    m_reg = len(c_v)

    if m_reg < max(n_cats + 2, 10):
        return Result(
            value=MissingSentinel(MissingReason.INSUFFICIENT_SNPS, f"Only {m_reg} valid regression SNPs."),
            stage="stratified_ldsc",
            schema="enter-ldsc/stratified/v3.0",
            flags=tuple(flags),
            tier=EvidenceTier.H0_NULL,
        )

    chr_v = [chromosomes[i] for i in range(n_snps) if finite_rows[i]] if chromosomes is not None else None
    blk_v = [explicit_block_ids[i] for i in range(n_snps) if finite_rows[i]] if explicit_block_ids is not None else None
    block_codes, block_names, _ = assign_genomic_blocks(
        n_variants=m_reg,
        n_blocks=min(n_blocks, max(2, m_reg // 5)),
        chromosomes=chr_v,
        explicit_block_ids=blk_v,
    )
    n_actual_blocks = len(block_names)

    # Overlap matrix M_{c, c'} = sum_j a_c(j) a_{c'}(j)
    m_overlap = a_v.T @ a_v  # (C, C)
    m_per_cat = np.sum(a_v, axis=0)  # (C,)
    m_total = float(m_reg)
    overlap_frac = np.zeros((n_cats, n_cats), dtype=np.float64)
    for i in range(n_cats):
        for j in range(n_cats):
            denom = float(m_per_cat[i])
            overlap_frac[i, j] = float(m_overlap[i, j] / denom) if denom > 0.0 else 0.0

    # Small-annotation identifiability check per category (LDSC-03)
    eff_blocks_per_cat: List[float] = []
    n_annot_per_cat: List[int] = []
    cat_ident_status: List[IdentifiabilityStatus] = []
    for c_idx in range(n_cats):
        n_ann = int(np.sum(a_v[:, c_idx] > 0.0))
        eff_b = _effective_blocks_for_annotation(a_v[:, c_idx], block_codes, n_actual_blocks)
        n_annot_per_cat.append(n_ann)
        eff_blocks_per_cat.append(eff_b)
        if not annotation_definitions[c_idx].is_baseline:
            if eff_b < float(min_effective_blocks):
                cat_ident_status.append(IdentifiabilityStatus.INSUFFICIENT_EFFECTIVE_LD_BLOCKS)
                flags.append(
                    AuditFlag(
                        code="INSUFFICIENT_EFFECTIVE_LD_BLOCKS",
                        severity="WARNING",
                        sheet_id="LDSC-03",
                        message=(
                            f"Annotation {annotation_definitions[c_idx].name!r} spans only "
                            f"{eff_b:.2f} effective LD blocks (< {min_effective_blocks}); "
                            "partitioned heritability estimate suppressed."
                        ),
                        metrics={"annotation": annotation_definitions[c_idx].name, "effective_blocks": eff_b},
                    )
                )
            elif n_ann < int(min_annotated_snps):
                cat_ident_status.append(IdentifiabilityStatus.ANNOTATION_EFFECT_UNIDENTIFIABLE)
                flags.append(
                    AuditFlag(
                        code="ANNOTATION_EFFECT_UNIDENTIFIABLE",
                        severity="WARNING",
                        sheet_id="LDSC-03",
                        message=(
                            f"Annotation {annotation_definitions[c_idx].name!r} has only "
                            f"{n_ann} annotated SNPs (< {min_annotated_snps})."
                        ),
                        metrics={"annotation": annotation_definitions[c_idx].name, "n_annotated_snps": n_ann},
                    )
                )
            else:
                cat_ident_status.append(IdentifiabilityStatus.IDENTIFIABLE)
        else:
            cat_ident_status.append(IdentifiabilityStatus.IDENTIFIABLE)

    # Design matrix: X = [1, N * l(:, 0), ..., N * l(:, C-1)]
    x_mat = np.column_stack([np.ones(m_reg, dtype=np.float64), n_v[:, None] * l_v])
    total_ld_v = np.sum(l_v, axis=1)

    # Stage 1 weights -> initial fit -> Stage 2 refined weights
    w1 = _slsc_weights(c_v, total_ld_v, w_ld_v, n_v, init_h2=None, m_total=m_total)
    sol1 = qr_wls_fit(x_mat, c_v, w1)
    cond_num = float(sol1.diagnostics.condition_number)

    if (not sol1.diagnostics.estimable) or (not math.isfinite(cond_num)) or (cond_num > max_condition_number):
        global_status = (
            IdentifiabilityStatus.COLLINEAR_ANNOTATIONS
            if sol1.diagnostics.rank < x_mat.shape[1]
            else IdentifiabilityStatus.ANNOTATION_EFFECT_UNIDENTIFIABLE
        )
        flags.append(
            AuditFlag(
                code=global_status.value,
                severity="BLOCK",
                sheet_id="LDSC-03",
                message=(
                    f"S-LDSC design matrix unidentifiable (rank={sol1.diagnostics.rank}/{x_mat.shape[1]}, "
                    f"cond={cond_num:.3e})."
                ),
                metrics={"rank": sol1.diagnostics.rank, "condition_number": cond_num},
            )
        )
        unident_cats = tuple(
            _missing_category(
                name=annotation_definitions[c].name,
                prop_snps=float(m_per_cat[c] / m_total),
                n_annotated=n_annot_per_cat[c],
                eff_blocks=eff_blocks_per_cat[c],
                status=global_status,
                detail="Design matrix rank-deficient or ill-conditioned.",
            )
            for c in range(n_cats)
        )
        m_miss = Lifted.missing(MissingReason.RANK_DEFICIENT, "S-LDSC design matrix unidentifiable.")
        res_unident = StratifiedLDSCResult(
            intercept=m_miss,
            intercept_se=m_miss,
            total_h2=m_miss,
            total_h2_se=m_miss,
            categories=unident_cats,
            annotation_definitions=tuple(annotation_definitions),
            identifiability_status=global_status,
            n_regression_snps=m_reg,
            n_blocks=n_actual_blocks,
            condition_number=cond_num if math.isfinite(cond_num) else float("inf"),
            overlap_matrix=overlap_frac,
            ld_audit=ld_audit,
        )
        return Result(
            value=res_unident,
            stage="stratified_ldsc",
            schema="enter-ldsc/stratified/v3.0",
            flags=tuple(flags),
            certificates={"identifiability_status": global_status.value},
            tier=EvidenceTier.H0_NULL,
        )

    # Check if any non-baseline category failed small-annotation gate before estimating
    any_small_unident = any(st != IdentifiabilityStatus.IDENTIFIABLE for st in cat_ident_status)

    # Stage 2 WLS with refined h2_init
    tau_init = sol1.beta[1:]
    h2_init = float(np.sum(m_per_cat * tau_init))
    w2 = _slsc_weights(c_v, total_ld_v, w_ld_v, n_v, init_h2=h2_init, m_total=m_total)

    jk = wls_block_jackknife(
        x=x_mat,
        y=c_v,
        w=w2,
        n_blocks=n_actual_blocks,
        chromosomes=chr_v,
        explicit_block_ids=blk_v,
        estimator_id="stratified_ldsc_wls",
    )

    intercept_val = float(jk.full_estimate[0])
    tau_vec = jk.full_estimate[1:]
    del_tau = jk.delete_estimates[:, 1:] if jk.delete_estimates.shape[0] >= 2 else np.empty((0, n_cats))

    # Total heritability: h2_tot = sum_j (sum_c a_c(j) tau_c) = m_per_cat @ tau
    # Note: if a baseline (all-1s) category is present, per-SNP var = sum_c a_c(j) tau_c
    total_h2_val = float(m_per_cat @ tau_vec)
    if del_tau.shape[0] >= 2:
        del_total_h2 = del_tau @ m_per_cat
        b_cnt = del_tau.shape[0]
        var_total_h2 = float(((b_cnt - 1.0) / float(b_cnt)) * np.sum((del_total_h2 - np.mean(del_total_h2)) ** 2))
        total_h2_se, _ = evaluate_se_from_variance(var_total_h2)
    else:
        total_h2_se = Lifted.missing(MissingReason.JACKKNIFE_FAILED, "Insufficient valid jackknife blocks.")

    cat_results: List[StratifiedCategoryEstimate] = []
    for c_idx in range(n_cats):
        prop_c = float(m_per_cat[c_idx] / m_total)
        if cat_ident_status[c_idx] != IdentifiabilityStatus.IDENTIFIABLE:
            cat_results.append(
                _missing_category(
                    name=annotation_definitions[c_idx].name,
                    prop_snps=prop_c,
                    n_annotated=n_annot_per_cat[c_idx],
                    eff_blocks=eff_blocks_per_cat[c_idx],
                    status=cat_ident_status[c_idx],
                    detail=(
                        f"Category {annotation_definitions[c_idx].name!r} failed small-annotation "
                        f"identifiability gate ({cat_ident_status[c_idx].value})."
                    ),
                )
            )
            continue

        tau_c = float(tau_vec[c_idx])
        tau_se_l = jk.standard_errors[c_idx + 1]
        if tau_se_l.is_observed and tau_se_l.unwrap() > 0.0:
            z_c = tau_c / tau_se_l.unwrap()
            tau_z_l: Lifted[float] = Lifted.observed(float(z_c))
            tau_p_l: Lifted[float] = Lifted.observed(pvalue_from_z(z_c))
        else:
            tau_z_l = Lifted.missing(MissingReason.DEGENERATE_VARIANCE, "Non-positive tau SE.")
            tau_p_l = Lifted.missing(MissingReason.DEGENERATE_VARIANCE, "Non-positive tau SE.")

        # Overlap-aware partitioned heritability: h2_c = sum_{c'} M_{c, c'} tau_{c'}
        m_row = m_overlap[c_idx, :]
        h2_c = float(m_row @ tau_vec)
        if del_tau.shape[0] >= 2:
            del_h2_c = del_tau @ m_row
            b_cnt = del_tau.shape[0]
            var_h2_c = float(((b_cnt - 1.0) / float(b_cnt)) * np.sum((del_h2_c - np.mean(del_h2_c)) ** 2))
            h2_c_se_l, _ = evaluate_se_from_variance(var_h2_c)
        else:
            h2_c_se_l = Lifted.missing(MissingReason.JACKKNIFE_FAILED, "Insufficient valid jackknife blocks.")

        if total_h2_val > 0.0 and prop_c > 0.0:
            prop_h2_c = float(h2_c / total_h2_val)
            enr_c = float(prop_h2_c / prop_c)
            prop_h2_l: Lifted[float] = Lifted.observed(prop_h2_c)
            enr_l: Lifted[float] = Lifted.observed(enr_c)
            if del_tau.shape[0] >= 2:
                del_tot = del_tau @ m_per_cat
                if np.all(del_tot > 0.0):
                    del_enr = ((del_tau @ m_row) / del_tot) / prop_c
                    b_cnt = del_tau.shape[0]
                    var_enr = float(((b_cnt - 1.0) / float(b_cnt)) * np.sum((del_enr - np.mean(del_enr)) ** 2))
                    enr_se_l, _ = evaluate_se_from_variance(var_enr)
                else:
                    enr_se_l = Lifted.missing(MissingReason.NONPOSITIVE_DENOMINATOR, "Non-positive jackknife total h2.")
            else:
                enr_se_l = Lifted.missing(MissingReason.JACKKNIFE_FAILED, "Insufficient valid jackknife blocks.")
        else:
            prop_h2_l = Lifted.missing(MissingReason.NONPOSITIVE_DENOMINATOR, "Total h2 or prop_snps non-positive.")
            enr_l = Lifted.missing(MissingReason.NONPOSITIVE_DENOMINATOR, "Total h2 or prop_snps non-positive.")
            enr_se_l = Lifted.missing(MissingReason.NONPOSITIVE_DENOMINATOR, "Total h2 or prop_snps non-positive.")

        cat_results.append(
            StratifiedCategoryEstimate(
                name=annotation_definitions[c_idx].name,
                tau=Lifted.observed(tau_c),
                tau_se=tau_se_l,
                tau_z=tau_z_l,
                tau_p=tau_p_l,
                prop_snps=prop_c,
                h2_part=Lifted.observed(h2_c),
                h2_part_se=h2_c_se_l,
                prop_h2=prop_h2_l,
                enrichment=enr_l,
                enrichment_se=enr_se_l,
                n_annotated_snps=n_annot_per_cat[c_idx],
                effective_ld_blocks=eff_blocks_per_cat[c_idx],
                identifiability_status=IdentifiabilityStatus.IDENTIFIABLE,
            )
        )

    overall_ident = (
        IdentifiabilityStatus.INSUFFICIENT_EFFECTIVE_LD_BLOCKS
        if any(st == IdentifiabilityStatus.INSUFFICIENT_EFFECTIVE_LD_BLOCKS for st in cat_ident_status)
        else (
            IdentifiabilityStatus.ANNOTATION_EFFECT_UNIDENTIFIABLE
            if any_small_unident
            else IdentifiabilityStatus.IDENTIFIABLE
        )
    )

    out_obj = StratifiedLDSCResult(
        intercept=Lifted.observed(intercept_val),
        intercept_se=jk.standard_errors[0],
        total_h2=Lifted.observed(total_h2_val),
        total_h2_se=total_h2_se,
        categories=tuple(cat_results),
        annotation_definitions=tuple(annotation_definitions),
        identifiability_status=overall_ident,
        n_regression_snps=m_reg,
        n_blocks=jk.n_valid_blocks,
        condition_number=cond_num,
        overlap_matrix=overlap_frac,
        ld_audit=ld_audit,
        bar_increment=BAR_INCREMENT,
    )
    ev = EvidenceAssessment(
        estimate_status=(
            EstimateStatus.ESTIMATED
            if overall_ident == IdentifiabilityStatus.IDENTIFIABLE
            else EstimateStatus.NOT_IDENTIFIABLE
        ),
        uncertainty_status=jk.status,
        reference_validation=ValidationStatus.INTERNAL_TESTED,
        interpretation_scope=InterpretationScope.MODEL_BASED_PARTITION,
    )
    return Result(
        value=out_obj,
        stage="stratified_ldsc",
        schema="enter-ldsc/stratified/v3.0",
        flags=tuple(flags),
        certificates={
            "identifiability_status": overall_ident.value,
            "ld_execution_status": ld_audit.execution_status.value,
            "ld_digest": ld_audit.ld_digest,
        },
        scale=EvidenceScale.OBSERVED,
        tier=EvidenceTier.H2_PARTITIONED_OR_PAIR_MECHANISM
        if overall_ident == IdentifiabilityStatus.IDENTIFIABLE
        else EvidenceTier.H1_HERITABILITY_OR_RG,
        evidence=ev,
    )
