"""LDSC-01 & LDSC-04: Explicit separation of enrichment engines and binning/LD modes.

Implements ENTER-SIS 2.0 contracts for Study 103E:
  - LDSC-01 (ESI-011): Strictly separates descriptive cis-window mean-chi2 enrichment
    from LD-aware competitive enrichment and genuine stratified LDSC partitioned
    heritability.
  - LDSC-04 (ESI-010, E103-19): Strictly separates physical-distance binning
    (`pos // 10_000`) from empirical LD blocks and reference LD weighting, and
    records an LD backend as EXECUTED only when LD data are actually read and
    validated (rejecting filename-only heuristics such as `'eur' in path.name`).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import t as student_t

from enter_ldsc._compat import pvalue_from_z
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


class EnrichmentEngine(str, Enum):
    """Three explicitly distinct genetic enrichment / heritability engines (LDSC-01)."""

    CIS_WINDOW_CHI2 = "cis_window_chi2"
    LD_AWARE_COMPETITIVE = "ld_aware_competitive"
    STRATIFIED_LDSC = "stratified_ldsc"


class BinningMode(str, Enum):
    """Explicit separation of physical-distance bins from empirical LD modes (LDSC-04)."""

    PHYSICAL_BIN_BALANCED_CHI2 = "physical_bin_balanced_chi2"
    EMPIRICAL_LD_BLOCK_ENRICHMENT = "empirical_ld_block_enrichment"
    REFERENCE_LD_WEIGHTED_ENRICHMENT = "reference_ld_weighted_enrichment"
    ANNOTATION_LDSC = "annotation_ldsc"


class BackendExecutionStatus(str, Enum):
    """Verified LD backend execution status (CORE-06 / ESI-016 / LDSC-04)."""

    NOT_REQUESTED = "NOT_REQUESTED"
    IMPORTED_ONLY = "IMPORTED_ONLY"
    REFERENCE_UNVALIDATED = "REFERENCE_UNVALIDATED"
    EXECUTED = "EXECUTED"
    VALIDATED = "VALIDATED"


@dataclass(frozen=True)
class EngineCapabilitySpec:
    """Declarative capability contract for each EnrichmentEngine (Section 10.1)."""

    engine: EnrichmentEngine
    uses_local_snp_stats: bool
    explicit_ld_modeling: bool
    genome_wide_annotation_regression: bool
    estimates_partitioned_heritability: bool
    default_hypothesis_label: str
    interpretation_scope: InterpretationScope


ENGINE_CAPABILITIES: Dict[EnrichmentEngine, EngineCapabilitySpec] = {
    EnrichmentEngine.CIS_WINDOW_CHI2: EngineCapabilitySpec(
        engine=EnrichmentEngine.CIS_WINDOW_CHI2,
        uses_local_snp_stats=True,
        explicit_ld_modeling=False,
        genome_wide_annotation_regression=False,
        estimates_partitioned_heritability=False,
        default_hypothesis_label="H_5_CIS_WINDOW_GWAS_ENRICHMENT",
        interpretation_scope=InterpretationScope.DESCRIPTIVE,
    ),
    EnrichmentEngine.LD_AWARE_COMPETITIVE: EngineCapabilitySpec(
        engine=EnrichmentEngine.LD_AWARE_COMPETITIVE,
        uses_local_snp_stats=True,
        explicit_ld_modeling=True,
        genome_wide_annotation_regression=False,
        estimates_partitioned_heritability=False,
        default_hypothesis_label="H_5_LD_AWARE_COMPETITIVE_ENRICHMENT",
        interpretation_scope=InterpretationScope.CONDITIONAL_ENRICHMENT,
    ),
    EnrichmentEngine.STRATIFIED_LDSC: EngineCapabilitySpec(
        engine=EnrichmentEngine.STRATIFIED_LDSC,
        uses_local_snp_stats=True,
        explicit_ld_modeling=True,
        genome_wide_annotation_regression=True,
        estimates_partitioned_heritability=True,
        default_hypothesis_label="H_5_PARTITIONED_HERITABILITY",
        interpretation_scope=InterpretationScope.MODEL_BASED_PARTITION,
    ),
}

LEGACY_MISNOMER_LABELS: Tuple[str, ...] = (
    "H_5_CIS_CHI2_PERSISTENCE_HERITABILITY",
)


@dataclass(frozen=True)
class LDReferenceAudit:
    """Provenance record certifying whether LD data were actually read and validated."""

    reference_panel: Optional[str]
    ld_data_read: bool
    ld_data_validated: bool
    n_ld_variants: int
    n_ld_blocks: int
    ld_digest: Optional[str]
    execution_status: BackendExecutionStatus
    filename_heuristic_only: bool = False
    reason: Optional[str] = None


@dataclass(frozen=True)
class EnrichmentResult:
    """Typed output of cis-window or LD-aware competitive enrichment."""

    engine: EnrichmentEngine
    binning_mode: BinningMode
    hypothesis_label: str
    enrichment_ratio: Lifted[float]
    mean_target_chi2: Lifted[float]
    mean_background_chi2: Lifted[float]
    n_target_snps: int
    n_background_snps: int
    n_units: int
    parametric_p: Lifted[float]
    z_score: Lifted[float]
    estimates_partitioned_heritability: bool
    uses_empirical_ld: bool
    ld_audit: LDReferenceAudit
    bar_increment: int = BAR_INCREMENT

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError("BAR_INCREMENT must remain 0 in EnrichmentResult.")
        if self.engine == EnrichmentEngine.CIS_WINDOW_CHI2 and self.estimates_partitioned_heritability:
            raise ValueError(
                "ESI-011 violation: CIS_WINDOW_CHI2 cannot claim partitioned heritability."
            )
        if self.engine == EnrichmentEngine.LD_AWARE_COMPETITIVE and self.estimates_partitioned_heritability:
            raise ValueError(
                "ESI-011 violation: LD_AWARE_COMPETITIVE cannot claim partitioned heritability."
            )
        if self.binning_mode == BinningMode.PHYSICAL_BIN_BALANCED_CHI2 and self.uses_empirical_ld:
            raise ValueError(
                "ESI-010 violation (E103-19): PHYSICAL_BIN_BALANCED_CHI2 cannot claim empirical LD."
            )


def validate_ld_reference_usage(
    reference_panel: Optional[str] = None,
    ld_scores: Optional[np.ndarray] = None,
    ld_block_ids: Optional[Sequence[str]] = None,
    r_matrix: Optional[np.ndarray] = None,
    filename_hint_only: bool = False,
) -> LDReferenceAudit:
    """Validate that LD data were genuinely read and checked (LDSC-04 / ESI-016).

    Rejects filename-only checks such as `any("eur" in p.name.lower() for p in dir)`
    by returning `BackendExecutionStatus.REFERENCE_UNVALIDATED` with `ld_data_read=False`.
    """
    if filename_hint_only:
        return LDReferenceAudit(
            reference_panel=reference_panel,
            ld_data_read=False,
            ld_data_validated=False,
            n_ld_variants=0,
            n_ld_blocks=0,
            ld_digest=None,
            execution_status=BackendExecutionStatus.REFERENCE_UNVALIDATED,
            filename_heuristic_only=True,
            reason=(
                "Filename heuristic alone does not establish LD reference validity "
                "or actual LD computation (LDSC-04 / ESI-016)."
            ),
        )

    hasher = hashlib.sha256()
    n_variants = 0
    n_blocks = 0
    has_any_ld = False

    if r_matrix is not None:
        r_arr = np.asarray(r_matrix, dtype=np.float64)
        if r_arr.ndim != 2 or r_arr.shape[0] != r_arr.shape[1] or r_arr.shape[0] < 2:
            return LDReferenceAudit(
                reference_panel=reference_panel,
                ld_data_read=True,
                ld_data_validated=False,
                n_ld_variants=int(r_arr.shape[0]) if r_arr.ndim >= 1 else 0,
                n_ld_blocks=0,
                ld_digest=None,
                execution_status=BackendExecutionStatus.REFERENCE_UNVALIDATED,
                reason="LD correlation matrix must be square with at least 2 variants.",
            )
        if not np.all(np.isfinite(r_arr)):
            return LDReferenceAudit(
                reference_panel=reference_panel,
                ld_data_read=True,
                ld_data_validated=False,
                n_ld_variants=int(r_arr.shape[0]),
                n_ld_blocks=0,
                ld_digest=None,
                execution_status=BackendExecutionStatus.REFERENCE_UNVALIDATED,
                reason="LD correlation matrix contains non-finite values.",
            )
        if float(np.max(np.abs(r_arr))) > 1.0 + 1e-6:
            return LDReferenceAudit(
                reference_panel=reference_panel,
                ld_data_read=True,
                ld_data_validated=False,
                n_ld_variants=int(r_arr.shape[0]),
                n_ld_blocks=0,
                ld_digest=None,
                execution_status=BackendExecutionStatus.REFERENCE_UNVALIDATED,
                reason="LD correlation matrix entries exceed [-1, 1].",
            )
        has_any_ld = True
        n_variants = int(r_arr.shape[0])
        hasher.update(r_arr.tobytes())

    if ld_scores is not None:
        ld_arr = np.asarray(ld_scores, dtype=np.float64)
        if ld_arr.size == 0 or not np.all(np.isfinite(ld_arr)):
            return LDReferenceAudit(
                reference_panel=reference_panel,
                ld_data_read=True,
                ld_data_validated=False,
                n_ld_variants=int(ld_arr.shape[0]) if ld_arr.ndim >= 1 else 0,
                n_ld_blocks=0,
                ld_digest=None,
                execution_status=BackendExecutionStatus.REFERENCE_UNVALIDATED,
                reason="LD score array is empty or contains non-finite values.",
            )
        has_any_ld = True
        n_variants = max(n_variants, int(ld_arr.shape[0]))
        hasher.update(ld_arr.tobytes())

    if ld_block_ids is not None:
        blk_list = [str(b) for b in ld_block_ids]
        if len(blk_list) == 0:
            return LDReferenceAudit(
                reference_panel=reference_panel,
                ld_data_read=True,
                ld_data_validated=False,
                n_ld_variants=0,
                n_ld_blocks=0,
                ld_digest=None,
                execution_status=BackendExecutionStatus.REFERENCE_UNVALIDATED,
                reason="Empirical LD block ID list is empty.",
            )
        unique_blocks = set(blk_list)
        if len(unique_blocks) < 2:
            return LDReferenceAudit(
                reference_panel=reference_panel,
                ld_data_read=True,
                ld_data_validated=False,
                n_ld_variants=len(blk_list),
                n_ld_blocks=len(unique_blocks),
                ld_digest=None,
                execution_status=BackendExecutionStatus.REFERENCE_UNVALIDATED,
                reason="Empirical LD block partition requires at least 2 distinct blocks.",
            )
        has_any_ld = True
        n_variants = max(n_variants, len(blk_list))
        n_blocks = len(unique_blocks)
        hasher.update(",".join(blk_list).encode("utf-8"))

    if not has_any_ld:
        return LDReferenceAudit(
            reference_panel=reference_panel,
            ld_data_read=False,
            ld_data_validated=False,
            n_ld_variants=0,
            n_ld_blocks=0,
            ld_digest=None,
            execution_status=BackendExecutionStatus.NOT_REQUESTED,
            reason="No LD matrix, LD scores, or empirical LD block definitions were supplied.",
        )

    return LDReferenceAudit(
        reference_panel=reference_panel,
        ld_data_read=True,
        ld_data_validated=True,
        n_ld_variants=n_variants,
        n_ld_blocks=n_blocks,
        ld_digest=hasher.hexdigest()[:16],
        execution_status=BackendExecutionStatus.VALIDATED,
        reason=None,
    )


def assert_engine_claim_compatible(
    engine: EnrichmentEngine,
    binning_mode: BinningMode,
    claimed_partitioned_heritability: bool = False,
    claimed_empirical_ld: bool = False,
    hypothesis_label: Optional[str] = None,
) -> Tuple[AuditFlag, ...]:
    """Audit scientific compatibility between engine/binning mode and stated claims."""
    flags: List[AuditFlag] = []
    spec = ENGINE_CAPABILITIES[engine]

    if claimed_partitioned_heritability and not spec.estimates_partitioned_heritability:
        flags.append(
            AuditFlag(
                code="ESI_011_HERITABILITY_CLAIM_BLOCKED",
                severity="BLOCK",
                sheet_id="LDSC-01",
                message=(
                    f"Engine {engine.value!r} cannot support partitioned heritability claims "
                    "(ESI-011); use STRATIFIED_LDSC with validated LD scores."
                ),
                metrics={"engine": engine.value},
            )
        )

    if claimed_empirical_ld and binning_mode == BinningMode.PHYSICAL_BIN_BALANCED_CHI2:
        flags.append(
            AuditFlag(
                code="ESI_010_PHYSICAL_BIN_AS_LD_BLOCKED",
                severity="BLOCK",
                sheet_id="LDSC-04",
                message=(
                    "Physical-distance bins (pos // bin_size_bp) are not empirical LD blocks "
                    "(ESI-010 / E103-19)."
                ),
                metrics={"binning_mode": binning_mode.value},
            )
        )

    if hypothesis_label is not None and hypothesis_label in LEGACY_MISNOMER_LABELS:
        flags.append(
            AuditFlag(
                code="LDSC_01_LEGACY_HERITABILITY_LABEL_RENAMED",
                severity="WARNING",
                sheet_id="LDSC-01",
                message=(
                    f"Legacy label {hypothesis_label!r} conflates cis-window chi2 enrichment "
                    "with heritability; use 'H_5_CIS_WINDOW_GWAS_ENRICHMENT' instead."
                ),
                metrics={"legacy_label": hypothesis_label},
            )
        )

    return tuple(flags)


def _welch_two_sample_p(x_target: np.ndarray, x_bg: np.ndarray) -> Tuple[Lifted[float], Lifted[float]]:
    """Compute Welch two-sample Z/t statistic and two-sided p-value without variance floors."""
    n1 = len(x_target)
    n2 = len(x_bg)
    if n1 < 2 or n2 < 2:
        return (
            Lifted.missing(MissingReason.INSUFFICIENT_SNPS, "Need >=2 units per group for parametric test."),
            Lifted.missing(MissingReason.INSUFFICIENT_SNPS, "Need >=2 units per group for parametric test."),
        )
    v1 = float(np.var(x_target, ddof=1))
    v2 = float(np.var(x_bg, ddof=1))
    se_sq = v1 / float(n1) + v2 / float(n2)
    if not math.isfinite(se_sq) or se_sq <= 0.0:
        return (
            Lifted.missing(MissingReason.DEGENERATE_VARIANCE, "Non-positive two-sample variance."),
            Lifted.missing(MissingReason.DEGENERATE_VARIANCE, "Non-positive two-sample variance."),
        )
    se = math.sqrt(se_sq)
    diff = float(np.mean(x_target)) - float(np.mean(x_bg))
    t_stat = diff / se
    denom_df = ((v1 / float(n1)) ** 2) / float(n1 - 1) + ((v2 / float(n2)) ** 2) / float(n2 - 1)
    if denom_df > 0.0 and math.isfinite(denom_df):
        df = (se_sq ** 2) / denom_df
        p_val = float(2.0 * student_t.sf(abs(t_stat), df=df))
    else:
        p_val = pvalue_from_z(t_stat)
    return Lifted.observed(float(t_stat)), Lifted.observed(float(p_val))


def run_cis_window_chi2_enrichment(
    chi2: np.ndarray,
    in_target: np.ndarray,
    positions: Optional[np.ndarray] = None,
    bin_size_bp: int = 10_000,
    use_physical_bins: bool = False,
    hypothesis_label: str = "H_5_CIS_WINDOW_GWAS_ENRICHMENT",
    claimed_partitioned_heritability: bool = False,
    claimed_empirical_ld: bool = False,
) -> Result[EnrichmentResult]:
    """Run descriptive cis-window mean-chi2 enrichment (LDSC-01 & LDSC-04).

    Never estimates partitioned heritability (ESI-011) and never labels physical-distance
    bins (`pos // bin_size_bp`) as empirical LD blocks (ESI-010 / E103-19).
    """
    bin_mode = BinningMode.PHYSICAL_BIN_BALANCED_CHI2
    claim_flags = assert_engine_claim_compatible(
        engine=EnrichmentEngine.CIS_WINDOW_CHI2,
        binning_mode=bin_mode,
        claimed_partitioned_heritability=claimed_partitioned_heritability,
        claimed_empirical_ld=claimed_empirical_ld,
        hypothesis_label=hypothesis_label,
    )
    if any(f.severity == "BLOCK" for f in claim_flags):
        return Result(
            value=MissingSentinel(
                MissingReason.INVALID_INPUT,
                "Blocked incompatible scientific claim on CIS_WINDOW_CHI2 engine.",
            ),
            stage="cis_window_chi2_enrichment",
            schema="enter-ldsc/enrichment/v3.0",
            flags=claim_flags,
            scale=EvidenceScale.OBSERVED,
            tier=EvidenceTier.H0_NULL,
        )

    effective_label = (
        "H_5_CIS_WINDOW_GWAS_ENRICHMENT"
        if hypothesis_label in LEGACY_MISNOMER_LABELS
        else hypothesis_label
    )

    c_arr = np.asarray(chi2, dtype=np.float64).ravel()
    t_arr = np.asarray(in_target, dtype=bool).ravel()
    if len(c_arr) != len(t_arr) or len(c_arr) == 0:
        return Result(
            value=MissingSentinel(MissingReason.INVALID_INPUT, "chi2 and in_target length mismatch or empty."),
            stage="cis_window_chi2_enrichment",
            schema="enter-ldsc/enrichment/v3.0",
            flags=claim_flags,
            tier=EvidenceTier.H0_NULL,
        )

    finite_mask = np.isfinite(c_arr)
    c_arr = c_arr[finite_mask]
    t_arr = t_arr[finite_mask]
    pos_arr: Optional[np.ndarray] = None
    if positions is not None:
        pos_full = np.asarray(positions, dtype=np.int64).ravel()
        if len(pos_full) != len(finite_mask):
            return Result(
                value=MissingSentinel(MissingReason.INVALID_INPUT, "positions length mismatch."),
                stage="cis_window_chi2_enrichment",
                schema="enter-ldsc/enrichment/v3.0",
                flags=claim_flags,
                tier=EvidenceTier.H0_NULL,
            )
        pos_arr = pos_full[finite_mask]

    n_target = int(np.sum(t_arr))
    n_bg = int(np.sum(~t_arr))
    if n_target == 0 or n_bg == 0:
        return Result(
            value=MissingSentinel(
                MissingReason.INSUFFICIENT_SNPS,
                f"Both target ({n_target}) and background ({n_bg}) must be non-empty.",
            ),
            stage="cis_window_chi2_enrichment",
            schema="enter-ldsc/enrichment/v3.0",
            flags=claim_flags,
            tier=EvidenceTier.H0_NULL,
        )

    if use_physical_bins and pos_arr is not None:
        if bin_size_bp <= 0:
            raise ValueError("bin_size_bp must be positive.")
        bin_ids = pos_arr // int(bin_size_bp)
        target_bins: Dict[int, List[float]] = {}
        bg_bins: Dict[int, List[float]] = {}
        for idx in range(len(c_arr)):
            b = int(bin_ids[idx])
            if t_arr[idx]:
                if b not in target_bins:
                    target_bins[b] = []
                target_bins[b].append(float(c_arr[idx]))
            else:
                if b not in bg_bins:
                    bg_bins[b] = []
                bg_bins[b].append(float(c_arr[idx]))
        target_unit_vals = np.array([float(np.mean(v)) for v in target_bins.values()], dtype=np.float64)
        bg_unit_vals = np.array([float(np.mean(v)) for v in bg_bins.values()], dtype=np.float64)
        n_units = len(target_bins) + len(bg_bins)
    else:
        target_unit_vals = c_arr[t_arr]
        bg_unit_vals = c_arr[~t_arr]
        n_units = len(c_arr)

    mean_t = float(np.mean(target_unit_vals))
    mean_b = float(np.mean(bg_unit_vals))
    if mean_b <= 0.0 or not math.isfinite(mean_b):
        enr_lifted: Lifted[float] = Lifted.missing(
            MissingReason.NONPOSITIVE_DENOMINATOR,
            "Background mean chi2 is non-positive.",
        )
    else:
        enr_lifted = Lifted.observed(float(mean_t / mean_b))

    z_lifted, p_lifted = _welch_two_sample_p(target_unit_vals, bg_unit_vals)
    ld_audit = validate_ld_reference_usage()

    res_obj = EnrichmentResult(
        engine=EnrichmentEngine.CIS_WINDOW_CHI2,
        binning_mode=bin_mode,
        hypothesis_label=effective_label,
        enrichment_ratio=enr_lifted,
        mean_target_chi2=Lifted.observed(mean_t),
        mean_background_chi2=Lifted.observed(mean_b),
        n_target_snps=n_target,
        n_background_snps=n_bg,
        n_units=n_units,
        parametric_p=p_lifted,
        z_score=z_lifted,
        estimates_partitioned_heritability=False,
        uses_empirical_ld=False,
        ld_audit=ld_audit,
        bar_increment=BAR_INCREMENT,
    )
    ev = EvidenceAssessment(
        estimate_status=EstimateStatus.ESTIMATED if enr_lifted.is_observed else EstimateStatus.NOT_IDENTIFIABLE,
        uncertainty_status=UncertaintyStatus.ESTIMATED if p_lifted.is_observed else UncertaintyStatus.DEGENERATE,
        reference_validation=ValidationStatus.INTERNAL_TESTED,
        interpretation_scope=InterpretationScope.DESCRIPTIVE,
    )
    return Result(
        value=res_obj,
        stage="cis_window_chi2_enrichment",
        schema="enter-ldsc/enrichment/v3.0",
        flags=claim_flags,
        certificates={"engine": EnrichmentEngine.CIS_WINDOW_CHI2.value, "esi_010_011_enforced": True},
        scale=EvidenceScale.OBSERVED,
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
        evidence=ev,
    )


def run_ld_aware_competitive_enrichment(
    chi2: np.ndarray,
    in_target: np.ndarray,
    ld_block_ids: Optional[Sequence[str]] = None,
    ld_scores: Optional[np.ndarray] = None,
    reference_panel: Optional[str] = None,
    filename_hint_only: bool = False,
    hypothesis_label: str = "H_5_LD_AWARE_COMPETITIVE_ENRICHMENT",
) -> Result[EnrichmentResult]:
    """Run LD-aware competitive enrichment requiring validated empirical LD blocks or LD scores.

    Fails closed when LD data are absent, unvalidated, or only inferred from filenames.
    """
    ld_audit = validate_ld_reference_usage(
        reference_panel=reference_panel,
        ld_scores=ld_scores,
        ld_block_ids=ld_block_ids,
        filename_hint_only=filename_hint_only,
    )
    if not ld_audit.ld_data_validated:
        flag = AuditFlag(
            code="LD_REFERENCE_NOT_VALIDATED",
            severity="BLOCK",
            sheet_id="LDSC-04",
            message=ld_audit.reason or "Validated LD blocks or LD scores are required.",
            metrics={"execution_status": ld_audit.execution_status.value},
        )
        return Result(
            value=MissingSentinel(
                MissingReason.LD_REFERENCE_UNAVAILABLE,
                ld_audit.reason or "Validated LD reference data unavailable.",
            ),
            stage="ld_aware_competitive_enrichment",
            schema="enter-ldsc/enrichment/v3.0",
            flags=(flag,),
            certificates={"ld_audit": ld_audit},
            tier=EvidenceTier.H0_NULL,
        )

    c_arr = np.asarray(chi2, dtype=np.float64).ravel()
    t_arr = np.asarray(in_target, dtype=bool).ravel()
    if len(c_arr) != len(t_arr) or len(c_arr) == 0:
        return Result(
            value=MissingSentinel(MissingReason.INVALID_INPUT, "chi2 and in_target length mismatch."),
            stage="ld_aware_competitive_enrichment",
            schema="enter-ldsc/enrichment/v3.0",
            tier=EvidenceTier.H0_NULL,
        )

    finite_mask = np.isfinite(c_arr)
    if ld_block_ids is not None:
        if len(ld_block_ids) != len(c_arr):
            return Result(
                value=MissingSentinel(MissingReason.INVALID_INPUT, "ld_block_ids length mismatch."),
                stage="ld_aware_competitive_enrichment",
                schema="enter-ldsc/enrichment/v3.0",
                tier=EvidenceTier.H0_NULL,
            )
        bin_mode = BinningMode.EMPIRICAL_LD_BLOCK_ENRICHMENT
        target_blks: Dict[str, List[float]] = {}
        bg_blks: Dict[str, List[float]] = {}
        for i in range(len(c_arr)):
            if not finite_mask[i]:
                continue
            blk = str(ld_block_ids[i])
            if t_arr[i]:
                if blk not in target_blks:
                    target_blks[blk] = []
                target_blks[blk].append(float(c_arr[i]))
            else:
                if blk not in bg_blks:
                    bg_blks[blk] = []
                bg_blks[blk].append(float(c_arr[i]))
        if not target_blks or not bg_blks:
            return Result(
                value=MissingSentinel(MissingReason.INSUFFICIENT_SNPS, "Empty target or background LD blocks."),
                stage="ld_aware_competitive_enrichment",
                schema="enter-ldsc/enrichment/v3.0",
                tier=EvidenceTier.H0_NULL,
            )
        t_vals = np.array([float(np.mean(v)) for v in target_blks.values()], dtype=np.float64)
        b_vals = np.array([float(np.mean(v)) for v in bg_blks.values()], dtype=np.float64)
        mean_t = float(np.mean(t_vals))
        mean_b = float(np.mean(b_vals))
        z_lifted, p_lifted = _welch_two_sample_p(t_vals, b_vals)
        n_units = len(target_blks) + len(bg_blks)
    else:
        assert ld_scores is not None
        ld_arr = np.asarray(ld_scores, dtype=np.float64).ravel()
        if len(ld_arr) != len(c_arr):
            return Result(
                value=MissingSentinel(MissingReason.INVALID_INPUT, "ld_scores length mismatch."),
                stage="ld_aware_competitive_enrichment",
                schema="enter-ldsc/enrichment/v3.0",
                tier=EvidenceTier.H0_NULL,
            )
        bin_mode = BinningMode.REFERENCE_LD_WEIGHTED_ENRICHMENT
        valid = finite_mask & np.isfinite(ld_arr) & (ld_arr > 0.0)
        c_v = c_arr[valid]
        t_v = t_arr[valid]
        w_v = 1.0 / np.maximum(ld_arr[valid], 1.0)
        if not np.any(t_v) or not np.any(~t_v):
            return Result(
                value=MissingSentinel(MissingReason.INSUFFICIENT_SNPS, "Empty target or background after LD QC."),
                stage="ld_aware_competitive_enrichment",
                schema="enter-ldsc/enrichment/v3.0",
                tier=EvidenceTier.H0_NULL,
            )
        wt = w_v[t_v]
        wb = w_v[~t_v]
        ct = c_v[t_v]
        cb = c_v[~t_v]
        mean_t = float(np.sum(wt * ct) / np.sum(wt))
        mean_b = float(np.sum(wb * cb) / np.sum(wb))
        # Effective weighted sample sizes (Kish n_eff)
        neff_t = float((np.sum(wt) ** 2) / np.sum(wt * wt))
        neff_b = float((np.sum(wb) ** 2) / np.sum(wb * wb))
        vt = float(np.sum(wt * (ct - mean_t) ** 2) / np.sum(wt))
        vb = float(np.sum(wb * (cb - mean_b) ** 2) / np.sum(wb))
        se_sq = (vt / max(neff_t, 1.0)) + (vb / max(neff_b, 1.0))
        if se_sq > 0.0 and math.isfinite(se_sq):
            z_val = (mean_t - mean_b) / math.sqrt(se_sq)
            z_lifted = Lifted.observed(float(z_val))
            p_lifted = Lifted.observed(pvalue_from_z(z_val))
        else:
            z_lifted = Lifted.missing(MissingReason.DEGENERATE_VARIANCE, "Non-positive LD-weighted variance.")
            p_lifted = Lifted.missing(MissingReason.DEGENERATE_VARIANCE, "Non-positive LD-weighted variance.")
        n_units = int(np.sum(valid))

    enr_lifted = (
        Lifted.observed(float(mean_t / mean_b))
        if (mean_b > 0.0 and math.isfinite(mean_b))
        else Lifted.missing(MissingReason.NONPOSITIVE_DENOMINATOR, "Background mean chi2 is non-positive.")
    )
    res_obj = EnrichmentResult(
        engine=EnrichmentEngine.LD_AWARE_COMPETITIVE,
        binning_mode=bin_mode,
        hypothesis_label=hypothesis_label,
        enrichment_ratio=enr_lifted,
        mean_target_chi2=Lifted.observed(mean_t),
        mean_background_chi2=Lifted.observed(mean_b),
        n_target_snps=int(np.sum(t_arr & finite_mask)),
        n_background_snps=int(np.sum((~t_arr) & finite_mask)),
        n_units=n_units,
        parametric_p=p_lifted,
        z_score=z_lifted,
        estimates_partitioned_heritability=False,
        uses_empirical_ld=True,
        ld_audit=ld_audit,
        bar_increment=BAR_INCREMENT,
    )
    ev = EvidenceAssessment(
        estimate_status=EstimateStatus.ESTIMATED if enr_lifted.is_observed else EstimateStatus.NOT_IDENTIFIABLE,
        uncertainty_status=UncertaintyStatus.ESTIMATED if p_lifted.is_observed else UncertaintyStatus.DEGENERATE,
        reference_validation=ValidationStatus.INTERNAL_TESTED,
        interpretation_scope=InterpretationScope.CONDITIONAL_ENRICHMENT,
    )
    return Result(
        value=res_obj,
        stage="ld_aware_competitive_enrichment",
        schema="enter-ldsc/enrichment/v3.0",
        certificates={"engine": EnrichmentEngine.LD_AWARE_COMPETITIVE.value, "ld_digest": ld_audit.ld_digest},
        scale=EvidenceScale.OBSERVED,
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
        evidence=ev,
    )


def compare_enrichment_engines(results: Sequence[EnrichmentResult]) -> Dict[str, Any]:
    """Compare outputs across multiple EnrichmentEngine runs and audit ESI-010/ESI-011."""
    rows: List[Dict[str, Any]] = []
    engines_seen: List[str] = []
    any_empirical_ld = False
    any_heritability = False

    for r in results:
        engines_seen.append(r.engine.value)
        if r.uses_empirical_ld and r.ld_audit.ld_data_validated:
            any_empirical_ld = True
        if r.estimates_partitioned_heritability:
            any_heritability = True
        rows.append(
            {
                "engine": r.engine.value,
                "binning_mode": r.binning_mode.value,
                "hypothesis_label": r.hypothesis_label,
                "enrichment_ratio": r.enrichment_ratio.unwrap() if r.enrichment_ratio.is_observed else None,
                "parametric_p": r.parametric_p.unwrap() if r.parametric_p.is_observed else None,
                "uses_empirical_ld": r.uses_empirical_ld,
                "ld_execution_status": r.ld_audit.execution_status.value,
                "estimates_partitioned_heritability": r.estimates_partitioned_heritability,
            }
        )

    observed_ratios = [row["enrichment_ratio"] for row in rows if row["enrichment_ratio"] is not None]
    ratio_spread = (
        float(max(observed_ratios) - min(observed_ratios)) if len(observed_ratios) >= 2 else 0.0
    )
    return {
        "n_engines": len(results),
        "engines": engines_seen,
        "any_empirical_ld_executed": any_empirical_ld,
        "any_partitioned_heritability_estimated": any_heritability,
        "enrichment_ratio_spread": ratio_spread,
        "bar_increment": BAR_INCREMENT,
        "rows": rows,
    }
