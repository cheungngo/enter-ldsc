"""LDSC-05, LDSC-06 & LDSC-07: Genome-wide matched nulls, null-model disagreement, and leave-one-out sensitivity.

Implements ENTER-SIS 2.0 contracts for Study 103E:
  - LDSC-05 (E103-20): Genome-wide matched-null builder (`MatchedNullAudit`) with
    background eligibility accounting, match-distance distribution, explicit with- vs.
    without-replacement policies, covariate balance, effective null diversity, and
    small-background extrapolation warnings.
  - LDSC-06: `NullModelComparison` classifying parametric vs. empirical disagreement
    into `CONSISTENT`, `DIFFERENT_NULL_HYPOTHESES`, `MATCHING_SUPPORT_LIMITED`,
    `LOCUS_DOMINATED`, `MONTE_CARLO_RESOLUTION_LIMITED`, or
    `MATERIAL_UNRESOLVED_DISAGREEMENT` (never silently picking the smaller p-value).
  - LDSC-07 (E103-21): Leave-one-out sensitivity strictly separating
    `LEAVE_ONE_GENE_OUT`, `LEAVE_ONE_GENOMIC_REGION_OUT`, and `LEAVE_ONE_LD_BLOCK_OUT`,
    applying consistent exclusion to target and background variants.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from enter_ldsc.enrichment_engines import _welch_two_sample_p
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


class ReplacementPolicy(str, Enum):
    """Explicit control-sampling policy for matched-null draws (LDSC-05)."""

    WITHOUT_REPLACEMENT = "without_replacement"
    WITH_REPLACEMENT = "with_replacement"


class NullDisagreementClass(str, Enum):
    """Classification of parametric vs. empirical null disagreement (LDSC-06)."""

    CONSISTENT = "CONSISTENT"
    DIFFERENT_NULL_HYPOTHESES = "DIFFERENT_NULL_HYPOTHESES"
    MATCHING_SUPPORT_LIMITED = "MATCHING_SUPPORT_LIMITED"
    LOCUS_DOMINATED = "LOCUS_DOMINATED"
    MONTE_CARLO_RESOLUTION_LIMITED = "MONTE_CARLO_RESOLUTION_LIMITED"
    MATERIAL_UNRESOLVED_DISAGREEMENT = "MATERIAL_UNRESOLVED_DISAGREEMENT"


class LeaveOneOutMode(str, Enum):
    """Three explicitly distinct leave-one-out exclusion granularities (LDSC-07 / E103-21)."""

    LEAVE_ONE_GENE_OUT = "LEAVE_ONE_GENE_OUT"
    LEAVE_ONE_GENOMIC_REGION_OUT = "LEAVE_ONE_GENOMIC_REGION_OUT"
    LEAVE_ONE_LD_BLOCK_OUT = "LEAVE_ONE_LD_BLOCK_OUT"


@dataclass(frozen=True)
class GeneFeatureRecord:
    """Per-gene summary record for genome-wide matched-null sampling (LDSC-05)."""

    gene_id: str
    chi2_stat: float
    gene_length: float
    n_variants: int
    mean_ld_score: float
    chrom: str = "1"
    ld_block_id: Optional[str] = None
    maf_mean: Optional[float] = None


@dataclass(frozen=True)
class MatchedNullAudit:
    """Comprehensive diagnostic audit of genome-wide matched-null enrichment (LDSC-05)."""

    requested_background_n: int
    eligible_background_n: int
    unique_available_controls: int
    n_target_genes: int
    n_permutations: int
    replacement_policy: ReplacementPolicy
    match_distance_median: Lifted[float]
    match_distance_p95: Lifted[float]
    match_distance_max: Lifted[float]
    covariate_balance_smd: Dict[str, float]
    replacement_frequency: float
    target_overlap_count: int
    effective_null_diversity: float
    observed_stat: float
    null_mean: float
    null_sd: Lifted[float]
    empirical_p: float
    empirical_resolution: float
    at_resolution_floor: bool
    extrapolation_warning: bool
    support_adequate: bool
    bar_increment: int = BAR_INCREMENT

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError("BAR_INCREMENT must remain 0 in MatchedNullAudit.")


@dataclass(frozen=True)
class NullModelComparison:
    """Structured diagnostic comparing parametric and empirical null p-values (LDSC-06)."""

    parametric_estimand: str
    empirical_estimand: str
    parametric_p: Lifted[float]
    empirical_p: Lifted[float]
    empirical_resolution: float
    calibration_status: str
    matched_control_support: str
    locus_dependence_status: str
    disagreement_classification: NullDisagreementClass
    evidence_ceiling_imposed: bool
    flags: Tuple[AuditFlag, ...]
    bar_increment: int = BAR_INCREMENT

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError("BAR_INCREMENT must remain 0 in NullModelComparison.")


@dataclass(frozen=True)
class LeaveOneOutEntry:
    """Single leave-one-unit-out sensitivity row (LDSC-07)."""

    excluded_unit: str
    mode: LeaveOneOutMode
    enrichment_without: Lifted[float]
    delta_enrichment: Lifted[float]
    p_without: Lifted[float]
    delta_p: Lifted[float]
    sign_reversed: bool
    n_target_snps_removed: int
    n_shared_snps_removed: int
    remaining_coverage_fraction: float


@dataclass(frozen=True)
class LeaveOneOutReport:
    """Complete leave-one-out sensitivity report across genes, regions, or LD blocks (LDSC-07)."""

    mode: LeaveOneOutMode
    baseline_enrichment: float
    baseline_p: Lifted[float]
    entries: Tuple[LeaveOneOutEntry, ...]
    max_effect_change: float
    max_p_change: Lifted[float]
    any_sign_reversal: bool
    effective_contributing_loci: float
    total_shared_variants_removed: int
    min_remaining_coverage: float
    locus_dominated: bool
    bar_increment: int = BAR_INCREMENT

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError("BAR_INCREMENT must remain 0 in LeaveOneOutReport.")


def _feature_matrix(records: Sequence[GeneFeatureRecord]) -> Tuple[np.ndarray, Tuple[str, ...]]:
    names = ("log_gene_length", "log_n_variants", "mean_ld_score")
    rows = []
    for r in records:
        rows.append(
            [
                math.log1p(max(float(r.gene_length), 0.0)),
                math.log1p(max(float(r.n_variants), 0.0)),
                float(r.mean_ld_score),
            ]
        )
    return np.asarray(rows, dtype=np.float64), names


def run_matched_null_enrichment(
    targets: Sequence[GeneFeatureRecord],
    background: Sequence[GeneFeatureRecord],
    n_permutations: int = 1000,
    k_neighbors: int = 20,
    replacement_policy: ReplacementPolicy = ReplacementPolicy.WITHOUT_REPLACEMENT,
    seed: int = 42,
    min_eligible_background: int = 250,
    min_background_ratio: float = 15.0,
    max_median_distance: float = 1.5,
) -> Result[MatchedNullAudit]:
    """Build a genome-wide matched null with explicit eligibility and diversity diagnostics (LDSC-05)."""
    flags: List[AuditFlag] = []
    n_targets = len(targets)
    n_req_bg = len(background)

    if n_targets == 0 or n_req_bg == 0 or n_permutations <= 0:
        return Result(
            value=MissingSentinel(
                MissingReason.INVALID_INPUT,
                "targets, background, and n_permutations must be non-empty/positive.",
            ),
            stage="matched_null_enrichment",
            schema="enter-ldsc/null_audit/v3.0",
            tier=EvidenceTier.H0_NULL,
        )

    target_ids = {t.gene_id for t in targets}
    target_blocks = {t.ld_block_id for t in targets if t.ld_block_id is not None}

    eligible_bg: List[GeneFeatureRecord] = []
    overlap_count = 0
    for rec in background:
        in_target_id = rec.gene_id in target_ids
        in_target_blk = (rec.ld_block_id is not None) and (rec.ld_block_id in target_blocks)
        if in_target_id or in_target_blk:
            overlap_count += 1
            continue
        if (
            math.isfinite(rec.chi2_stat)
            and math.isfinite(rec.gene_length)
            and math.isfinite(rec.mean_ld_score)
            and rec.n_variants > 0
        ):
            eligible_bg.append(rec)

    n_elig = len(eligible_bg)
    if n_elig < n_targets and replacement_policy == ReplacementPolicy.WITHOUT_REPLACEMENT:
        flags.append(
            AuditFlag(
                code="INSUFFICIENT_UNIQUE_CONTROLS",
                severity="BLOCK",
                sheet_id="LDSC-05",
                message=(
                    f"Only {n_elig} eligible background controls available for {n_targets} targets "
                    "under WITHOUT_REPLACEMENT policy."
                ),
                metrics={"eligible_background_n": n_elig, "n_target_genes": n_targets},
            )
        )
        return Result(
            value=MissingSentinel(
                MissingReason.INSUFFICIENT_SNPS,
                "Not enough eligible controls for matching without replacement.",
            ),
            stage="matched_null_enrichment",
            schema="enter-ldsc/null_audit/v3.0",
            flags=tuple(flags),
            tier=EvidenceTier.H0_NULL,
        )

    if n_elig == 0:
        return Result(
            value=MissingSentinel(MissingReason.INSUFFICIENT_SNPS, "No eligible background controls."),
            stage="matched_null_enrichment",
            schema="enter-ldsc/null_audit/v3.0",
            tier=EvidenceTier.H0_NULL,
        )

    x_t, feat_names = _feature_matrix(targets)
    x_b, _ = _feature_matrix(eligible_bg)

    # Standardize using background distribution
    mu = np.mean(x_b, axis=0)
    sd = np.std(x_b, axis=0, ddof=1) if n_elig > 1 else np.ones(x_b.shape[1], dtype=np.float64)
    sd_safe = np.where(sd > 1e-12, sd, 1.0)
    zt = (x_t - mu[None, :]) / sd_safe[None, :]
    zb = (x_b - mu[None, :]) / sd_safe[None, :]

    # Pairwise standardized Euclidean distances (n_targets, n_elig)
    diff = zt[:, None, :] - zb[None, :, :]
    dist_mat = np.sqrt(np.sum(diff * diff, axis=2))

    k_eff = max(1, min(int(k_neighbors), n_elig))
    neighbor_indices = np.argsort(dist_mat, axis=1)[:, :k_eff]
    unique_avail_controls = len(set(neighbor_indices.ravel().tolist()))

    bg_chi2 = np.array([r.chi2_stat for r in eligible_bg], dtype=np.float64)
    obs_stat = float(np.mean([r.chi2_stat for r in targets]))

    rng = np.random.default_rng(int(seed))
    null_stats = np.empty(n_permutations, dtype=np.float64)
    draw_distances: List[float] = []
    control_usage = np.zeros(n_elig, dtype=np.int64)
    draws_with_duplicates = 0
    sampled_feature_sum = np.zeros(x_b.shape[1], dtype=np.float64)
    sampled_count = 0

    for p_idx in range(n_permutations):
        chosen: List[int] = []
        used_in_draw: set[int] = set()
        had_dup = False
        # Randomize target ordering per permutation for fair without-replacement matching
        order = rng.permutation(n_targets)
        for t_idx in order:
            pool = neighbor_indices[int(t_idx)]
            if replacement_policy == ReplacementPolicy.WITHOUT_REPLACEMENT:
                avail = [int(c) for c in pool if int(c) not in used_in_draw]
                if avail:
                    pick = int(avail[int(rng.integers(0, len(avail)))])
                else:
                    # Expand to closest unused control in eligible background
                    full_order = np.argsort(dist_mat[int(t_idx)])
                    pick = -1
                    for cand in full_order:
                        c_int = int(cand)
                        if c_int not in used_in_draw:
                            pick = c_int
                            break
                    if pick < 0:
                        pick = int(pool[0])
                        had_dup = True
            else:
                pick = int(pool[int(rng.integers(0, len(pool)))])
                if pick in used_in_draw:
                    had_dup = True
            used_in_draw.add(pick)
            chosen.append(pick)
            control_usage[pick] += 1
            draw_distances.append(float(dist_mat[int(t_idx), pick]))
            sampled_feature_sum += x_b[pick]
            sampled_count += 1

        if had_dup:
            draws_with_duplicates += 1
        null_stats[p_idx] = float(np.mean(bg_chi2[chosen]))

    rep_freq = float(draws_with_duplicates / float(n_permutations))
    usage_total = float(np.sum(control_usage))
    if usage_total > 0.0:
        probs = control_usage[control_usage > 0] / usage_total
        eff_diversity = float(1.0 / float(np.sum(probs * probs)))
    else:
        eff_diversity = 0.0

    # Covariate balance SMD between target mean and sampled null mean
    null_feat_mean = sampled_feature_sum / float(max(sampled_count, 1))
    target_feat_mean = np.mean(x_t, axis=0)
    smd: Dict[str, float] = {}
    for j, fname in enumerate(feat_names):
        smd[fname] = float((target_feat_mean[j] - null_feat_mean[j]) / sd_safe[j])

    d_arr = np.asarray(draw_distances, dtype=np.float64)
    d_med = Lifted.observed(float(np.median(d_arr)))
    d_p95 = Lifted.observed(float(np.percentile(d_arr, 95)))
    d_max = Lifted.observed(float(np.max(d_arr)))

    n_ge = int(np.sum(null_stats >= obs_stat))
    emp_p = float((1 + n_ge) / float(n_permutations + 1))
    emp_res = float(1.0 / float(n_permutations + 1))
    at_floor = bool(n_ge == 0)

    null_mean = float(np.mean(null_stats))
    null_sd_raw = float(np.std(null_stats, ddof=1)) if n_permutations > 1 else float("nan")
    null_sd_l = (
        Lifted.observed(null_sd_raw)
        if (math.isfinite(null_sd_raw) and null_sd_raw > 0.0)
        else Lifted.missing(MissingReason.DEGENERATE_VARIANCE, "Null statistic SD is non-positive.")
    )

    small_bg = (n_elig < int(min_eligible_background)) or (n_elig < int(math.ceil(min_background_ratio * n_targets)))
    poor_match = float(np.median(d_arr)) > float(max_median_distance)
    low_div = eff_diversity < float(max(2 * n_targets, 10))
    extrap_warn = bool(small_bg or poor_match or low_div)
    support_ok = not extrap_warn

    if extrap_warn:
        flags.append(
            AuditFlag(
                code="MATCHED_NULL_EXTRAPOLATION_WARNING",
                severity="WARNING",
                sheet_id="LDSC-05",
                message=(
                    f"Matched-null support is limited (eligible_bg={n_elig}, "
                    f"eff_diversity={eff_diversity:.1f}, median_dist={float(np.median(d_arr)):.2f}); "
                    "empirical p-values may not reflect a genome-wide null (E103-20)."
                ),
                metrics={
                    "eligible_background_n": n_elig,
                    "effective_null_diversity": eff_diversity,
                    "match_distance_median": float(np.median(d_arr)),
                },
            )
        )
    if at_floor:
        flags.append(
            AuditFlag(
                code="EMPIRICAL_P_AT_RESOLUTION_FLOOR",
                severity="INFO",
                sheet_id="LDSC-05",
                message=f"Empirical p={emp_p:.6g} is at Monte Carlo resolution floor 1/(B+1).",
                metrics={"empirical_p": emp_p, "n_permutations": n_permutations},
            )
        )

    audit = MatchedNullAudit(
        requested_background_n=n_req_bg,
        eligible_background_n=n_elig,
        unique_available_controls=unique_avail_controls,
        n_target_genes=n_targets,
        n_permutations=n_permutations,
        replacement_policy=replacement_policy,
        match_distance_median=d_med,
        match_distance_p95=d_p95,
        match_distance_max=d_max,
        covariate_balance_smd=smd,
        replacement_frequency=rep_freq,
        target_overlap_count=overlap_count,
        effective_null_diversity=eff_diversity,
        observed_stat=obs_stat,
        null_mean=null_mean,
        null_sd=null_sd_l,
        empirical_p=emp_p,
        empirical_resolution=emp_res,
        at_resolution_floor=at_floor,
        extrapolation_warning=extrap_warn,
        support_adequate=support_ok,
        bar_increment=BAR_INCREMENT,
    )
    ev = EvidenceAssessment(
        estimate_status=EstimateStatus.ESTIMATED if support_ok else EstimateStatus.ESTIMATED_UNSTABLE,
        uncertainty_status=UncertaintyStatus.ESTIMATED if null_sd_l.is_observed else UncertaintyStatus.DEGENERATE,
        reference_validation=ValidationStatus.INTERNAL_TESTED,
        interpretation_scope=InterpretationScope.CONDITIONAL_ENRICHMENT,
    )
    return Result(
        value=audit,
        stage="matched_null_enrichment",
        schema="enter-ldsc/null_audit/v3.0",
        flags=tuple(flags),
        certificates={"support_adequate": support_ok, "extrapolation_warning": extrap_warn},
        scale=EvidenceScale.OBSERVED,
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
        evidence=ev,
    )


def compare_null_models(
    parametric_p: Optional[float],
    empirical_p: Optional[float],
    n_permutations: int,
    parametric_estimand: str = "unconditional_mean_chi2_difference",
    empirical_estimand: str = "covariate_matched_gene_set_permutation",
    matched_null_audit: Optional[MatchedNullAudit] = None,
    locus_dominated: bool = False,
    alpha: float = 0.05,
    different_null_hypotheses: bool = False,
) -> NullModelComparison:
    """Diagnose agreement or disagreement between parametric and empirical p-values (LDSC-06)."""
    flags: List[AuditFlag] = []
    emp_res = float(1.0 / float(max(n_permutations, 1) + 1))

    p_param_l = (
        Lifted.observed(float(parametric_p))
        if (parametric_p is not None and math.isfinite(float(parametric_p)))
        else Lifted.missing(MissingReason.NOT_EVALUATED, "Parametric p-value unavailable.")
    )
    p_emp_l = (
        Lifted.observed(float(empirical_p))
        if (empirical_p is not None and math.isfinite(float(empirical_p)))
        else Lifted.missing(MissingReason.NOT_EVALUATED, "Empirical p-value unavailable.")
    )

    support_limited = bool(
        matched_null_audit is not None and (matched_null_audit.extrapolation_warning or not matched_null_audit.support_adequate)
    )
    at_floor = bool(
        (matched_null_audit is not None and matched_null_audit.at_resolution_floor)
        or (p_emp_l.is_observed and p_emp_l.unwrap() <= emp_res * 1.0001)
    )

    support_str = "LIMITED" if support_limited else ("ADEQUATE" if matched_null_audit is not None else "UNAUDITED")
    locus_str = "LOCUS_DOMINATED" if locus_dominated else "DISTRIBUTED"

    if p_param_l.is_missing or p_emp_l.is_missing:
        cls = NullDisagreementClass.MATERIAL_UNRESOLVED_DISAGREEMENT
        cal = "INCOMPLETE"
        ceiling = True
    else:
        pp = p_param_l.unwrap()
        pe = p_emp_l.unwrap()
        param_sig = pp < alpha
        emp_sig = pe < alpha
        if pp > 0.0 and pe > 0.0:
            ratio = pp / pe
            divergent = (param_sig != emp_sig) or (ratio >= 10.0) or (ratio <= 0.1)
        else:
            divergent = (param_sig != emp_sig) or (pp != pe)

        if not divergent:
            if at_floor and emp_res > alpha / 5.0:
                cls = NullDisagreementClass.MONTE_CARLO_RESOLUTION_LIMITED
                cal = "RESOLUTION_LIMITED"
                ceiling = False
            else:
                cls = NullDisagreementClass.CONSISTENT
                cal = "CALIBRATED"
                ceiling = False
        else:
            if support_limited:
                cls = NullDisagreementClass.MATCHING_SUPPORT_LIMITED
                cal = "DISAGREEMENT_SUPPORT_LIMITED"
                ceiling = True
            elif locus_dominated:
                cls = NullDisagreementClass.LOCUS_DOMINATED
                cal = "DISAGREEMENT_LOCUS_DOMINATED"
                ceiling = True
            elif at_floor and emp_res >= 0.005:
                cls = NullDisagreementClass.MONTE_CARLO_RESOLUTION_LIMITED
                cal = "RESOLUTION_LIMITED"
                ceiling = True
            elif different_null_hypotheses:
                cls = NullDisagreementClass.DIFFERENT_NULL_HYPOTHESES
                cal = "NON_EQUIVALENT_NULLS"
                ceiling = False
            else:
                cls = NullDisagreementClass.MATERIAL_UNRESOLVED_DISAGREEMENT
                cal = "UNRESOLVED_DISAGREEMENT"
                ceiling = True

    if ceiling:
        flags.append(
            AuditFlag(
                code="NULL_MODEL_EVIDENCE_CEILING",
                severity="WARNING",
                sheet_id="LDSC-06",
                message=(
                    f"Null-model disagreement ({cls.value}) imposes an evidence ceiling; "
                    "do not silently select the more favorable p-value."
                ),
                metrics={"classification": cls.value},
            )
        )

    return NullModelComparison(
        parametric_estimand=parametric_estimand,
        empirical_estimand=empirical_estimand,
        parametric_p=p_param_l,
        empirical_p=p_emp_l,
        empirical_resolution=emp_res,
        calibration_status=cal,
        matched_control_support=support_str,
        locus_dependence_status=locus_str,
        disagreement_classification=cls,
        evidence_ceiling_imposed=ceiling,
        flags=tuple(flags),
        bar_increment=BAR_INCREMENT,
    )


def run_leave_one_out_sensitivity(
    chi2: np.ndarray,
    in_target: np.ndarray,
    snp_gene_ids: Sequence[Optional[str]],
    snp_region_ids: Optional[Sequence[Optional[str]]] = None,
    snp_ld_block_ids: Optional[Sequence[Optional[str]]] = None,
    mode: LeaveOneOutMode = LeaveOneOutMode.LEAVE_ONE_LD_BLOCK_OUT,
    claimed_locus_deletion: bool = False,
) -> Result[LeaveOneOutReport]:
    """Run leave-one-gene, leave-one-region, or leave-one-LD-block-out sensitivity (LDSC-07 / E103-21).

    Applies consistent exclusion to both target and background variants and blocks
    mislabeling `LEAVE_ONE_GENE_OUT` as locus/LD-block deletion (E103-21).
    """
    flags: List[AuditFlag] = []

    if mode == LeaveOneOutMode.LEAVE_ONE_GENE_OUT and claimed_locus_deletion:
        flags.append(
            AuditFlag(
                code="E103_21_GENE_DELETION_NOT_LOCUS_DELETION",
                severity="BLOCK",
                sheet_id="LDSC-07",
                message=(
                    "LEAVE_ONE_GENE_OUT cannot be labeled locus or LD-block deletion (E103-21); "
                    "use LEAVE_ONE_GENOMIC_REGION_OUT or LEAVE_ONE_LD_BLOCK_OUT."
                ),
                metrics={"mode": mode.value},
            )
        )
        return Result(
            value=MissingSentinel(
                MissingReason.INVALID_INPUT,
                "Gene deletion cannot be certified as locus deletion (E103-21).",
            ),
            stage="leave_one_out_sensitivity",
            schema="enter-ldsc/loo/v3.0",
            flags=tuple(flags),
            tier=EvidenceTier.H0_NULL,
        )

    c_arr = np.asarray(chi2, dtype=np.float64).ravel()
    t_arr = np.asarray(in_target, dtype=bool).ravel()
    n_snps = len(c_arr)

    if len(t_arr) != n_snps or len(snp_gene_ids) != n_snps or n_snps == 0:
        return Result(
            value=MissingSentinel(MissingReason.INVALID_INPUT, "Input length mismatch in leave-one-out sensitivity."),
            stage="leave_one_out_sensitivity",
            schema="enter-ldsc/loo/v3.0",
            tier=EvidenceTier.H0_NULL,
        )

    if mode == LeaveOneOutMode.LEAVE_ONE_GENE_OUT:
        unit_ids = [str(u) if u is not None else "" for u in snp_gene_ids]
    elif mode == LeaveOneOutMode.LEAVE_ONE_GENOMIC_REGION_OUT:
        if snp_region_ids is None or len(snp_region_ids) != n_snps:
            return Result(
                value=MissingSentinel(
                    MissingReason.INPUT_MISSING,
                    "snp_region_ids required for LEAVE_ONE_GENOMIC_REGION_OUT.",
                ),
                stage="leave_one_out_sensitivity",
                schema="enter-ldsc/loo/v3.0",
                tier=EvidenceTier.H0_NULL,
            )
        unit_ids = [str(u) if u is not None else "" for u in snp_region_ids]
    else:
        if snp_ld_block_ids is None or len(snp_ld_block_ids) != n_snps:
            return Result(
                value=MissingSentinel(
                    MissingReason.LD_REFERENCE_UNAVAILABLE,
                    "snp_ld_block_ids required for LEAVE_ONE_LD_BLOCK_OUT.",
                ),
                stage="leave_one_out_sensitivity",
                schema="enter-ldsc/loo/v3.0",
                tier=EvidenceTier.H0_NULL,
            )
        unit_ids = [str(u) if u is not None else "" for u in snp_ld_block_ids]

    finite = np.isfinite(c_arr)
    c_arr = c_arr[finite]
    t_arr = t_arr[finite]
    unit_ids = [unit_ids[i] for i in range(n_snps) if finite[i]]
    n_total_target = int(np.sum(t_arr))
    n_total_bg = int(np.sum(~t_arr))
    if n_total_target == 0 or n_total_bg == 0:
        return Result(
            value=MissingSentinel(MissingReason.INSUFFICIENT_SNPS, "Empty target or background."),
            stage="leave_one_out_sensitivity",
            schema="enter-ldsc/loo/v3.0",
            tier=EvidenceTier.H0_NULL,
        )

    base_mean_t = float(np.mean(c_arr[t_arr]))
    base_mean_b = float(np.mean(c_arr[~t_arr]))
    if base_mean_b <= 0.0:
        return Result(
            value=MissingSentinel(MissingReason.NONPOSITIVE_DENOMINATOR, "Non-positive baseline background chi2."),
            stage="leave_one_out_sensitivity",
            schema="enter-ldsc/loo/v3.0",
            tier=EvidenceTier.H0_NULL,
        )
    base_enr = float(base_mean_t / base_mean_b)
    _, base_p_l = _welch_two_sample_p(c_arr[t_arr], c_arr[~t_arr])

    # Identify unique units that contain at least one target variant
    target_units: List[str] = []
    seen_units: set[str] = set()
    for i, u in enumerate(unit_ids):
        if t_arr[i] and u and u not in seen_units:
            seen_units.add(u)
            target_units.append(u)

    entries: List[LeaveOneOutEntry] = []
    effect_drops: List[float] = []
    p_changes: List[float] = []
    any_sign_rev = False
    total_shared_removed = 0
    min_cov = 1.0

    for u in target_units:
        in_u = np.array([uid == u for uid in unit_ids], dtype=bool)
        # Consistent exclusion from BOTH target and background
        keep = ~in_u
        n_t_rem = int(np.sum(in_u & t_arr))
        n_bg_rem = int(np.sum(in_u & (~t_arr)))
        total_shared_removed += n_bg_rem
        rem_cov = float(np.sum(keep & t_arr) / float(n_total_target))
        min_cov = min(min_cov, rem_cov)

        keep_t = keep & t_arr
        keep_b = keep & (~t_arr)
        if not np.any(keep_t) or not np.any(keep_b):
            enr_wo = Lifted.missing(MissingReason.INSUFFICIENT_SNPS, f"Excluding {u} leaves empty group.")
            d_enr = Lifted.missing(MissingReason.INSUFFICIENT_SNPS, "Cannot compute delta.")
            p_wo = Lifted.missing(MissingReason.INSUFFICIENT_SNPS, "Cannot compute p.")
            d_p = Lifted.missing(MissingReason.INSUFFICIENT_SNPS, "Cannot compute delta_p.")
            sign_rev = False
        else:
            mt = float(np.mean(c_arr[keep_t]))
            mb = float(np.mean(c_arr[keep_b]))
            if mb > 0.0:
                ew = float(mt / mb)
                de = float(base_enr - ew)
                enr_wo = Lifted.observed(ew)
                d_enr = Lifted.observed(de)
                effect_drops.append(max(de, 0.0))
                sign_rev = bool((base_enr - 1.0) * (ew - 1.0) < 0.0)
                if sign_rev:
                    any_sign_rev = True
            else:
                enr_wo = Lifted.missing(MissingReason.NONPOSITIVE_DENOMINATOR, "Non-positive background mean.")
                d_enr = Lifted.missing(MissingReason.NONPOSITIVE_DENOMINATOR, "Non-positive background mean.")
                sign_rev = False
            _, p_wo = _welch_two_sample_p(c_arr[keep_t], c_arr[keep_b])
            if p_wo.is_observed and base_p_l.is_observed:
                dp_val = float(p_wo.unwrap() - base_p_l.unwrap())
                d_p = Lifted.observed(dp_val)
                p_changes.append(abs(dp_val))
            else:
                d_p = Lifted.missing(MissingReason.NOT_EVALUATED, "P-value unavailable.")

        entries.append(
            LeaveOneOutEntry(
                excluded_unit=u,
                mode=mode,
                enrichment_without=enr_wo,
                delta_enrichment=d_enr,
                p_without=p_wo,
                delta_p=d_p,
                sign_reversed=sign_rev,
                n_target_snps_removed=n_t_rem,
                n_shared_snps_removed=n_bg_rem,
                remaining_coverage_fraction=rem_cov,
            )
        )

    abs_changes = [abs(e.delta_enrichment.unwrap()) for e in entries if e.delta_enrichment.is_observed]
    max_eff_change = float(max(abs_changes)) if abs_changes else 0.0
    max_p_change = (
        Lifted.observed(float(max(p_changes)))
        if p_changes
        else Lifted.missing(MissingReason.NOT_EVALUATED, "No valid p-value deltas.")
    )

    pos_drops = np.array([d for d in effect_drops if d > 0.0], dtype=np.float64)
    if len(pos_drops) > 0:
        s_pos = float(np.sum(pos_drops))
        shares = pos_drops / s_pos
        eff_loci = float(1.0 / float(np.sum(shares * shares)))
    else:
        eff_loci = float(len(target_units))

    # Locus-dominated if removing 1 unit removes >40% of excess enrichment or eff_loci < 2
    excess = max(base_enr - 1.0, 0.0)
    locus_dom = bool(
        (excess > 0.0 and max_eff_change > 0.4 * excess)
        or (len(target_units) >= 2 and eff_loci < 2.0)
        or any_sign_rev
    )
    if locus_dom:
        flags.append(
            AuditFlag(
                code="LOCUS_DOMINATED_ENRICHMENT",
                severity="WARNING",
                sheet_id="LDSC-07",
                message=(
                    f"Enrichment is sensitive to single-unit exclusion under {mode.value} "
                    f"(max_effect_change={max_eff_change:.3f}, effective_loci={eff_loci:.2f})."
                ),
                metrics={"max_effect_change": max_eff_change, "effective_contributing_loci": eff_loci},
            )
        )

    rep = LeaveOneOutReport(
        mode=mode,
        baseline_enrichment=base_enr,
        baseline_p=base_p_l,
        entries=tuple(entries),
        max_effect_change=max_eff_change,
        max_p_change=max_p_change,
        any_sign_reversal=any_sign_rev,
        effective_contributing_loci=eff_loci,
        total_shared_variants_removed=total_shared_removed,
        min_remaining_coverage=min_cov,
        locus_dominated=locus_dom,
        bar_increment=BAR_INCREMENT,
    )
    return Result(
        value=rep,
        stage="leave_one_out_sensitivity",
        schema="enter-ldsc/loo/v3.0",
        flags=tuple(flags),
        certificates={"mode": mode.value, "locus_dominated": locus_dom},
        scale=EvidenceScale.OBSERVED,
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
    )
