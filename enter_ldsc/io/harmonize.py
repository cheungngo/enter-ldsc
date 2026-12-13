"""Phase 0 / v2.0.0: Mandatory allele harmonization, trait-pair signed alignment, and VariantUniverse.

Resolves:
  - EL-001: Mandatory signed allele harmonization for genetic correlation (`harmonize_trait_pair`).
  - EL-002: Explicit separation of reference, LD-score, and regression SNP universes (`VariantUniverse`)
    so missing `.M` metadata never silently defaults to regression SNP count.
  - EL-029: Explicit unambiguous LD-score column selection.
  - Duplicate SNP rejection, build mismatch checks, and deterministic genomic ordering.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from enter_ldsc.io.cbiit_compat import LDScoreTable, SumstatsTable
from enter_ldsc.types import (
    AlignmentStatus,
    AuditFlag,
    EstimateStatus,
    EvidenceAssessment,
    EvidenceTier,
    InterpretationScope,
    Lifted,
    MissingReason,
    Result,
    UncertaintyStatus,
    ValidationStatus,
    VariantUniverse,
)

_COMPLEMENT: Dict[str, str] = {"A": "T", "T": "A", "C": "G", "G": "C"}
_PALINDROMIC_PAIRS = {("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")}


@dataclass(frozen=True)
class HarmonizedSNP:
    """Single harmonized SNP record with aligned signed Z-score and provenance."""

    snp: str
    a1: str
    a2: str
    z_aligned: Lifted[float]
    n: Lifted[float]
    info: Lifted[float]
    flipped: bool
    action: str  # "EXACT", "FLIPPED", "STRAND_ALIGNED", "STRAND_FLIPPED", "DROPPED"
    status: AlignmentStatus = AlignmentStatus.EXACT


@dataclass(frozen=True)
class HarmonizationReport:
    """Summary of allele harmonization across a GWAS/reference intersection."""

    records: Tuple[HarmonizedSNP, ...]
    n_input: int
    n_retained: int
    n_flipped: int
    n_palindromic_dropped: int
    n_incompatible_dropped: int
    n_missing_stat_dropped: int
    n_not_in_ref: int
    n_duplicate_dropped: int = 0


@dataclass(frozen=True)
class AlignmentReport:
    """Detailed allele alignment accounting for cross-trait harmonization (EL-001)."""

    n_trait1_input: int
    n_trait2_input: int
    n_ld_input: int
    n_retained: int
    n_exact: int
    n_swapped: int
    n_complement: int
    n_complement_swapped: int
    n_palindromic_excluded: int
    n_allele_mismatch_excluded: int
    n_duplicate_excluded: int
    n_missing_stat_excluded: int
    exclusion_reasons: Dict[str, int]


@dataclass(frozen=True)
class HarmonizedTraitPair:
    """Mandatory signed allele-aligned trait pair for genetic covariance / correlation (EL-001)."""

    variant_ids: Tuple[str, ...]
    z1: np.ndarray
    z2: np.ndarray
    n1: np.ndarray
    n2: np.ndarray
    ld_scores: np.ndarray
    weight_ld_scores: np.ndarray
    chromosome: np.ndarray
    position: np.ndarray
    allele_signs: np.ndarray  # +1.0 or -1.0 applied to trait 2 relative to trait 1
    variant_order_hash: str
    alignment_report: AlignmentReport
    universe: VariantUniverse


@dataclass(frozen=True)
class HarmonizedSingleTrait:
    """Harmonized single-trait table aligned to reference LD and optional weight LD."""

    variant_ids: Tuple[str, ...]
    z: np.ndarray
    n: np.ndarray
    ld_scores: np.ndarray
    weight_ld_scores: np.ndarray
    info: Tuple[Lifted[float], ...]
    chromosome: np.ndarray
    position: np.ndarray
    variant_order_hash: str
    universe: VariantUniverse
    n_duplicate_excluded: int
    n_missing_stat_excluded: int


def is_palindromic(a1: str, a2: str) -> bool:
    """Return True if (a1, a2) is a strand-ambiguous A/T or C/G pair."""
    return (a1.upper(), a2.upper()) in _PALINDROMIC_PAIRS


def _complement_allele(allele: str) -> Optional[str]:
    out = []
    for ch in allele.upper():
        if ch not in _COMPLEMENT:
            return None
        out.append(_COMPLEMENT[ch])
    return "".join(out)


def _find_duplicate_snps(snps: Sequence[str]) -> set[str]:
    seen: set[str] = set()
    dups: set[str] = set()
    for s in snps:
        if s in seen:
            dups.add(s)
        else:
            seen.add(s)
    return dups


def _orient_allele_pair(
    a1_ref: str,
    a2_ref: str,
    a1_tgt: str,
    a2_tgt: str,
    eaf_ref: Optional[float] = None,
    eaf_tgt: Optional[float] = None,
    palindromic_eaf_band: Tuple[float, float] = (0.42, 0.58),
) -> Tuple[AlignmentStatus, Optional[float]]:
    """Orient target (a1_tgt, a2_tgt) relative to reference (a1_ref, a2_ref).

    Returns (AlignmentStatus, sign in {+1.0, -1.0} or None if excluded).
    """
    r1, r2 = a1_ref.upper(), a2_ref.upper()
    t1, t2 = a1_tgt.upper(), a2_tgt.upper()
    c1, c2 = _complement_allele(t1), _complement_allele(t2)

    direct_match = t1 == r1 and t2 == r2
    direct_flip = t1 == r2 and t2 == r1
    strand_match = c1 == r1 and c2 == r2
    strand_flip = c1 == r2 and c2 == r1

    if not (direct_match or direct_flip or strand_match or strand_flip):
        return AlignmentStatus.ALLELE_MISMATCH, None

    if is_palindromic(r1, r2):
        lo_eaf, hi_eaf = palindromic_eaf_band
        if (
            eaf_ref is None
            or eaf_tgt is None
            or not np.isfinite(eaf_ref)
            or not np.isfinite(eaf_tgt)
            or (lo_eaf <= eaf_ref <= hi_eaf)
            or (lo_eaf <= eaf_tgt <= hi_eaf)
        ):
            return AlignmentStatus.PALINDROMIC_AMBIGUOUS, None
        same_orient = abs(eaf_tgt - eaf_ref) <= abs((1.0 - eaf_tgt) - eaf_ref)
        if same_orient:
            return (AlignmentStatus.EXACT if direct_match else AlignmentStatus.COMPLEMENT), 1.0
        return (AlignmentStatus.SWAPPED if direct_flip else AlignmentStatus.COMPLEMENT_SWAPPED), -1.0

    if direct_match:
        return AlignmentStatus.EXACT, 1.0
    if direct_flip:
        return AlignmentStatus.SWAPPED, -1.0
    if strand_match:
        return AlignmentStatus.COMPLEMENT, 1.0
    return AlignmentStatus.COMPLEMENT_SWAPPED, -1.0


def _hash_variant_order(snps: Sequence[str], chroms: Sequence[int], bps: Sequence[int]) -> str:
    payload = "\n".join(f"{c}:{b}:{s}" for c, b, s in zip(chroms, bps, snps))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def harmonize_sumstats_with_ld(
    sumstats: SumstatsTable,
    ld_table: LDScoreTable,
    weight_ld_table: Optional[LDScoreTable] = None,
    ld_column: Optional[str] = None,
    weight_ld_column: Optional[str] = None,
    m_model_override: Optional[float] = None,
    allow_inferred_m: bool = False,
) -> Result[HarmonizedSingleTrait]:
    """Align single-trait summary statistics to LD scores with explicit VariantUniverse (EL-002, EL-029)."""
    if (
        sumstats.genome_build is not None
        and ld_table.genome_build is not None
        and sumstats.genome_build != ld_table.genome_build
    ):
        flag = AuditFlag(
            code="GENOME_BUILD_MISMATCH",
            severity="BLOCK",
            sheet_id="Oai290-A",
            message=f"Genome build mismatch: sumstats={sumstats.genome_build} vs ld={ld_table.genome_build}.",
        )
        return Result(
            value=Lifted.missing(MissingReason.BUILD_MISMATCH, detail="Genome build mismatch."),
            stage="phase0_harmonize_single",
            schema="enter_ldsc/harmonize_single@2",
            flags=(flag,),
            tier=EvidenceTier.H0_NULL,
        )

    ld_col_idx, ld_col_name = ld_table.select_column(ld_column)
    w_tbl = weight_ld_table if weight_ld_table is not None else ld_table
    w_col_idx, _ = w_tbl.select_column(weight_ld_column if weight_ld_table is not None else ld_column)

    # Reject undocumented M substitution (EL-002)
    m_model: Optional[float] = None
    m_source = "UNDEFINED"
    if m_model_override is not None:
        m_model = float(m_model_override)
        m_source = "USER_OVERRIDE"
    elif ld_table.m_total is not None:
        m_model = float(ld_table.m_total[ld_col_idx])
        m_source = "M_FILE"

    dups_ss = _find_duplicate_snps(sumstats.snp)
    dups_ld = _find_duplicate_snps(ld_table.snp)
    ld_map = {s: i for i, s in enumerate(ld_table.snp) if s not in dups_ld}
    w_dups = _find_duplicate_snps(w_tbl.snp)
    w_map = {s: i for i, s in enumerate(w_tbl.snp) if s not in w_dups}

    rows: List[Tuple[int, int, str, float, float, float, float, Lifted[float]]] = []
    n_dup_excl = 0
    n_miss_excl = 0

    for i, snp in enumerate(sumstats.snp):
        if snp in dups_ss or snp in dups_ld or snp in w_dups:
            n_dup_excl += 1
            continue
        if snp not in ld_map or snp not in w_map:
            continue
        if sumstats.z[i].is_missing or sumstats.n[i].is_missing:
            n_miss_excl += 1
            continue
        li = ld_map[snp]
        wi = w_map[snp]
        rows.append(
            (
                int(ld_table.chrom[li]),
                int(ld_table.bp[li]),
                snp,
                float(sumstats.z[i].unwrap()),
                float(sumstats.n[i].unwrap()),
                float(ld_table.scores[li, ld_col_idx]),
                float(w_tbl.scores[wi, w_col_idx]),
                sumstats.info[i],
            )
        )

    # Deterministic genomic order (CHR, BP, SNP)
    rows.sort(key=lambda r: (r[0], r[1], r[2]))

    flags: List[AuditFlag] = []
    if m_model is None:
        if allow_inferred_m:
            m_model = float(len(rows))
            m_source = "INFERRED_REGRESSION_COUNT_WARNING"
            flags.append(
                AuditFlag(
                    code="MODEL_SNP_UNIVERSE_INFERRED",
                    severity="WARNING",
                    sheet_id="Oai290-A",
                    message=(
                        f"No .M file provided; using regression SNP count ({len(rows)}) as M "
                        "because allow_inferred_m=True was explicitly set."
                    ),
                    metrics={"m_inferred": float(len(rows))},
                )
            )
        else:
            flags.append(
                AuditFlag(
                    code="MODEL_SNP_UNIVERSE_UNDEFINED",
                    severity="BLOCK",
                    sheet_id="Oai290-A",
                    message=(
                        "Model SNP universe M is undefined (.M/.M_5_50 missing); "
                        "pass --m-file or explicit m_model_override (EL-002)."
                    ),
                    metrics={"n_regression_snps": len(rows)},
                )
            )
            return Result(
                value=Lifted.missing(
                    MissingReason.MODEL_UNIVERSE_UNKNOWN,
                    detail="Model SNP count M unavailable; refusing silent substitution with regression SNP count.",
                    witness={"n_regression_snps": len(rows), "ld_column": ld_col_name},
                ),
                stage="phase0_harmonize_single",
                schema="enter_ldsc/harmonize_single@2",
                flags=tuple(flags),
                tier=EvidenceTier.H0_NULL,
                evidence=EvidenceAssessment(
                    estimate_status=EstimateStatus.INVALID,
                    uncertainty_status=UncertaintyStatus.NOT_EVALUATED,
                    reference_validation=ValidationStatus.INTERNAL_TESTED,
                    interpretation_scope=InterpretationScope.DESCRIPTIVE,
                ),
            )

    chroms = np.array([r[0] for r in rows], dtype=np.int64)
    bps = np.array([r[1] for r in rows], dtype=np.int64)
    vids = tuple(r[2] for r in rows)
    vhash = _hash_variant_order(vids, chroms.tolist(), bps.tolist())

    universe = VariantUniverse(
        n_reference_variants=int(m_model),
        n_ld_score_variants=len(ld_table),
        n_regression_variants=len(rows),
        n_harmonized_variants=len(rows),
        n_weight_variants=len(w_tbl),
        m_model=m_model,
        m_source=m_source,
        universe_hash=vhash,
    )
    out = HarmonizedSingleTrait(
        variant_ids=vids,
        z=np.array([r[3] for r in rows], dtype=np.float64),
        n=np.array([r[4] for r in rows], dtype=np.float64),
        ld_scores=np.array([r[5] for r in rows], dtype=np.float64),
        weight_ld_scores=np.array([r[6] for r in rows], dtype=np.float64),
        info=tuple(r[7] for r in rows),
        chromosome=chroms,
        position=bps,
        variant_order_hash=vhash,
        universe=universe,
        n_duplicate_excluded=n_dup_excl,
        n_missing_stat_excluded=n_miss_excl,
    )
    return Result(
        value=out,
        stage="phase0_harmonize_single",
        schema="enter_ldsc/harmonize_single@2",
        flags=tuple(flags),
        certificates={"variant_order_hash": vhash, "m_source": m_source, "ld_column": ld_col_name},
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
    )


def harmonize_trait_pair(
    sumstats1: SumstatsTable,
    sumstats2: SumstatsTable,
    ld_table: LDScoreTable,
    weight_ld_table: Optional[LDScoreTable] = None,
    ld_column: Optional[str] = None,
    weight_ld_column: Optional[str] = None,
    m_model_override: Optional[float] = None,
    allow_inferred_m: bool = False,
    palindromic_eaf_band: Tuple[float, float] = (0.42, 0.58),
) -> Result[HarmonizedTraitPair]:
    """Mandatory signed allele harmonization for genetic covariance and genetic correlation (EL-001).

    Aligns Trait 2 alleles (A1, A2) onto Trait 1 orientation before multiplying signed Z-scores,
    rejecting duplicate SNPs, build mismatches, incompatible alleles, and ambiguous palindromes.
    Orders retained variants deterministically by (CHR, BP, SNP).
    """
    builds = {b for b in (sumstats1.genome_build, sumstats2.genome_build, ld_table.genome_build) if b is not None}
    if len(builds) > 1:
        flag = AuditFlag(
            code="GENOME_BUILD_MISMATCH",
            severity="BLOCK",
            sheet_id="Oai290-A",
            message=f"Incompatible genome builds across inputs: {sorted(builds)}.",
        )
        return Result(
            value=Lifted.missing(MissingReason.BUILD_MISMATCH, detail=f"Build mismatch: {sorted(builds)}"),
            stage="phase0_harmonize_pair",
            schema="enter_ldsc/harmonize_pair@2",
            flags=(flag,),
            tier=EvidenceTier.H0_NULL,
        )

    ld_col_idx, ld_col_name = ld_table.select_column(ld_column)
    w_tbl = weight_ld_table if weight_ld_table is not None else ld_table
    w_col_idx, _ = w_tbl.select_column(weight_ld_column if weight_ld_table is not None else ld_column)

    m_model: Optional[float] = None
    m_source = "UNDEFINED"
    if m_model_override is not None:
        m_model = float(m_model_override)
        m_source = "USER_OVERRIDE"
    elif ld_table.m_total is not None:
        m_model = float(ld_table.m_total[ld_col_idx])
        m_source = "M_FILE"

    dups1 = _find_duplicate_snps(sumstats1.snp)
    dups2 = _find_duplicate_snps(sumstats2.snp)
    dups_ld = _find_duplicate_snps(ld_table.snp)
    dups_w = _find_duplicate_snps(w_tbl.snp)
    all_dups = dups1 | dups2 | dups_ld | dups_w

    idx2_map = {s: i for i, s in enumerate(sumstats2.snp) if s not in all_dups}
    ld_map = {s: i for i, s in enumerate(ld_table.snp) if s not in all_dups}
    w_map = {s: i for i, s in enumerate(w_tbl.snp) if s not in all_dups}

    n_exact = 0
    n_swapped = 0
    n_comp = 0
    n_comp_swap = 0
    n_pal = 0
    n_mismatch = 0
    n_dup = 0
    n_miss = 0
    rows: List[Tuple[int, int, str, float, float, float, float, float, float, float]] = []

    for i, snp in enumerate(sumstats1.snp):
        if snp in all_dups:
            n_dup += 1
            continue
        if snp not in idx2_map or snp not in ld_map or snp not in w_map:
            continue
        j = idx2_map[snp]
        if (
            sumstats1.z[i].is_missing
            or sumstats1.n[i].is_missing
            or sumstats2.z[j].is_missing
            or sumstats2.n[j].is_missing
        ):
            n_miss += 1
            continue

        eaf1 = sumstats1.eaf[i].unwrap() if sumstats1.eaf[i].is_observed else None
        eaf2 = sumstats2.eaf[j].unwrap() if sumstats2.eaf[j].is_observed else None
        status, sign = _orient_allele_pair(
            sumstats1.a1[i],
            sumstats1.a2[i],
            sumstats2.a1[j],
            sumstats2.a2[j],
            eaf_ref=eaf1,
            eaf_tgt=eaf2,
            palindromic_eaf_band=palindromic_eaf_band,
        )
        if sign is None:
            if status == AlignmentStatus.PALINDROMIC_AMBIGUOUS:
                n_pal += 1
            else:
                n_mismatch += 1
            continue

        if status == AlignmentStatus.EXACT:
            n_exact += 1
        elif status == AlignmentStatus.SWAPPED:
            n_swapped += 1
        elif status == AlignmentStatus.COMPLEMENT:
            n_comp += 1
        elif status == AlignmentStatus.COMPLEMENT_SWAPPED:
            n_comp_swap += 1

        li = ld_map[snp]
        wi = w_map[snp]
        z1_val = float(sumstats1.z[i].unwrap())
        z2_aligned = float(sign * sumstats2.z[j].unwrap())
        rows.append(
            (
                int(ld_table.chrom[li]),
                int(ld_table.bp[li]),
                snp,
                z1_val,
                z2_aligned,
                float(sumstats1.n[i].unwrap()),
                float(sumstats2.n[j].unwrap()),
                float(ld_table.scores[li, ld_col_idx]),
                float(w_tbl.scores[wi, w_col_idx]),
                float(sign),
            )
        )

    rows.sort(key=lambda r: (r[0], r[1], r[2]))

    flags: List[AuditFlag] = []
    if m_model is None:
        if allow_inferred_m:
            m_model = float(len(rows))
            m_source = "INFERRED_REGRESSION_COUNT_WARNING"
            flags.append(
                AuditFlag(
                    code="MODEL_SNP_UNIVERSE_INFERRED",
                    severity="WARNING",
                    sheet_id="Oai290-A",
                    message=f"No .M file provided; using harmonized SNP count ({len(rows)}) as M.",
                    metrics={"m_inferred": float(len(rows))},
                )
            )
        else:
            flags.append(
                AuditFlag(
                    code="MODEL_SNP_UNIVERSE_UNDEFINED",
                    severity="BLOCK",
                    sheet_id="Oai290-A",
                    message="Model SNP universe M is undefined (.M/.M_5_50 missing) for genetic correlation.",
                    metrics={"n_regression_snps": len(rows)},
                )
            )
            return Result(
                value=Lifted.missing(
                    MissingReason.MODEL_UNIVERSE_UNKNOWN,
                    detail="Model SNP count M unavailable for rg; refusing silent substitution.",
                    witness={"n_regression_snps": len(rows), "ld_column": ld_col_name},
                ),
                stage="phase0_harmonize_pair",
                schema="enter_ldsc/harmonize_pair@2",
                flags=tuple(flags),
                tier=EvidenceTier.H0_NULL,
            )

    if n_mismatch > 0:
        flags.append(
            AuditFlag(
                code="INCOMPATIBLE_ALLELES_DROPPED",
                severity="WARNING",
                sheet_id="Oai290-A",
                message=f"Excluded {n_mismatch} SNPs with incompatible alleles between traits.",
                metrics={"n_allele_mismatch_excluded": n_mismatch},
            )
        )
    if n_dup > 0:
        flags.append(
            AuditFlag(
                code="DUPLICATE_VARIANTS_EXCLUDED",
                severity="WARNING",
                sheet_id="Oai290-A",
                message=f"Excluded {n_dup} duplicate variant IDs prior to signed regression.",
                metrics={"n_duplicate_excluded": n_dup},
            )
        )

    chroms = np.array([r[0] for r in rows], dtype=np.int64)
    bps = np.array([r[1] for r in rows], dtype=np.int64)
    vids = tuple(r[2] for r in rows)
    vhash = _hash_variant_order(vids, chroms.tolist(), bps.tolist())

    report = AlignmentReport(
        n_trait1_input=len(sumstats1),
        n_trait2_input=len(sumstats2),
        n_ld_input=len(ld_table),
        n_retained=len(rows),
        n_exact=n_exact,
        n_swapped=n_swapped,
        n_complement=n_comp,
        n_complement_swapped=n_comp_swap,
        n_palindromic_excluded=n_pal,
        n_allele_mismatch_excluded=n_mismatch,
        n_duplicate_excluded=n_dup,
        n_missing_stat_excluded=n_miss,
        exclusion_reasons={
            "palindromic_ambiguous": n_pal,
            "allele_mismatch": n_mismatch,
            "duplicate_variant": n_dup,
            "missing_summary_stat": n_miss,
        },
    )
    universe = VariantUniverse(
        n_reference_variants=int(m_model),
        n_ld_score_variants=len(ld_table),
        n_regression_variants=len(rows),
        n_harmonized_variants=len(rows),
        n_weight_variants=len(w_tbl),
        m_model=m_model,
        m_source=m_source,
        universe_hash=vhash,
    )
    pair = HarmonizedTraitPair(
        variant_ids=vids,
        z1=np.array([r[3] for r in rows], dtype=np.float64),
        z2=np.array([r[4] for r in rows], dtype=np.float64),
        n1=np.array([r[5] for r in rows], dtype=np.float64),
        n2=np.array([r[6] for r in rows], dtype=np.float64),
        ld_scores=np.array([r[7] for r in rows], dtype=np.float64),
        weight_ld_scores=np.array([r[8] for r in rows], dtype=np.float64),
        chromosome=chroms,
        position=bps,
        allele_signs=np.array([r[9] for r in rows], dtype=np.float64),
        variant_order_hash=vhash,
        alignment_report=report,
        universe=universe,
    )
    return Result(
        value=pair,
        stage="phase0_harmonize_pair",
        schema="enter_ldsc/harmonize_pair@2",
        flags=tuple(flags),
        certificates={
            "variant_order_hash": vhash,
            "m_source": m_source,
            "signed_alignment_verified": True,
            "n_flipped": n_swapped + n_comp_swap,
        },
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
    )


def harmonize_sumstats_with_reference(
    sumstats: SumstatsTable,
    ref_alleles: Mapping[str, Tuple[str, str]],
    ref_eaf: Optional[Mapping[str, float]] = None,
    palindromic_eaf_band: Tuple[float, float] = (0.42, 0.58),
    min_info: Optional[float] = None,
) -> Result[HarmonizationReport]:
    """Align GWAS summary statistics to a reference allele panel with Oai290-A witnesses."""
    dups = _find_duplicate_snps(sumstats.snp)
    records: List[HarmonizedSNP] = []
    n_retained = 0
    n_flipped = 0
    n_palindromic_dropped = 0
    n_incompatible_dropped = 0
    n_missing_stat_dropped = 0
    n_not_in_ref = 0
    n_duplicate_dropped = 0

    for idx, snp in enumerate(sumstats.snp):
        if snp in dups:
            n_duplicate_dropped += 1
            continue
        if snp not in ref_alleles:
            n_not_in_ref += 1
            continue

        ref_a1, ref_a2 = ref_alleles[snp][0].upper(), ref_alleles[snp][1].upper()
        g_a1, g_a2 = sumstats.a1[idx].upper(), sumstats.a2[idx].upper()
        z_in = sumstats.z[idx]
        n_in = sumstats.n[idx]
        info_in = sumstats.info[idx]
        eaf_in = sumstats.eaf[idx]

        if z_in.is_missing or n_in.is_missing:
            n_missing_stat_dropped += 1
            records.append(
                HarmonizedSNP(
                    snp=snp,
                    a1=ref_a1,
                    a2=ref_a2,
                    z_aligned=Lifted.missing(
                        MissingReason.MISSING_SUMMARY_STAT,
                        detail=f"Missing Z or N for {snp}",
                        witness={"snp": snp},
                    ),
                    n=n_in,
                    info=info_in,
                    flipped=False,
                    action="DROPPED",
                    status=AlignmentStatus.NOT_EVALUATED,
                )
            )
            continue

        if min_info is not None and info_in.is_observed and info_in.unwrap() < min_info:
            n_missing_stat_dropped += 1
            records.append(
                HarmonizedSNP(
                    snp=snp,
                    a1=ref_a1,
                    a2=ref_a2,
                    z_aligned=Lifted.missing(
                        MissingReason.LOW_INFO_EXCLUDED,
                        detail=f"INFO={info_in.unwrap():.4f} < {min_info}",
                        witness={"snp": snp, "info": info_in.unwrap()},
                    ),
                    n=n_in,
                    info=info_in,
                    flipped=False,
                    action="DROPPED",
                    status=AlignmentStatus.NOT_EVALUATED,
                )
            )
            continue

        r_eaf = ref_eaf[snp] if (ref_eaf is not None and snp in ref_eaf) else None
        g_eaf = eaf_in.unwrap() if eaf_in.is_observed else None
        status, sign = _orient_allele_pair(
            ref_a1,
            ref_a2,
            g_a1,
            g_a2,
            eaf_ref=r_eaf,
            eaf_tgt=g_eaf,
            palindromic_eaf_band=palindromic_eaf_band,
        )

        if sign is None:
            if status == AlignmentStatus.PALINDROMIC_AMBIGUOUS:
                n_palindromic_dropped += 1
                reason = MissingReason.PALINDROMIC_AMBIGUOUS
                detail = f"Ambiguous palindromic SNP {snp} ({g_a1}/{g_a2})"
            else:
                n_incompatible_dropped += 1
                reason = MissingReason.ALLELE_MISMATCH
                detail = f"GWAS ({g_a1}/{g_a2}) incompatible with ref ({ref_a1}/{ref_a2})"
            records.append(
                HarmonizedSNP(
                    snp=snp,
                    a1=ref_a1,
                    a2=ref_a2,
                    z_aligned=Lifted.missing(reason, detail=detail, witness={"snp": snp}),
                    n=n_in,
                    info=info_in,
                    flipped=False,
                    action="DROPPED",
                    status=status,
                )
            )
            continue

        flipped = sign < 0.0
        z_val = float(sign * z_in.unwrap())
        action_map = {
            AlignmentStatus.EXACT: "EXACT",
            AlignmentStatus.SWAPPED: "FLIPPED",
            AlignmentStatus.COMPLEMENT: "STRAND_ALIGNED",
            AlignmentStatus.COMPLEMENT_SWAPPED: "STRAND_FLIPPED",
        }
        action = action_map[status]
        n_retained += 1
        if flipped:
            n_flipped += 1
        records.append(
            HarmonizedSNP(
                snp=snp,
                a1=ref_a1,
                a2=ref_a2,
                z_aligned=Lifted.observed(z_val, witness={"snp": snp, "action": action}),
                n=n_in,
                info=info_in,
                flipped=flipped,
                action=action,
                status=status,
            )
        )

    flags: List[AuditFlag] = []
    if n_incompatible_dropped > 0:
        flags.append(
            AuditFlag(
                code="INCOMPATIBLE_ALLELES_DROPPED",
                severity="WARNING",
                sheet_id="Oai290-A",
                message=f"Dropped {n_incompatible_dropped} SNPs with incompatible alleles.",
                metrics={"n_incompatible_dropped": n_incompatible_dropped},
            )
        )
    if n_palindromic_dropped > 0:
        flags.append(
            AuditFlag(
                code="PALINDROMIC_SNPS_DROPPED",
                severity="INFO",
                sheet_id="Oai290-A",
                message=f"Dropped {n_palindromic_dropped} ambiguous palindromic SNPs.",
                metrics={"n_palindromic_dropped": n_palindromic_dropped},
            )
        )

    report = HarmonizationReport(
        records=tuple(records),
        n_input=len(sumstats),
        n_retained=n_retained,
        n_flipped=n_flipped,
        n_palindromic_dropped=n_palindromic_dropped,
        n_incompatible_dropped=n_incompatible_dropped,
        n_missing_stat_dropped=n_missing_stat_dropped,
        n_not_in_ref=n_not_in_ref,
        n_duplicate_dropped=n_duplicate_dropped,
    )
    return Result(
        value=report,
        stage="phase0_harmonize",
        schema="enter_ldsc/harmonize@2",
        flags=tuple(flags),
        certificates={
            "retention_rate": float(n_retained / max(len(sumstats), 1)),
            "n_flipped": n_flipped,
            "n_duplicate_dropped": n_duplicate_dropped,
            "zero_silent_coercion": True,
        },
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
    )


def detect_allele_swaps(
    z_scores: np.ndarray,
    ld_matrix: np.ndarray,
    z_thresh: float = 3.0,
    ridge: float = 1e-3,
) -> Result[Dict[str, object]]:
    """Detect allele-swapped SNPs via Dent/Kriging conditional Z-score mismatch."""
    z = np.asarray(z_scores, dtype=np.float64)
    r = np.asarray(ld_matrix, dtype=np.float64)
    m = len(z)
    if r.shape != (m, m):
        raise ValueError(f"LD matrix shape {r.shape} does not match z length {m}")

    r_reg = 0.5 * (r + r.T) + ridge * np.eye(m, dtype=np.float64)
    prec = np.linalg.inv(r_reg)
    diag_prec = np.diag(prec)
    z_cond = z - (prec @ z) / diag_prec
    cond_var = np.maximum(1.0 / diag_prec, 1e-8)
    mismatch_z = (z - z_cond) / np.sqrt(cond_var)
    swap_mask = (np.abs(mismatch_z) >= z_thresh) & (z * z_cond < 0.0) & (np.abs(z_cond) >= 1.5)
    swapped_indices = np.where(swap_mask)[0].tolist()

    flags: List[AuditFlag] = []
    if swapped_indices:
        flags.append(
            AuditFlag(
                code="ALLELE_SWAP_DETECTED",
                severity="WARNING",
                sheet_id="VPVNP-Bridge-0",
                message=f"Detected {len(swapped_indices)} likely allele-swapped SNPs.",
                metrics={"n_swapped": len(swapped_indices)},
            )
        )

    return Result(
        value={
            "swapped_indices": swapped_indices,
            "n_swapped": len(swapped_indices),
            "max_abs_mismatch_z": float(np.max(np.abs(mismatch_z))) if m > 0 else 0.0,
            "mismatch_z": mismatch_z,
        },
        stage="phase0_allele_swap_audit",
        schema="enter_ldsc/allele_swap@1",
        flags=tuple(flags),
        certificates={"z_thresh": z_thresh, "ridge": ridge},
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
    )
