"""LDSC-08 & LDSC-09: GWAS replication provenance gateway and Chromosome X / PAR-aware scope.

Implements ENTER-SIS 2.0 contracts for Study 103E:
  - LDSC-08 (E103-22, ESI-005, ESI-017): `ReplicationGateway` resolving GWAS provenance,
    validating cohort membership and sample overlap (e.g., detecting FinnGen inside
    Budu-Aggrey meta-analysis `GCST90244787`), preventing HTTP 404 / unavailable sources
    from being cached as successful or counted as negative replication, and classifying
    into `INDEPENDENT_REPLICATION`, `OVERLAPPING_COHORT_CONFIRMATION`,
    `EXTERNAL_CONSISTENCY`, `UNKNOWN_OVERLAP`, `SOURCE_UNAVAILABLE`, or `NOT_RUN`.
  - LDSC-09: `ChromosomeDomainScope` and `audit_gene_chromosome_domain` distinguishing
    `COORDINATE_UNRESOLVED`, `ASSEMBLY_MISMATCH`, `PAR_REFERENCE_UNAVAILABLE`,
    `CHROMOSOME_X_UNSUPPORTED`, `NO_VARIANTS_IN_REGION`, and
    `NO_VALID_VARIANTS_AFTER_QC` — never inferring PAR1 solely from chromosome X.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Mapping, Optional, Sequence, Tuple

from enter_ldsc.types import (
    BAR_INCREMENT,
    AuditFlag,
    EstimateStatus,
    EvidenceAssessment,
    EvidenceScale,
    EvidenceTier,
    InterpretationScope,
    MissingReason,
    Result,
    UncertaintyStatus,
    ValidationStatus,
)


class ReplicationClassification(str, Enum):
    """Explicit GWAS replication independence and availability states (LDSC-08)."""

    INDEPENDENT_REPLICATION = "INDEPENDENT_REPLICATION"
    OVERLAPPING_COHORT_CONFIRMATION = "OVERLAPPING_COHORT_CONFIRMATION"
    EXTERNAL_CONSISTENCY = "EXTERNAL_CONSISTENCY"
    UNKNOWN_OVERLAP = "UNKNOWN_OVERLAP"
    SOURCE_UNAVAILABLE = "SOURCE_UNAVAILABLE"
    NOT_RUN = "NOT_RUN"


# Curated canonical GWAS accession -> constituent cohort registry (case-insensitive normalized keys).
KNOWN_GWAS_COHORT_REGISTRY: Dict[str, Tuple[str, ...]] = {
    "GCST90244787": ("FINNGEN", "UKB", "EAGLE", "ESTONIAN_BIOBANK", "HUNT", "BIOVU"),
    "GCST90244788": ("FINNGEN", "UKB", "EAGLE", "ESTONIAN_BIOBANK", "HUNT", "BIOVU", "BBJ"),
    "FINNGEN_R12": ("FINNGEN",),
    "FINNGEN_R11": ("FINNGEN",),
    "FINNGEN_R10": ("FINNGEN",),
    "UKB_EUR": ("UKB",),
    "BBJ_EAS": ("BBJ",),
}


def _norm_cohort(name: str) -> str:
    cleaned = name.strip().upper().replace("-", "_").replace(" ", "_")
    if cleaned.startswith("FINNGEN"):
        return "FINNGEN"
    if cleaned in ("UK_BIOBANK", "UKBIOBANK", "UKB"):
        return "UKB"
    if cleaned in ("BIOBANK_JAPAN", "BBJ"):
        return "BBJ"
    return cleaned


@dataclass(frozen=True)
class GWASStudyMetadata:
    """Provenance metadata for a discovery or replication GWAS study (LDSC-08)."""

    accession: str
    phenotype: str
    ancestry: str
    genomic_build: str
    constituent_cohorts: Tuple[str, ...] = ()
    sample_size: Optional[int] = None
    n_cases: Optional[int] = None
    n_controls: Optional[int] = None
    artifact_available: bool = True
    artifact_path: Optional[str] = None
    http_status: Optional[int] = None
    clinical_annotation: Optional[str] = None


@dataclass(frozen=True)
class ReplicationAuditResult:
    """Audited GWAS replication provenance and cohort-overlap classification (LDSC-08)."""

    discovery_accession: str
    replication_accession: str
    classification: ReplicationClassification
    overlapping_cohorts: Tuple[str, ...]
    discovery_cohorts_resolved: Tuple[str, ...]
    replication_cohorts_resolved: Tuple[str, ...]
    phenotype_match: bool
    ancestry_match: bool
    build_match: bool
    artifact_validated: bool
    independent_replication_count: int
    effect_concordant: Optional[bool]
    cacheable_as_success: bool
    bar_increment: int = BAR_INCREMENT

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError("BAR_INCREMENT must remain 0 in ReplicationAuditResult.")
        if self.classification != ReplicationClassification.INDEPENDENT_REPLICATION and self.independent_replication_count > 0:
            raise ValueError(
                f"ESI-005 / E103-22 violation: independent_replication_count must be 0 for {self.classification.value}."
            )


class ReplicationGateway:
    """Audited gateway for GWAS replication provenance and cohort-overlap detection (LDSC-08)."""

    def __init__(
        self,
        cohort_registry: Optional[Mapping[str, Sequence[str]]] = None,
    ) -> None:
        merged: Dict[str, Tuple[str, ...]] = dict(KNOWN_GWAS_COHORT_REGISTRY)
        if cohort_registry is not None:
            for acc, cohorts in cohort_registry.items():
                merged[acc.strip().upper()] = tuple(_norm_cohort(c) for c in cohorts)
        self._registry = merged

    def resolve_cohorts(self, study: GWASStudyMetadata) -> Tuple[str, ...]:
        """Resolve constituent cohorts from explicit metadata plus canonical accession registry."""
        resolved: list[str] = []
        seen: set[str] = set()
        for c in study.constituent_cohorts:
            nc = _norm_cohort(c)
            if nc and nc not in seen:
                seen.add(nc)
                resolved.append(nc)
        acc_key = study.accession.strip().upper()
        if acc_key in self._registry:
            for c in self._registry[acc_key]:
                nc = _norm_cohort(c)
                if nc and nc not in seen:
                    seen.add(nc)
                    resolved.append(nc)
        # Also detect prefix match for FinnGen releases (e.g. FINNGEN_R12_L12_ATOPIC)
        if acc_key.startswith("FINNGEN") and "FINNGEN" not in seen:
            seen.add("FINNGEN")
            resolved.append("FINNGEN")
        return tuple(sorted(resolved))

    def audit_replication(
        self,
        discovery: GWASStudyMetadata,
        replication: Optional[GWASStudyMetadata],
        discovery_effect: Optional[float] = None,
        replication_effect: Optional[float] = None,
        replication_p: Optional[float] = None,
        alpha: float = 0.05,
        claimed_independent: bool = False,
    ) -> Result[ReplicationAuditResult]:
        """Validate replication availability, cohort overlap, and concordance (LDSC-08 / E103-22).

        Clinical annotations on `discovery` or `replication` never alter statistical
        classification or independent replication counts (E103-24 / BAR_INCREMENT = 0).
        """
        flags: list[AuditFlag] = []
        disc_cohorts = self.resolve_cohorts(discovery)

        if replication is None:
            res_nr = ReplicationAuditResult(
                discovery_accession=discovery.accession,
                replication_accession="NONE",
                classification=ReplicationClassification.NOT_RUN,
                overlapping_cohorts=(),
                discovery_cohorts_resolved=disc_cohorts,
                replication_cohorts_resolved=(),
                phenotype_match=False,
                ancestry_match=False,
                build_match=False,
                artifact_validated=False,
                independent_replication_count=0,
                effect_concordant=None,
                cacheable_as_success=False,
                bar_increment=BAR_INCREMENT,
            )
            return Result(
                value=res_nr,
                stage="replication_gateway",
                schema="enter-ldsc/replication/v3.0",
                flags=(
                    AuditFlag(
                        code="REPLICATION_NOT_RUN",
                        severity="INFO",
                        sheet_id="LDSC-08",
                        message="No replication GWAS study was supplied.",
                    ),
                ),
                tier=EvidenceTier.H1_HERITABILITY_OR_RG,
            )

        rep_cohorts = self.resolve_cohorts(replication)
        pheno_match = discovery.phenotype.strip().lower() == replication.phenotype.strip().lower()
        anc_match = discovery.ancestry.strip().upper() == replication.ancestry.strip().upper()
        build_match = discovery.genomic_build.strip().upper() == replication.genomic_build.strip().upper()

        # Check source availability (e.g., HTTP 404 -> SOURCE_UNAVAILABLE, never cacheable as success)
        source_missing = (not replication.artifact_available) or (
            replication.http_status is not None and replication.http_status >= 400
        )
        if source_missing:
            flags.append(
                AuditFlag(
                    code="REPLICATION_SOURCE_UNAVAILABLE",
                    severity="WARNING",
                    sheet_id="LDSC-08",
                    message=(
                        f"Replication artifact {replication.accession!r} unavailable "
                        f"(http_status={replication.http_status}); not negative replication (ESI-017) "
                        "and not cacheable as a successful result (P0-10)."
                    ),
                    metrics={"accession": replication.accession, "http_status": replication.http_status},
                )
            )
            res_unavail = ReplicationAuditResult(
                discovery_accession=discovery.accession,
                replication_accession=replication.accession,
                classification=ReplicationClassification.SOURCE_UNAVAILABLE,
                overlapping_cohorts=tuple(sorted(set(disc_cohorts) & set(rep_cohorts))),
                discovery_cohorts_resolved=disc_cohorts,
                replication_cohorts_resolved=rep_cohorts,
                phenotype_match=pheno_match,
                ancestry_match=anc_match,
                build_match=build_match,
                artifact_validated=False,
                independent_replication_count=0,
                effect_concordant=None,
                cacheable_as_success=False,
                bar_increment=BAR_INCREMENT,
            )
            return Result(
                value=res_unavail,
                stage="replication_gateway",
                schema="enter-ldsc/replication/v3.0",
                flags=tuple(flags),
                certificates={"classification": ReplicationClassification.SOURCE_UNAVAILABLE.value},
                tier=EvidenceTier.H1_HERITABILITY_OR_RG,
            )

        overlap = tuple(sorted(set(disc_cohorts) & set(rep_cohorts)))
        effect_concordant: Optional[bool] = None
        if (
            discovery_effect is not None
            and replication_effect is not None
            and math.isfinite(float(discovery_effect))
            and math.isfinite(float(replication_effect))
        ):
            effect_concordant = bool((float(discovery_effect) * float(replication_effect)) > 0.0)

        rep_sig = bool(
            replication_p is not None
            and math.isfinite(float(replication_p))
            and float(replication_p) < alpha
        )

        if not disc_cohorts or not rep_cohorts:
            classification = ReplicationClassification.UNKNOWN_OVERLAP
            ind_count = 0
            flags.append(
                AuditFlag(
                    code="COHORT_OVERLAP_UNKNOWN",
                    severity="WARNING",
                    sheet_id="LDSC-08",
                    message=(
                        f"Constituent cohorts missing for {discovery.accession!r} or "
                        f"{replication.accession!r}; cannot certify independence."
                    ),
                )
            )
        elif overlap:
            classification = ReplicationClassification.OVERLAPPING_COHORT_CONFIRMATION
            ind_count = 0
            sev = "BLOCK" if claimed_independent else "WARNING"
            flags.append(
                AuditFlag(
                    code="E103_22_OVERLAPPING_COHORT_DETECTED",
                    severity=sev,
                    sheet_id="LDSC-08",
                    message=(
                        f"Cohort overlap detected between {discovery.accession!r} and "
                        f"{replication.accession!r}: {list(overlap)}. Cannot be labeled "
                        "INDEPENDENT_REPLICATION (ESI-005 / E103-22)."
                    ),
                    metrics={"overlapping_cohorts": list(overlap)},
                )
            )
        elif not pheno_match:
            classification = ReplicationClassification.EXTERNAL_CONSISTENCY
            ind_count = 0
            flags.append(
                AuditFlag(
                    code="PHENOTYPE_MISMATCH_EXTERNAL_CONSISTENCY",
                    severity="INFO",
                    sheet_id="LDSC-08",
                    message=(
                        f"Phenotypes differ ({discovery.phenotype!r} vs {replication.phenotype!r}); "
                        "classified as EXTERNAL_CONSISTENCY rather than INDEPENDENT_REPLICATION."
                    ),
                )
            )
        else:
            classification = ReplicationClassification.INDEPENDENT_REPLICATION
            if effect_concordant is False:
                ind_count = 0
                flags.append(
                    AuditFlag(
                        code="REPLICATION_DIRECTION_DISCORDANT",
                        severity="WARNING",
                        sheet_id="LDSC-08",
                        message="Independent replication cohort is directionally discordant.",
                    )
                )
            elif replication_p is not None and not rep_sig:
                ind_count = 0
            elif effect_concordant is None and replication_p is None:
                # Metadata-only audit: independent cohort structure confirmed, effect not yet tested
                ind_count = 0
            else:
                ind_count = 1

        if not build_match:
            flags.append(
                AuditFlag(
                    code="REPLICATION_BUILD_MISMATCH",
                    severity="WARNING",
                    sheet_id="LDSC-08",
                    message=(
                        f"Genome build mismatch ({discovery.genomic_build} vs {replication.genomic_build}); "
                        "coordinate liftover/harmonization required before variant-level matching."
                    ),
                )
            )

        out = ReplicationAuditResult(
            discovery_accession=discovery.accession,
            replication_accession=replication.accession,
            classification=classification,
            overlapping_cohorts=overlap,
            discovery_cohorts_resolved=disc_cohorts,
            replication_cohorts_resolved=rep_cohorts,
            phenotype_match=pheno_match,
            ancestry_match=anc_match,
            build_match=build_match,
            artifact_validated=True,
            independent_replication_count=ind_count,
            effect_concordant=effect_concordant,
            cacheable_as_success=True,
            bar_increment=BAR_INCREMENT,
        )
        ev = EvidenceAssessment(
            estimate_status=EstimateStatus.ESTIMATED,
            uncertainty_status=UncertaintyStatus.NOT_EVALUATED,
            reference_validation=(
                ValidationStatus.EXTERNALLY_REPLICATED
                if ind_count >= 1
                else ValidationStatus.INTERNAL_TESTED
            ),
            interpretation_scope=InterpretationScope.GENOME_WIDE_ASSOCIATION,
        )
        return Result(
            value=out,
            stage="replication_gateway",
            schema="enter-ldsc/replication/v3.0",
            flags=tuple(flags),
            certificates={
                "classification": classification.value,
                "independent_replication_count": ind_count,
            },
            scale=EvidenceScale.OBSERVED,
            tier=EvidenceTier.H1_HERITABILITY_OR_RG,
            evidence=ev,
        )


# ---------------------------------------------------------------------------
# LDSC-09: Chromosome X and PAR-aware handling
# ---------------------------------------------------------------------------


class ChromosomeDomain(str, Enum):
    """Explicit chromosome domain contract (LDSC-09)."""

    AUTOSOMAL = "AUTOSOMAL"
    CHR_X_NON_PAR = "CHR_X_NON_PAR"
    CHR_X_PAR1 = "CHR_X_PAR1"
    CHR_X_PAR2 = "CHR_X_PAR2"
    CHR_Y = "CHR_Y"
    MITOCHONDRIAL = "MITOCHONDRIAL"
    UNRESOLVED = "UNRESOLVED"


class ChromosomeMissingReason(str, Enum):
    """Six explicitly distinct chromosome / coordinate missingness states (LDSC-09)."""

    COORDINATE_UNRESOLVED = "COORDINATE_UNRESOLVED"
    ASSEMBLY_MISMATCH = "ASSEMBLY_MISMATCH"
    PAR_REFERENCE_UNAVAILABLE = "PAR_REFERENCE_UNAVAILABLE"
    CHROMOSOME_X_UNSUPPORTED = "CHROMOSOME_X_UNSUPPORTED"
    NO_VARIANTS_IN_REGION = "NO_VARIANTS_IN_REGION"
    NO_VALID_VARIANTS_AFTER_QC = "NO_VALID_VARIANTS_AFTER_QC"


# Standard human PAR1 / PAR2 boundaries (GRCh37/hg19 and GRCh38/hg38)
PAR_BOUNDARIES: Dict[str, Dict[str, Tuple[int, int]]] = {
    "GRCH37": {"PAR1": (60_001, 2_699_520), "PAR2": (154_931_044, 155_260_560)},
    "HG19": {"PAR1": (60_001, 2_699_520), "PAR2": (154_931_044, 155_260_560)},
    "GRCH38": {"PAR1": (10_001, 2_781_479), "PAR2": (155_701_383, 156_030_895)},
    "HG38": {"PAR1": (10_001, 2_781_479), "PAR2": (155_701_383, 156_030_895)},
}


@dataclass(frozen=True)
class ChromosomeDomainScope:
    """Method and reference-panel validity contract for a chromosome domain (LDSC-09)."""

    domain: ChromosomeDomain
    genomic_build: str
    sex_composition: str = "sex_combined"
    dosage_convention: str = "0_1_2_diploid"
    reference_panel_compatible: bool = True
    method_validated_for_domain: bool = True
    par_reference_available: bool = False


@dataclass(frozen=True)
class GeneRegionAuditResult:
    """Explicit diagnostic for a gene's chromosome domain and variant availability (LDSC-09)."""

    gene_symbol: str
    domain: ChromosomeDomain
    evaluable: bool
    missing_reason: Optional[ChromosomeMissingReason]
    n_raw_variants: int
    n_qc_variants: int
    inferred_from_chrom_only: bool
    detail: str
    flags: Tuple[AuditFlag, ...]
    bar_increment: int = BAR_INCREMENT

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError("BAR_INCREMENT must remain 0 in GeneRegionAuditResult.")
        if self.inferred_from_chrom_only:
            raise ValueError(
                "LDSC-09 violation: PAR/chromosome missingness must never be inferred solely from chromosome."
            )


def _normalize_chrom(chrom: Optional[str]) -> Optional[str]:
    if chrom is None:
        return None
    s = str(chrom).strip().upper()
    if s.startswith("CHR"):
        s = s[3:]
    if not s:
        return None
    return s


def classify_chrx_domain(
    chrom: Optional[str],
    start: Optional[int],
    end: Optional[int],
    genomic_build: str = "GRCh38",
) -> ChromosomeDomain:
    """Classify chromosome domain using verified coordinates (never inferring PAR1 from chrom alone)."""
    c = _normalize_chrom(chrom)
    if c is None or start is None or end is None:
        return ChromosomeDomain.UNRESOLVED
    if c.isdigit() and 1 <= int(c) <= 22:
        return ChromosomeDomain.AUTOSOMAL
    if c in ("Y", "24"):
        return ChromosomeDomain.CHR_Y
    if c in ("M", "MT", "26"):
        return ChromosomeDomain.MITOCHONDRIAL
    if c in ("X", "23"):
        bkey = genomic_build.strip().upper()
        if bkey not in PAR_BOUNDARIES:
            return ChromosomeDomain.UNRESOLVED
        p1_lo, p1_hi = PAR_BOUNDARIES[bkey]["PAR1"]
        p2_lo, p2_hi = PAR_BOUNDARIES[bkey]["PAR2"]
        if end >= p1_lo and start <= p1_hi:
            return ChromosomeDomain.CHR_X_PAR1
        if end >= p2_lo and start <= p2_hi:
            return ChromosomeDomain.CHR_X_PAR2
        return ChromosomeDomain.CHR_X_NON_PAR
    return ChromosomeDomain.UNRESOLVED


def audit_gene_chromosome_domain(
    gene_symbol: str,
    chrom: Optional[str],
    start: Optional[int],
    end: Optional[int],
    gene_build: str,
    scope: ChromosomeDomainScope,
    n_raw_variants: int = 0,
    n_qc_variants: int = 0,
) -> GeneRegionAuditResult:
    """Audit chromosome domain and distinguish all six LDSC-09 failure states.

    Crucially, if coordinates (`start` or `end`) or `chrom` are unresolved (e.g., CRLF2
    without resolved coordinates), returns `COORDINATE_UNRESOLVED` and NEVER infers
    `PAR_REFERENCE_UNAVAILABLE` from chromosome X alone.
    """
    flags: list[AuditFlag] = []

    if chrom is None or start is None or end is None:
        flags.append(
            AuditFlag(
                code=ChromosomeMissingReason.COORDINATE_UNRESOLVED.value,
                severity="WARNING",
                sheet_id="LDSC-09",
                message=(
                    f"Gene {gene_symbol!r} has unresolved coordinates "
                    f"(chrom={chrom!r}, start={start!r}, end={end!r}); "
                    "classified as COORDINATE_UNRESOLVED (not inferred as PAR1)."
                ),
            )
        )
        return GeneRegionAuditResult(
            gene_symbol=gene_symbol,
            domain=ChromosomeDomain.UNRESOLVED,
            evaluable=False,
            missing_reason=ChromosomeMissingReason.COORDINATE_UNRESOLVED,
            n_raw_variants=n_raw_variants,
            n_qc_variants=n_qc_variants,
            inferred_from_chrom_only=False,
            detail="Gene coordinates unresolved; PAR status not inferred from chromosome.",
            flags=tuple(flags),
        )

    if gene_build.strip().upper() != scope.genomic_build.strip().upper():
        flags.append(
            AuditFlag(
                code=ChromosomeMissingReason.ASSEMBLY_MISMATCH.value,
                severity="BLOCK",
                sheet_id="LDSC-09",
                message=(
                    f"Gene {gene_symbol!r} build ({gene_build}) != scope build ({scope.genomic_build})."
                ),
            )
        )
        return GeneRegionAuditResult(
            gene_symbol=gene_symbol,
            domain=ChromosomeDomain.UNRESOLVED,
            evaluable=False,
            missing_reason=ChromosomeMissingReason.ASSEMBLY_MISMATCH,
            n_raw_variants=n_raw_variants,
            n_qc_variants=n_qc_variants,
            inferred_from_chrom_only=False,
            detail=f"Assembly mismatch: {gene_build} vs {scope.genomic_build}.",
            flags=tuple(flags),
        )

    domain = classify_chrx_domain(chrom, start, end, genomic_build=scope.genomic_build)

    if domain in (ChromosomeDomain.CHR_X_PAR1, ChromosomeDomain.CHR_X_PAR2) and not scope.par_reference_available:
        flags.append(
            AuditFlag(
                code=ChromosomeMissingReason.PAR_REFERENCE_UNAVAILABLE.value,
                severity="WARNING",
                sheet_id="LDSC-09",
                message=(
                    f"Gene {gene_symbol!r} maps to verified {domain.value} coordinates "
                    f"({chrom}:{start}-{end}), but PAR reference panel is unavailable."
                ),
            )
        )
        return GeneRegionAuditResult(
            gene_symbol=gene_symbol,
            domain=domain,
            evaluable=False,
            missing_reason=ChromosomeMissingReason.PAR_REFERENCE_UNAVAILABLE,
            n_raw_variants=n_raw_variants,
            n_qc_variants=n_qc_variants,
            inferred_from_chrom_only=False,
            detail=f"Verified {domain.value} coordinates but PAR reference unavailable.",
            flags=tuple(flags),
        )

    if domain == ChromosomeDomain.CHR_X_NON_PAR and (
        not scope.method_validated_for_domain or not scope.reference_panel_compatible
    ):
        flags.append(
            AuditFlag(
                code=ChromosomeMissingReason.CHROMOSOME_X_UNSUPPORTED.value,
                severity="WARNING",
                sheet_id="LDSC-09",
                message=(
                    f"Gene {gene_symbol!r} lies on non-PAR chrX, which is unsupported by the "
                    "current method or reference panel scope."
                ),
            )
        )
        return GeneRegionAuditResult(
            gene_symbol=gene_symbol,
            domain=domain,
            evaluable=False,
            missing_reason=ChromosomeMissingReason.CHROMOSOME_X_UNSUPPORTED,
            n_raw_variants=n_raw_variants,
            n_qc_variants=n_qc_variants,
            inferred_from_chrom_only=False,
            detail="Non-PAR chromosome X unsupported under current ChromosomeDomainScope.",
            flags=tuple(flags),
        )

    if n_raw_variants <= 0:
        return GeneRegionAuditResult(
            gene_symbol=gene_symbol,
            domain=domain,
            evaluable=False,
            missing_reason=ChromosomeMissingReason.NO_VARIANTS_IN_REGION,
            n_raw_variants=n_raw_variants,
            n_qc_variants=n_qc_variants,
            inferred_from_chrom_only=False,
            detail=f"No GWAS variants found in region {chrom}:{start}-{end}.",
            flags=tuple(flags),
        )

    if n_qc_variants <= 0:
        return GeneRegionAuditResult(
            gene_symbol=gene_symbol,
            domain=domain,
            evaluable=False,
            missing_reason=ChromosomeMissingReason.NO_VALID_VARIANTS_AFTER_QC,
            n_raw_variants=n_raw_variants,
            n_qc_variants=n_qc_variants,
            inferred_from_chrom_only=False,
            detail=f"All {n_raw_variants} variants in {chrom}:{start}-{end} failed QC.",
            flags=tuple(flags),
        )

    return GeneRegionAuditResult(
        gene_symbol=gene_symbol,
        domain=domain,
        evaluable=True,
        missing_reason=None,
        n_raw_variants=n_raw_variants,
        n_qc_variants=n_qc_variants,
        inferred_from_chrom_only=False,
        detail=f"Evaluable in {domain.value} with {n_qc_variants}/{n_raw_variants} QC-passing variants.",
        flags=tuple(flags),
    )
