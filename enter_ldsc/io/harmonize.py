"""Phase 0: Allele harmonization, palindromic EAF-guard, and allele-swap stress detection.

Rejects incompatible alleles and ambiguous palindromic SNPs (A/T, C/G with EAF in
[0.42, 0.58] or missing EAF) into witness-carrying Lifted[float] records so missing
or misaligned variants are never silently coerced to 0.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from enter_ldsc.io.cbiit_compat import SumstatsTable
from enter_ldsc.types import AuditFlag, EvidenceTier, Lifted, MissingReason, Result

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


def harmonize_sumstats_with_reference(
    sumstats: SumstatsTable,
    ref_alleles: Mapping[str, Tuple[str, str]],
    ref_eaf: Optional[Mapping[str, float]] = None,
    palindromic_eaf_band: Tuple[float, float] = (0.42, 0.58),
    min_info: Optional[float] = None,
) -> Result[HarmonizationReport]:
    """Align GWAS summary statistics to a reference allele panel with Oai290-A witnesses."""
    lo_eaf, hi_eaf = palindromic_eaf_band
    records: List[HarmonizedSNP] = []
    n_retained = 0
    n_flipped = 0
    n_palindromic_dropped = 0
    n_incompatible_dropped = 0
    n_missing_stat_dropped = 0
    n_not_in_ref = 0

    for idx, snp in enumerate(sumstats.snp):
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
                )
            )
            continue

        # Check incompatible alleles BEFORE EAF/palindromic logic
        c_a1, c_a2 = _complement_allele(g_a1), _complement_allele(g_a2)
        direct_match = (g_a1 == ref_a1 and g_a2 == ref_a2)
        direct_flip = (g_a1 == ref_a2 and g_a2 == ref_a1)
        strand_match = (c_a1 == ref_a1 and c_a2 == ref_a2)
        strand_flip = (c_a1 == ref_a2 and c_a2 == ref_a1)

        if not (direct_match or direct_flip or strand_match or strand_flip):
            n_incompatible_dropped += 1
            records.append(
                HarmonizedSNP(
                    snp=snp,
                    a1=ref_a1,
                    a2=ref_a2,
                    z_aligned=Lifted.missing(
                        MissingReason.ALLELE_MISMATCH,
                        detail=f"GWAS ({g_a1}/{g_a2}) incompatible with ref ({ref_a1}/{ref_a2})",
                        witness={"snp": snp, "gwas_alleles": f"{g_a1}/{g_a2}", "ref_alleles": f"{ref_a1}/{ref_a2}"},
                    ),
                    n=n_in,
                    info=info_in,
                    flipped=False,
                    action="DROPPED",
                )
            )
            continue

        if is_palindromic(g_a1, g_a2):
            # Palindromic SNPs require unambiguous EAF in both GWAS and reference
            r_eaf = ref_eaf[snp] if (ref_eaf is not None and snp in ref_eaf) else None
            if (
                eaf_in.is_missing
                or r_eaf is None
                or not np.isfinite(r_eaf)
                or (lo_eaf <= eaf_in.unwrap() <= hi_eaf)
                or (lo_eaf <= r_eaf <= hi_eaf)
            ):
                n_palindromic_dropped += 1
                records.append(
                    HarmonizedSNP(
                        snp=snp,
                        a1=ref_a1,
                        a2=ref_a2,
                        z_aligned=Lifted.missing(
                            MissingReason.PALINDROMIC_AMBIGUOUS,
                            detail=f"Ambiguous palindromic SNP {snp} ({g_a1}/{g_a2})",
                            witness={"snp": snp, "alleles": f"{g_a1}/{g_a2}"},
                        ),
                        n=n_in,
                        info=info_in,
                        flipped=False,
                        action="DROPPED",
                    )
                )
                continue

            g_eaf = eaf_in.unwrap()
            same_orient = abs(g_eaf - r_eaf) <= abs((1.0 - g_eaf) - r_eaf)
            flipped = not same_orient
            z_val = -z_in.unwrap() if flipped else z_in.unwrap()
            action = "STRAND_FLIPPED" if flipped else "EXACT"
        else:
            if direct_match:
                flipped = False
                z_val = z_in.unwrap()
                action = "EXACT"
            elif direct_flip:
                flipped = True
                z_val = -z_in.unwrap()
                action = "FLIPPED"
            elif strand_match:
                flipped = False
                z_val = z_in.unwrap()
                action = "STRAND_ALIGNED"
            else:
                flipped = True
                z_val = -z_in.unwrap()
                action = "STRAND_FLIPPED"

        n_retained += 1
        if flipped:
            n_flipped += 1
        records.append(
            HarmonizedSNP(
                snp=snp,
                a1=ref_a1,
                a2=ref_a2,
                z_aligned=Lifted.observed(float(z_val), witness={"snp": snp, "action": action}),
                n=n_in,
                info=info_in,
                flipped=flipped,
                action=action,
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
    )
    return Result(
        value=report,
        stage="phase0_harmonize",
        schema="enter_ldsc/harmonize@1",
        flags=tuple(flags),
        certificates={
            "retention_rate": float(n_retained / max(len(sumstats), 1)),
            "n_flipped": n_flipped,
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

    # Conditional expectation E[z_j | z_{-j}] using ridge-stabilized precision matrix
    r_reg = 0.5 * (r + r.T) + ridge * np.eye(m, dtype=np.float64)
    prec = np.linalg.inv(r_reg)
    diag_prec = np.diag(prec)
    # z_cond[j] = - (1 / prec[j,j]) * sum_{k != j} prec[j,k] * z[k]
    z_cond = z - (prec @ z) / diag_prec
    cond_var = np.maximum(1.0 / diag_prec, 1e-8)
    mismatch_z = (z - z_cond) / np.sqrt(cond_var)
    # Swapped alleles flip sign relative to strong LD neighbors: z_j * z_cond_j < 0 and |mismatch_z| > z_thresh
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
