"""Exhaustive machine-readable accounting of all 1,518 Enter sheets and 372 OpenAI families.

Encodes the complete partition of T665U_MANUSCRIPT_SURVEY_APPENDIX.csv (1,518 rows):
  - enter.grok.me/browse: 649 registered N. Cheung sheets
  - enter.grok.me/openai: 719 manuscripts across 372 families (38 local Oai* audit records)
  - enter.grok.me/problems: 17 cards (16 numbered QG cards + Cortical register)

Partition sum invariant:
  356 + 100 + 93 + 76 + 70 + 38 + 19 + 18 + 15 + 10 + 723 == 1,518.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Final, List, Optional, Tuple


TOTAL_SURVEYED_SHEETS: Final[int] = 1518
BROWSE_REGISTERED_SHEETS: Final[int] = 649
OPENAI_CATALOG_MANUSCRIPTS: Final[int] = 719
OPENAI_CATALOG_FAMILIES: Final[int] = 372
PROBLEMS_CARDS_COUNT: Final[int] = 17


class SheetDisposition(str, Enum):
    """Explicit disposition of each Enter-sheet cluster under BAR_INCREMENT = 0."""

    INCORPORATED = "INCORPORATED"
    SELECTIVE = "SELECTIVE"
    CORE_ENGINE = "CORE_ENGINE"
    CI_AND_PRUNING = "CI_AND_PRUNING"
    AFT_AND_AUDIT = "AFT_AND_AUDIT"
    SKETCHING = "SKETCHING"
    LDSPEC = "LDSPEC"
    CERTIFICATES = "CERTIFICATES"
    QUARANTINED = "QUARANTINED"


@dataclass(frozen=True)
class SheetClusterRecord:
    """Single canonical cluster entry in the exhaustive 1,518-sheet registry."""

    cluster_id: str
    title: str
    key_sheet_ids: Tuple[str, ...]
    record_count: int
    disposition: SheetDisposition
    enter_ldsc_modules: Tuple[str, ...]
    incorporated_pattern: str
    standing_non_claim_lock: str


SHEET_CLUSTERS: Final[Tuple[SheetClusterRecord, ...]] = (
    SheetClusterRecord(
        cluster_id="C1",
        title="Conic Microlocal Core",
        key_sheet_ids=("Manuscript I", "I-B-G-Cert-A", "I-C-CERT", "Pos-Split-A"),
        record_count=93,
        disposition=SheetDisposition.INCORPORATED,
        enter_ldsc_modules=("enter_ldsc/pleiotropy/phbc_jpep.py",),
        incorporated_pattern=(
            "Exact dual-certificate positivity cones (Pos-Split-A) constraining partitioned "
            "liability h^2 >= 0 in PHBC/J-PEP; KKT dual-certificate residual bounds (I-C-CERT)."
        ),
        standing_non_claim_lock="No spacetime cone or microlocal host dynamics imported into genetics.",
    ),
    SheetClusterRecord(
        cluster_id="C2",
        title="Landmark & O.1 Cone Ladder",
        key_sheet_ids=("VII-A", "VII-J", "IX-E-3", "XI-E-Cone-A", "XVI-O1-CONE*"),
        record_count=356,
        disposition=SheetDisposition.SELECTIVE,
        enter_ldsc_modules=(
            "enter_ldsc/governance/ledger.py",
            "enter_ldsc/regress/segmented_ims.py",
        ),
        incorporated_pattern=(
            "Scheduled causal dependency DAGs (VII-J) for GWAS->LD->SEM pipeline provenance; "
            "two-way commutator bridge (IX-E-3) for segment-boundary audit."
        ),
        standing_non_claim_lock="O.1, Gate 0, ST4b, and XVI-N remain NOT_CLOSED; zero bar increment.",
    ),
    SheetClusterRecord(
        cluster_id="C3",
        title="X-Series Spectral, Cutoff, IMS, Clock & Horizon Suite",
        key_sheet_ids=(
            "X-Kernel-IMS-A",
            "X-Fisher-Clock-ST",
            "X-Horizon-Slack-ST",
            "X-Cutoff-B",
            "X-Stokes-Resurgence-GS-A",
            "X-Form-Index-v4",
        ),
        record_count=100,
        disposition=SheetDisposition.CORE_ENGINE,
        enter_ldsc_modules=(
            "enter_ldsc/regress/segmented_ims.py",
            "enter_ldsc/survival/aft_chrono.py",
            "enter_ldsc/pleiotropy/phbc_jpep.py",
            "enter_ldsc/governance/ledger.py",
        ),
        incorporated_pattern=(
            "IMS partition-of-unity segmented regression (LDSC++); Fisher clock calibration & "
            "Stokes tail resurgence (AFT-LDSC+); cross-trait slack confinement (PHBC); "
            "append-only X-Form-Index-v4 Merkle ledger."
        ),
        standing_non_claim_lock="Finite-cutoff and clock identities are statistical diagnostics, not UV-horizon theorems.",
    ),
    SheetClusterRecord(
        cluster_id="C4",
        title="Problem Companion Suite",
        key_sheet_ids=(
            "P1-Subspace-A",
            "P1-Cheb-A",
            "P1-TwoClock-A",
            "P2-GramRate-ST",
            "P2-Rel-Cancel-ST",
            "P2-Holonomy-ST",
            "P12-Seesaw-ST",
        ),
        record_count=70,
        disposition=SheetDisposition.CORE_ENGINE,
        enter_ldsc_modules=(
            "enter_ldsc/ld/summit_rp.py",
            "enter_ldsc/survival/aft_chrono.py",
            "enter_ldsc/pair/ldspec_cancel.py",
            "enter_ldsc/pleiotropy/phbc_jpep.py",
        ),
        incorporated_pattern=(
            "Gram-Schur LD positivity (SUMMIT+); Chebyshev spectral LD screen; Relative "
            "Sign-Cancellation Index & holonomy (LDSPEC+); codimension-bounded subspace rank "
            "& intercept-slope seesaw bounds (PHBC/Genomic SEM)."
        ),
        standing_non_claim_lock="Companion inequalities apply strictly as finite-matrix genomic estimators.",
    ),
    SheetClusterRecord(
        cluster_id="C5",
        title="VPVNP 10-Sheet Suite",
        key_sheet_ids=(
            "VPVNP-Bridge-0",
            "VPVNP-Tower-Cut-A",
            "VPVNP-Border-Audit-A",
            "VPVNP-CAT0-Price-A",
            "VPVNP-Lean-Comparator-0",
        ),
        record_count=10,
        disposition=SheetDisposition.CI_AND_PRUNING,
        enter_ldsc_modules=(
            "enter_ldsc/governance/negative_controls.py",
            "enter_ldsc/pleiotropy/phbc_jpep.py",
            "enter_ldsc/experimental/cat0_curvature.py",
        ),
        incorporated_pattern=(
            "Mandatory negative-control calibration harness (Bridge-0); dyadic tower-cut pruning "
            "for multi-annotation J-PEP/S-LDSC; border-audit variance floor; quarantined CAT(0) "
            "cross-ancestry curvature diagnostic."
        ),
        standing_non_claim_lock="CAT(0) curvature stays quarantined under ADR-005; no complexity separation claimed.",
    ),
    SheetClusterRecord(
        cluster_id="C6",
        title="Dual-Ledger & Chrono-Temporal Suite",
        key_sheet_ids=(
            "Dual-Ledger-Temporal-A",
            "Dual-Ledger-DM-Mind-Obs-A",
            "Dual-Ledger-DM-Mind-Obs-B",
            "Dual-Ledger-Chrono-DM-Backward-A",
            "Chrono-Extract-A",
        ),
        record_count=76,
        disposition=SheetDisposition.AFT_AND_AUDIT,
        enter_ldsc_modules=("enter_ldsc/survival/aft_chrono.py",),
        incorporated_pattern=(
            "Prospective vs retrospective AFT-LDSC ledger separation; pre-registered "
            "confounder-controlled falsification thresholds; finite calibration snapshots."
        ),
        standing_non_claim_lock="No dark-matter or consciousness claims; strictly temporal/statistical governance.",
    ),
    SheetClusterRecord(
        cluster_id="C7",
        title="GRH / Artin Analytic Number Theory & Filling Suite",
        key_sheet_ids=("GRH-Complete-Proof-Architecture-A (v4-v12)", "Artin-Gate2-MultiPlace-Bessel-A"),
        record_count=19,
        disposition=SheetDisposition.SKETCHING,
        enter_ldsc_modules=("enter_ldsc/ld/summit_rp.py",),
        incorporated_pattern=(
            "Sylvester-Hadamard Hilbert-Schmidt vs operator-norm gap and r-paving-to-filling "
            "bridge (GRH-v9) powering SUMMIT+ random-projection variance certificates."
        ),
        standing_non_claim_lock="Arithmetic zeta hypotheses are never used as genomic premises.",
    ),
    SheetClusterRecord(
        cluster_id="C8",
        title="Enter-BioInfo, Frame/Voronoi, Block-Split, Enter-Q & FTQC Suite",
        key_sheet_ids=(
            "Enter-BioInfo-Methods-A",
            "Enter-Frame-Perturb-A",
            "Enter-Voronoi-Cone-A",
            "Enter-Coupled-Block-Split-A",
            "Enter-Q",
            "FTQC-KL-Clamp",
        ),
        record_count=15,
        disposition=SheetDisposition.CORE_ENGINE,
        enter_ldsc_modules=(
            "enter_ldsc/ld/summit_rp.py",
            "enter_ldsc/regress/segmented_ims.py",
            "enter_ldsc/pair/ldspec_cancel.py",
            "enter_ldsc/_compat.py",
            "enter_ldsc/governance/ast_guard.py",
        ),
        incorporated_pattern=(
            "Huber-Voronoi segment weights, Weyl frame perturbation, coupled LD-block splitting, "
            "KL-Chernoff sequential stopping, and Enter-Q static quarantine."
        ),
        standing_non_claim_lock="Enter-Q compiler flags and FTQC bounds do not raise clinical evidence tiers.",
    ),
    SheetClusterRecord(
        cluster_id="C9",
        title="Masullo Causal Dispersion & Stack-Trace Suite",
        key_sheet_ids=("Masullo-Causal-Disp-A", "Masullo-Stack-Trace-A", "Masullo-Enter-New-Results-A"),
        record_count=18,
        disposition=SheetDisposition.LDSPEC,
        enter_ldsc_modules=("enter_ldsc/pair/ldspec_cancel.py",),
        incorporated_pattern=(
            "Diagonal kernel cancellation separating single-SNP tau_c from proximal pair covariance "
            "omega_k in LDSPEC+; stabilizer weighting for dense repeat/MHC stacks."
        ),
        standing_non_claim_lock="Adopted strictly as linear-algebraic kernel decomposition patterns.",
    ),
    SheetClusterRecord(
        cluster_id="OAI",
        title="OpenAI Audit & Catalogue (enter.grok.me/openai: 719 manuscripts / 372 families)",
        key_sheet_ids=(
            "Oai290-A",
            "Oai280-B",
            "Oai280-C",
            "Oai282-A",
            "Oai300-Paving-Audit-A",
            "Oai227/272/276/283-A",
            "Oai003/014/029/203",
        ),
        record_count=38,
        disposition=SheetDisposition.CERTIFICATES,
        enter_ldsc_modules=(
            "enter_ldsc/types.py",
            "enter_ldsc/ld/summit_rp.py",
            "enter_ldsc/regress/segmented_ims.py",
            "enter_ldsc/pleiotropy/phbc_jpep.py",
            "enter_ldsc/governance/ledger.py",
        ),
        incorporated_pattern=(
            "Oai290-A witness-carrying Lifted[T]; Oai300 paving-to-filling conditioning; "
            "Oai280-B/C finite-confidence & algebraic gate verification; Oai282-A scale separation; "
            "Oai227/272/276/283 quarantine; non-genomic physics sheets (Oai069/119/212/265/279/282-B/365) excluded."
        ),
        standing_non_claim_lock="Recorded as documentary/engineering certificates; never imported as external axioms.",
    ),
    SheetClusterRecord(
        cluster_id="C10_AUX",
        title="Host-Spacetime, Hawking, Em01-A (215) + Auxiliary/Draft/Excerpt Sheets (508) & /problems 17 Cards",
        key_sheet_ids=(
            "Hawk01-07",
            "En01-08",
            "Em01-A",
            "Host-C-*",
            "Big01-05",
            "Problems Cards 1-16",
            "Cortical Register",
        ),
        record_count=723,
        disposition=SheetDisposition.QUARANTINED,
        enter_ldsc_modules=("enter_ldsc/governance/ast_guard.py",),
        incorporated_pattern=(
            "Explicitly rejected for genomic transfer under standing locks (Host C not created; "
            "Em01-A emergence rejected; Cards 15/16 time-machine bar 0/3; Cortical register 0/3). "
            "Only En01-B nuisance-cancelling control pattern is referenced conceptually in negative controls."
        ),
        standing_non_claim_lock="Strict non-transfer boundary enforced by AST import-linter and claim register.",
    ),
)


def get_cluster_by_id(cluster_id: str) -> Optional[SheetClusterRecord]:
    for rec in SHEET_CLUSTERS:
        if rec.cluster_id.upper() == cluster_id.upper():
            return rec
    return None


def audit_sheet_registry() -> Dict[str, object]:
    """Verify exact exhaustive partition of all 1,518 Enter sheets with zero silent omissions."""
    total = sum(c.record_count for c in SHEET_CLUSTERS)
    active = sum(c.record_count for c in SHEET_CLUSTERS if c.disposition != SheetDisposition.QUARANTINED)
    quarantined = sum(c.record_count for c in SHEET_CLUSTERS if c.disposition == SheetDisposition.QUARANTINED)
    ids = [c.cluster_id for c in SHEET_CLUSTERS]
    unique_ids = len(set(ids)) == len(ids)

    return {
        "total_accounted": total,
        "expected_total": TOTAL_SURVEYED_SHEETS,
        "exhaustive_match": bool(total == TOTAL_SURVEYED_SHEETS and unique_ids),
        "active_mapped_records": active,
        "quarantined_records": quarantined,
        "browse_registered_sheets": BROWSE_REGISTERED_SHEETS,
        "openai_catalog_manuscripts": OPENAI_CATALOG_MANUSCRIPTS,
        "openai_catalog_families": OPENAI_CATALOG_FAMILIES,
        "problems_cards": PROBLEMS_CARDS_COUNT,
        "n_clusters": len(SHEET_CLUSTERS),
    }
