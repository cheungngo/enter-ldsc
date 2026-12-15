"""Enter-LDSC v2.0.0: Audited Python 3 Genomic LD Score Regression Engine.

Unifies five 2025-2026 LDSC frontiers (SUMMIT+, LDSC++ IMS-segmented regression,
AFT-LDSC+, LDSPEC+, PHBC/J-PEP) and CBIIT/ldsc parity under formal Enter-sheet
certificates, locking BAR_INCREMENT = 0 and bot_MISS != 0.0.
"""

from __future__ import annotations

from enter_ldsc._compat import ENTER_CORE_VERSION, ENTER_CORE_WIRED, ExperimentalWarning
from enter_ldsc.types import (
    BAR_INCREMENT,
    EPISTEMIC_LOCK_STATEMENT,
    AlignmentStatus,
    AuditFlag,
    EstimateStatus,
    EvidenceAssessment,
    EvidenceScale,
    EvidenceTier,
    FrameAuditScope,
    InterpretationScope,
    LDComputationMode,
    LedgerOrientation,
    Lifted,
    MissingReason,
    MissingSentinel,
    PartitionConstraint,
    RegressionMode,
    ReplayLevel,
    Result,
    RGUncertaintyMethod,
    ScaleMetadata,
    SketchValidationStatus,
    UncertaintyStatus,
    ValidationStatus,
    VariantUniverse,
    is_missing,
)

__version__ = "2.1.0"

__all__ = [
    "__version__",
    "BAR_INCREMENT",
    "EPISTEMIC_LOCK_STATEMENT",
    "ENTER_CORE_WIRED",
    "ENTER_CORE_VERSION",
    "ExperimentalWarning",
    "AlignmentStatus",
    "AuditFlag",
    "EstimateStatus",
    "EvidenceAssessment",
    "EvidenceScale",
    "EvidenceTier",
    "FrameAuditScope",
    "InterpretationScope",
    "LDComputationMode",
    "LedgerOrientation",
    "Lifted",
    "MissingReason",
    "MissingSentinel",
    "PartitionConstraint",
    "RegressionMode",
    "ReplayLevel",
    "Result",
    "RGUncertaintyMethod",
    "ScaleMetadata",
    "SketchValidationStatus",
    "UncertaintyStatus",
    "ValidationStatus",
    "VariantUniverse",
    "is_missing",
]

from enter_ldsc.governance.provenance import EvidenceOrigin, ExecutionMode, LDSCEvidenceEnvelope, certify_ldsc_origin
