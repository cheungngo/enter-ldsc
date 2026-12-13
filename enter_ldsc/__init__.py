"""Enter-LDSC: Audited Python 3 Genomic LD Score Regression Engine.

Unifies five 2025-2026 LDSC frontiers (SUMMIT+, LDSC++ IMS-segmented regression,
AFT-LDSC+, LDSPEC+, PHBC/J-PEP) and CBIIT/ldsc parity under formal Enter-sheet
certificates, locking BAR_INCREMENT = 0 and bot_MISS != 0.0.
"""

from __future__ import annotations

from enter_ldsc._compat import ENTER_CORE_VERSION, ENTER_CORE_WIRED, ExperimentalWarning
from enter_ldsc.types import (
    BAR_INCREMENT,
    EPISTEMIC_LOCK_STATEMENT,
    AuditFlag,
    EvidenceScale,
    EvidenceTier,
    LedgerOrientation,
    Lifted,
    MissingReason,
    MissingSentinel,
    Result,
    is_missing,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "BAR_INCREMENT",
    "EPISTEMIC_LOCK_STATEMENT",
    "ENTER_CORE_WIRED",
    "ENTER_CORE_VERSION",
    "ExperimentalWarning",
    "AuditFlag",
    "EvidenceScale",
    "EvidenceTier",
    "LedgerOrientation",
    "Lifted",
    "MissingReason",
    "MissingSentinel",
    "Result",
    "is_missing",
]
