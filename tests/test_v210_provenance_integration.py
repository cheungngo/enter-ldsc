"""Tests for enter-ldsc v2.1.0 empirical provenance and ExecutionMode integration."""

from __future__ import annotations

import enter_ldsc
from enter_ldsc.governance.provenance import (
    EvidenceOrigin,
    ExecutionMode,
    certify_ldsc_origin,
)


def test_version_is_210() -> None:
    assert enter_ldsc.__version__ == "2.1.0"


def test_ldsc_origin_propagation_and_promotion_gate() -> None:
    emp = certify_ldsc_origin(
        "h2_obs",
        (EvidenceOrigin.EMPIRICAL_RAW, EvidenceOrigin.EXTERNAL_REFERENCE),
        mode=ExecutionMode.EMPIRICAL_STRICT,
        for_promotion=True,
    )
    assert emp.origin == EvidenceOrigin.EMPIRICAL_DERIVED
    assert emp.empirical_promotable is True

    hyb = certify_ldsc_origin(
        "rg_cross",
        (EvidenceOrigin.EMPIRICAL_RAW, EvidenceOrigin.SIMULATED),
        mode=ExecutionMode.EMPIRICAL_STRICT,
        for_promotion=True,
    )
    assert hyb.origin == EvidenceOrigin.HYBRID
    assert hyb.empirical_promotable is False
