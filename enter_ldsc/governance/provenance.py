"""Empirical provenance and execution-mode bridge for enter-ldsc v2.1.0 (standalone + enter-core>=1.1.0)."""

from __future__ import annotations

from dataclasses import dataclass

try:
    from enter_core.provenance import (
        EvidenceOrigin,
        ExecutionMode,
        ExecutionPolicyViolation,
        check_execution_allowed,
        is_empirical_promotable,
        propagate_origin,
    )

    _BACKEND = "enter-core"
except ImportError:
    from enum import Enum

    _BACKEND = "standalone"

    class EvidenceOrigin(str, Enum):  # type: ignore[no-redef]
        EMPIRICAL_RAW = "EMPIRICAL_RAW"
        EMPIRICAL_DERIVED = "EMPIRICAL_DERIVED"
        EMPIRICAL_CACHE_VERIFIED = "EMPIRICAL_CACHE_VERIFIED"
        EXTERNAL_REFERENCE = "EXTERNAL_REFERENCE"
        CURATED_BENCHMARK = "CURATED_BENCHMARK"
        SIMULATED = "SIMULATED"
        SYNTHETIC = "SYNTHETIC"
        HYBRID = "HYBRID"
        UNVERIFIED_CACHE = "UNVERIFIED_CACHE"
        UNKNOWN = "UNKNOWN"

    class ExecutionMode(str, Enum):  # type: ignore[no-redef]
        EMPIRICAL_STRICT = "EMPIRICAL_STRICT"
        EMPIRICAL_EXPLORATORY = "EMPIRICAL_EXPLORATORY"
        BENCHMARK = "BENCHMARK"
        SIMULATION = "SIMULATION"
        UNIT_TEST = "UNIT_TEST"

    class ExecutionPolicyViolation(RuntimeError):  # type: ignore[no-redef]
        pass

    def is_empirical_promotable(origin: EvidenceOrigin) -> bool:
        return origin in {
            EvidenceOrigin.EMPIRICAL_RAW,
            EvidenceOrigin.EMPIRICAL_DERIVED,
            EvidenceOrigin.EMPIRICAL_CACHE_VERIFIED,
        }

    def propagate_origin(*origins: EvidenceOrigin) -> EvidenceOrigin:
        if not origins:
            return EvidenceOrigin.UNKNOWN
        uniq = set(origins)
        emp = {EvidenceOrigin.EMPIRICAL_RAW, EvidenceOrigin.EMPIRICAL_DERIVED, EvidenceOrigin.EMPIRICAL_CACHE_VERIFIED}
        non = {EvidenceOrigin.SIMULATED, EvidenceOrigin.SYNTHETIC, EvidenceOrigin.CURATED_BENCHMARK, EvidenceOrigin.HYBRID}
        if (uniq & emp) and (uniq & non):
            return EvidenceOrigin.HYBRID
        if uniq <= (emp | {EvidenceOrigin.EXTERNAL_REFERENCE}) and (uniq & emp):
            return EvidenceOrigin.EMPIRICAL_DERIVED
        if EvidenceOrigin.SIMULATED in uniq:
            return EvidenceOrigin.SIMULATED
        return EvidenceOrigin.UNKNOWN

    def check_execution_allowed(
        mode: ExecutionMode,
        origin: EvidenceOrigin,
        *,
        for_promotion: bool = False,
        raise_on_violation: bool = True,
    ) -> bool:
        ok = True
        if mode in {ExecutionMode.EMPIRICAL_STRICT, ExecutionMode.EMPIRICAL_EXPLORATORY}:
            if origin in {EvidenceOrigin.SIMULATED, EvidenceOrigin.SYNTHETIC, EvidenceOrigin.HYBRID, EvidenceOrigin.CURATED_BENCHMARK}:
                ok = False
        if for_promotion and (mode != ExecutionMode.EMPIRICAL_STRICT or not is_empirical_promotable(origin)):
            ok = False
        if not ok and raise_on_violation:
            raise ExecutionPolicyViolation(f"Origin {origin.value} forbidden under {mode.value}.")
        return ok


@dataclass(frozen=True)
class LDSCEvidenceEnvelope:
    """Provenance-bearing envelope for LDSC heritability / rg estimates."""

    estimand: str
    origin: EvidenceOrigin
    mode: ExecutionMode
    empirical_promotable: bool
    backend: str


def certify_ldsc_origin(
    estimand: str,
    upstream_origins: tuple[EvidenceOrigin, ...],
    *,
    mode: ExecutionMode = ExecutionMode.EMPIRICAL_STRICT,
    for_promotion: bool = True,
) -> LDSCEvidenceEnvelope:
    """Transitively propagate upstream origins and enforce ExecutionMode before LDSC promotion."""
    merged = propagate_origin(*upstream_origins)
    allowed = check_execution_allowed(mode, merged, for_promotion=for_promotion, raise_on_violation=False)
    return LDSCEvidenceEnvelope(
        estimand=estimand,
        origin=merged,
        mode=mode,
        empirical_promotable=(allowed and is_empirical_promotable(merged)),
        backend=_BACKEND,
    )
