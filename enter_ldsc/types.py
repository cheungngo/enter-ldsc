"""Core runtime invariants, witness-carrying Lifted[T] (Oai290-A), and Result[T] envelopes.

Enforces two standing structural invariants across all Enter-LDSC stages:
  1. BAR_INCREMENT = 0: Heritability, genetic correlation, or partitioning estimates
     never promote observational genetic associations into H3 clinical efficacy.
  2. bot_MISS != 0.0: Missing INFO scores, MAFs, alleles, or variances are represented
     by strict MissingSentinel / Lifted[T] witnesses that raise TypeError on numeric
     coercion or arithmetic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from typing import Any, Dict, Final, Generic, List, Mapping, Optional, Tuple, TypeVar, Union

import numpy as np

T = TypeVar("T")

BAR_INCREMENT: Final[int] = 0
EPISTEMIC_LOCK_STATEMENT: Final[str] = (
    "BAR_INCREMENT = 0: Paving-certified SUMMIT+ LD scores, IMS-localized LDSC++ "
    "segmented regression, Chrono-AFT survival LDSC, LDSPEC+ pair-correlation audits, "
    "and PHBC/J-PEP cone-constrained partitioning certify statistical variance decomposition "
    "only; they never promote genetic heritability or genetic correlation into clinical efficacy."
)


class MissingReason(str, Enum):
    """Typed reasons for witness-carrying missingness (Oai290-A / bot_MISS != 0.0)."""

    MISSING_INFO_SCORE = "MISSING_INFO_SCORE"
    MISSING_MAF = "MISSING_MAF"
    MISSING_SAMPLE_SIZE = "MISSING_SAMPLE_SIZE"
    MISSING_SUMMARY_STAT = "MISSING_SUMMARY_STAT"
    PALINDROMIC_AMBIGUOUS = "PALINDROMIC_AMBIGUOUS"
    ALLELE_MISMATCH = "ALLELE_MISMATCH"
    ALLELE_SWAP_DETECTED = "ALLELE_SWAP_DETECTED"
    LOW_INFO_EXCLUDED = "LOW_INFO_EXCLUDED"
    LD_MISMATCH_QUARANTINED = "LD_MISMATCH_QUARANTINED"
    CENSORING_TAIL_UNSTABLE = "CENSORING_TAIL_UNSTABLE"
    LEDGER_ORIENTATION_CONFLICT = "LEDGER_ORIENTATION_CONFLICT"
    SUBSPACE_RANK_COLLAPSE = "SUBSPACE_RANK_COLLAPSE"
    SCALE_CONFLATION_BLOCKED = "SCALE_CONFLATION_BLOCKED"
    INSUFFICIENT_SNPS = "INSUFFICIENT_SNPS"
    DEGENERATE_VARIANCE = "DEGENERATE_VARIANCE"
    EXPERIMENTAL_QUARANTINED = "EXPERIMENTAL_QUARANTINED"
    NOT_EVALUATED = "NOT_EVALUATED"
    INVALID_INPUT = "INVALID_INPUT"


class EvidenceScale(str, Enum):
    """Strict scale-conformal typing (Oai282-A)."""

    OBSERVED = "OBSERVED"
    LIABILITY = "LIABILITY"
    Z_SCORE = "Z_SCORE"


class LedgerOrientation(str, Enum):
    """Dual-Ledger-Temporal-A orientation lock for AFT-LDSC+ survival analyses."""

    PROSPECTIVE_HAZARD = "PROSPECTIVE_HAZARD"
    RETROSPECTIVE_ASCERTAINMENT = "RETROSPECTIVE_ASCERTAINMENT"


class EvidenceTier(str, Enum):
    """Algebraic evidence tier lattice verified by Oai280-C (BAR_INCREMENT = 0)."""

    H0_NULL = "H0_NULL"
    H1_HERITABILITY_OR_RG = "H1_HERITABILITY_OR_RG"
    H2_PARTITIONED_OR_PAIR_MECHANISM = "H2_PARTITIONED_OR_PAIR_MECHANISM"
    H3_CLINICAL_NEVER_PROMOTED = "H3_CLINICAL_NEVER_PROMOTED"


class MissingSentinel:
    """Strict typed sentinel enforcing bot_MISS != 0.0.

    Raises TypeError on all arithmetic, numeric conversions, boolean truthiness,
    and numeric format specifiers so missing values can never silently coerce to 0.0.
    """

    __slots__ = ("reason", "detail", "witness")

    def __init__(
        self,
        reason: Union[MissingReason, str] = MissingReason.NOT_EVALUATED,
        detail: str = "",
        witness: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.reason = reason if isinstance(reason, MissingReason) else MissingReason(str(reason))
        self.detail = str(detail)
        self.witness = dict(witness) if witness is not None else {}

    def _raise(self, op: str) -> Any:
        raise TypeError(
            f"Operation '{op}' forbidden on MissingSentinel({self.reason.value}: {self.detail!r}); "
            "bot_MISS != 0.0 invariant prevents silent zero coercion."
        )

    def __bool__(self) -> bool:
        raise TypeError(
            f"Truthiness test forbidden on MissingSentinel({self.reason.value}); use is_missing(x)."
        )

    def __float__(self) -> float:
        return self._raise("float()")

    def __int__(self) -> int:
        return self._raise("int()")

    def __format__(self, format_spec: str) -> str:
        if format_spec == "" or format_spec.endswith("s"):
            return format(str(self), format_spec)
        raise TypeError(
            f"Numeric format '{format_spec}' forbidden on MissingSentinel({self.reason.value}); "
            "check is_missing(x) before formatting."
        )

    def __add__(self, other: Any) -> Any:
        return self._raise("+")

    def __radd__(self, other: Any) -> Any:
        return self._raise("+")

    def __sub__(self, other: Any) -> Any:
        return self._raise("-")

    def __rsub__(self, other: Any) -> Any:
        return self._raise("-")

    def __mul__(self, other: Any) -> Any:
        return self._raise("*")

    def __rmul__(self, other: Any) -> Any:
        return self._raise("*")

    def __truediv__(self, other: Any) -> Any:
        return self._raise("/")

    def __rtruediv__(self, other: Any) -> Any:
        return self._raise("/")

    def __lt__(self, other: Any) -> bool:
        return self._raise("<")

    def __le__(self, other: Any) -> bool:
        return self._raise("<=")

    def __gt__(self, other: Any) -> bool:
        return self._raise(">")

    def __ge__(self, other: Any) -> bool:
        return self._raise(">=")

    def __eq__(self, other: object) -> bool:
        # Missing values are never equal to 0.0 or any numeric value; equal only by sentinel identity/reason.
        if isinstance(other, MissingSentinel):
            return self.reason == other.reason and self.detail == other.detail
        return False

    def __hash__(self) -> int:
        return hash(("MissingSentinel", self.reason, self.detail))

    def __repr__(self) -> str:
        return f"MissingSentinel({self.reason.value!r}, detail={self.detail!r})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "__missing__": True,
            "reason": self.reason.value,
            "detail": self.detail,
            "witness": self.witness,
        }


def is_missing(value: Any) -> bool:
    """Return True if value is a MissingSentinel, a missing Lifted, None, or non-finite float."""
    if isinstance(value, MissingSentinel):
        return True
    if isinstance(value, Lifted):
        return value.is_missing
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(not np.isfinite(float(value)))
    return False


@dataclass(frozen=True)
class Lifted(Generic[T]):
    """Oai290-A witness-carrying value wrapper enforcing bot_MISS != 0.0.

    Every scalar genomic input or estimate that may be absent (INFO score, MAF,
    summary statistic, or blocked variance estimate) is carried in Lifted[T]
    rather than coerced to 0.0.
    """

    _value: Union[T, MissingSentinel]
    witness: Tuple[Tuple[str, Any], ...] = ()

    @classmethod
    def observed(
        cls,
        value: T,
        witness: Optional[Mapping[str, Any]] = None,
    ) -> "Lifted[T]":
        if isinstance(value, MissingSentinel):
            raise TypeError("Use Lifted.missing(...) for MissingSentinel values.")
        if isinstance(value, (float, np.floating)) and not np.isfinite(float(value)):
            raise ValueError(f"Non-finite float {value!r} cannot be wrapped as Lifted.observed.")
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()  # type: ignore[assignment]
        w_tuple = tuple(sorted((witness or {}).items()))
        return cls(_value=value, witness=w_tuple)

    @classmethod
    def missing(
        cls,
        reason: Union[MissingReason, str],
        detail: str = "",
        witness: Optional[Mapping[str, Any]] = None,
    ) -> "Lifted[Any]":
        sentinel = MissingSentinel(reason=reason, detail=detail, witness=witness)
        w_tuple = tuple(sorted((witness or {}).items()))
        return cls(_value=sentinel, witness=w_tuple)

    @property
    def is_missing(self) -> bool:
        return isinstance(self._value, MissingSentinel)

    @property
    def is_observed(self) -> bool:
        return not self.is_missing

    @property
    def reason(self) -> Optional[MissingReason]:
        if isinstance(self._value, MissingSentinel):
            return self._value.reason
        return None

    def unwrap(self) -> T:
        if isinstance(self._value, MissingSentinel):
            raise TypeError(
                f"Cannot unwrap missing Lifted({self._value.reason.value}: {self._value.detail!r}); "
                "bot_MISS != 0.0."
            )
        return self._value

    def to_dict(self) -> Dict[str, Any]:
        if isinstance(self._value, MissingSentinel):
            return {
                "status": "MISSING",
                "sentinel": self._value.to_dict(),
                "witness": dict(self.witness),
            }
        return {
            "status": "OBSERVED",
            "value": serialize_value(self._value),
            "witness": dict(self.witness),
        }


@dataclass(frozen=True)
class AuditFlag:
    """Structured diagnostic or certificate flag attached to a Result[T] envelope."""

    code: str
    severity: str  # "INFO", "WARNING", "BLOCK"
    sheet_id: str
    message: str
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "sheet_id": self.sheet_id,
            "message": self.message,
            "metrics": serialize_value(self.metrics),
        }


@dataclass(frozen=True)
class Result(Generic[T]):
    """Pure typed return envelope for all five Enter-LDSC stages."""

    value: Union[T, Lifted[T], MissingSentinel]
    stage: str
    schema: str
    flags: Tuple[AuditFlag, ...] = ()
    certificates: Dict[str, Any] = field(default_factory=dict)
    scale: EvidenceScale = EvidenceScale.OBSERVED
    tier: EvidenceTier = EvidenceTier.H1_HERITABILITY_OR_RG
    bar_increment: int = BAR_INCREMENT

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError(
                f"Structural lock violation: Result.bar_increment must be 0, got {self.bar_increment}"
            )
        if self.tier == EvidenceTier.H3_CLINICAL_NEVER_PROMOTED:
            raise ValueError(
                "BAR_INCREMENT = 0 violation: Enter-LDSC results may never emit H3 clinical tier."
            )

    @property
    def ok(self) -> bool:
        if is_missing(self.value):
            return False
        return not any(f.severity == "BLOCK" for f in self.flags)

    def has_flag(self, code: str) -> bool:
        return any(f.code == code for f in self.flags)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "schema": self.schema,
            "ok": self.ok,
            "scale": self.scale.value,
            "tier": self.tier.value,
            "bar_increment": self.bar_increment,
            "value": serialize_value(self.value),
            "flags": [f.to_dict() for f in self.flags],
            "certificates": serialize_value(self.certificates),
        }


def serialize_value(obj: Any) -> Any:
    """Deterministically serialize dataclasses, NumPy arrays, Lifted, and MissingSentinel."""
    if isinstance(obj, (MissingSentinel, Lifted, AuditFlag, Result)):
        return obj.to_dict()
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (np.floating, np.integer)):
        val = obj.item()
        if isinstance(val, float) and not np.isfinite(val):
            raise ValueError(f"Non-finite float {val!r} forbidden in strict JSON serialization.")
        return val
    if isinstance(obj, float):
        if not np.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} forbidden in strict JSON serialization.")
        return obj
    if isinstance(obj, np.ndarray):
        return [serialize_value(x) for x in obj.tolist()]
    if is_dataclass(obj) and not isinstance(obj, type):
        return serialize_value(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): serialize_value(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [serialize_value(x) for x in obj]
    return obj
