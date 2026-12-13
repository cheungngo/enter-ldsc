"""Core runtime invariants, witness-carrying Lifted[T] (Oai290-A), and Result[T] envelopes.

Enforces two standing structural invariants across all Enter-LDSC stages:
  1. BAR_INCREMENT = 0: Heritability, genetic correlation, or partitioning estimates
     never promote observational genetic associations into H3 clinical efficacy.
  2. bot_MISS != 0.0: Missing INFO scores, MAFs, alleles, SNP universes, or variances are
     represented by strict MissingSentinel / Lifted[T] witnesses that raise TypeError on
     numeric coercion or arithmetic.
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

    INPUT_MISSING = "INPUT_MISSING"
    MISSING_INFO_SCORE = "MISSING_INFO_SCORE"
    MISSING_MAF = "MISSING_MAF"
    MISSING_SAMPLE_SIZE = "MISSING_SAMPLE_SIZE"
    MISSING_SUMMARY_STAT = "MISSING_SUMMARY_STAT"
    MODEL_UNIVERSE_UNKNOWN = "MODEL_UNIVERSE_UNKNOWN"
    PALINDROMIC_AMBIGUOUS = "PALINDROMIC_AMBIGUOUS"
    ALLELE_AMBIGUOUS = "ALLELE_AMBIGUOUS"
    ALLELE_MISMATCH = "ALLELE_MISMATCH"
    ALLELE_SWAP_DETECTED = "ALLELE_SWAP_DETECTED"
    DUPLICATE_VARIANT = "DUPLICATE_VARIANT"
    BUILD_MISMATCH = "BUILD_MISMATCH"
    LOW_INFO_EXCLUDED = "LOW_INFO_EXCLUDED"
    LD_REFERENCE_UNAVAILABLE = "LD_REFERENCE_UNAVAILABLE"
    LD_MISMATCH_QUARANTINED = "LD_MISMATCH_QUARANTINED"
    RANK_DEFICIENT = "RANK_DEFICIENT"
    JACKKNIFE_FAILED = "JACKKNIFE_FAILED"
    INVALID_VARIANCE = "INVALID_VARIANCE"
    NONPOSITIVE_DENOMINATOR = "NONPOSITIVE_DENOMINATOR"
    SHARED_FRACTION_UNDEFINED = "SHARED_FRACTION_UNDEFINED"
    CENSORING_TAIL_UNSTABLE = "CENSORING_TAIL_UNSTABLE"
    CLOCK_COMPARISON_NOT_EVALUABLE = "CLOCK_COMPARISON_NOT_EVALUABLE"
    LEDGER_ORIENTATION_CONFLICT = "LEDGER_ORIENTATION_CONFLICT"
    SUBSPACE_RANK_COLLAPSE = "SUBSPACE_RANK_COLLAPSE"
    SCALE_CONFLATION_BLOCKED = "SCALE_CONFLATION_BLOCKED"
    DOUBLE_LIABILITY_TRANSFORM_BLOCKED = "DOUBLE_LIABILITY_TRANSFORM_BLOCKED"
    SCALE_UNVERIFIED = "SCALE_UNVERIFIED"
    INSUFFICIENT_SNPS = "INSUFFICIENT_SNPS"
    DEGENERATE_VARIANCE = "DEGENERATE_VARIANCE"
    BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"
    EXPERIMENTAL_QUARANTINED = "EXPERIMENTAL_QUARANTINED"
    EXPERIMENTAL_ONLY = "EXPERIMENTAL_ONLY"
    NOT_EVALUATED = "NOT_EVALUATED"
    INVALID_INPUT = "INVALID_INPUT"


class EvidenceScale(str, Enum):
    """Strict scale-conformal typing (Oai282-A)."""

    OBSERVED = "OBSERVED"
    LIABILITY = "LIABILITY"
    Z_SCORE = "Z_SCORE"
    UNKNOWN = "UNKNOWN"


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


class UncertaintyStatus(str, Enum):
    """Explicit uncertainty validity state (replaces silent SE variance floors)."""

    ESTIMATED = "estimated"
    FIXED_PARAMETER = "fixed_parameter"
    DEGENERATE = "degenerate"
    INSUFFICIENT_BLOCKS = "insufficient_blocks"
    NUMERICALLY_INVALID = "numerically_invalid"
    NOT_EVALUATED = "not_evaluated"


class EstimateStatus(str, Enum):
    """Explicit scientific point-estimate status."""

    NOT_RUN = "not_run"
    INVALID = "invalid"
    ESTIMATED = "estimated"
    ESTIMATED_UNSTABLE = "estimated_unstable"
    NOT_IDENTIFIABLE = "not_identifiable"


class ValidationStatus(str, Enum):
    """Explicit method validation tier."""

    UNVALIDATED = "unvalidated"
    INTERNAL_TESTED = "internal_tested"
    SIMULATION_CALIBRATED = "simulation_calibrated"
    REFERENCE_VERIFIED = "reference_verified"
    EXTERNALLY_REPLICATED = "externally_replicated"


class InterpretationScope(str, Enum):
    """Explicit scientific interpretation boundary."""

    DESCRIPTIVE = "descriptive"
    GENOME_WIDE_ASSOCIATION = "genome_wide_association"
    GENETIC_COVARIANCE = "genetic_covariance"
    CONDITIONAL_ENRICHMENT = "conditional_enrichment"
    MODEL_BASED_PARTITION = "model_based_partition"
    EXPERIMENTAL_DIAGNOSTIC = "experimental_diagnostic"


class RegressionMode(str, Enum):
    """Explicit separation between reference LDSC modes and Enter extensions."""

    CLASSICAL_LDSC = "classical_ldsc"
    CBIIT_COMPATIBLE = "cbiit_compatible"
    ENTER_INFO_WEIGHTED = "enter_info_weighted"
    ENTER_SEGMENTED = "enter_segmented"
    ENTER_ROBUST = "enter_robust"
    EXPERIMENTAL = "experimental"


class RGUncertaintyMethod(str, Enum):
    """Genetic correlation uncertainty estimator selection."""

    RATIO_JACKKNIFE = "ratio_jackknife"
    FULL_COVARIANCE_DELTA = "full_covariance_delta"
    MARGINAL_DELTA_EXPLORATORY = "marginal_delta_exploratory"


class SketchValidationStatus(str, Enum):
    """Random-projection validation status (separates finiteness from verified accuracy)."""

    NOT_EVALUATED = "not_evaluated"
    FINITE = "finite"
    EMPIRICALLY_CHECKED = "empirically_checked"
    ERROR_WITHIN_TOLERANCE = "error_within_tolerance"
    THEOREM_ASSUMPTIONS_VERIFIED = "theorem_assumptions_verified"
    FAILED = "failed"


class FrameAuditScope(str, Enum):
    """Scope of LD-frame perturbation comparison."""

    EXACT_SMALL_MATRIX = "exact_small_matrix"
    PREDECLARED_SUBSET = "predeclared_subset"
    STRATIFIED_SUBSET = "stratified_subset"
    BLOCKWISE = "blockwise"
    MATRIX_FREE_APPROXIMATION = "matrix_free_approximation"


class LDComputationMode(str, Enum):
    """LD score computation engine selection."""

    EXACT_DENSE_REFERENCE = "exact_dense_reference"
    EXACT_WINDOWED = "exact_windowed"
    RANDOM_PROJECTION = "random_projection"
    APPROXIMATE_EXPERIMENTAL = "approximate_experimental"


class PartitionConstraint(str, Enum):
    """Explicit parameter vs variance constraints in annotation partitioning."""

    UNCONSTRAINED = "unconstrained"
    NONNEGATIVE_COMPONENTS = "nonnegative_components"
    NONNEGATIVE_PREDICTED_VARIANCE = "nonnegative_predicted_variance"
    DISJOINT_VARIANCE_PARTITION = "disjoint_variance_partition"


class AlignmentStatus(str, Enum):
    """Explicit allele alignment status for signed variant matching."""

    EXACT = "exact"
    SWAPPED = "swapped"
    COMPLEMENT = "complement"
    COMPLEMENT_SWAPPED = "complement_swapped"
    PALINDROMIC_AMBIGUOUS = "palindromic_ambiguous"
    ALLELE_MISMATCH = "allele_mismatch"
    BUILD_MISMATCH = "build_mismatch"
    DUPLICATE_VARIANT = "duplicate_variant"
    REFERENCE_MISSING = "reference_missing"
    NOT_EVALUATED = "not_evaluated"


class ReplayLevel(str, Enum):
    """Explicit replay verification level."""

    ROOT_IDENTICAL = "ROOT_IDENTICAL"
    LEAVES_IDENTICAL = "LEAVES_IDENTICAL"
    CANONICAL_JSON_IDENTICAL = "CANONICAL_JSON_IDENTICAL"
    BUNDLE_IDENTICAL = "BUNDLE_IDENTICAL"
    NUMERICALLY_EQUIVALENT = "NUMERICALLY_EQUIVALENT"
    SCIENTIFICALLY_EQUIVALENT = "SCIENTIFICALLY_EQUIVALENT"
    DECISION_EQUIVALENT = "DECISION_EQUIVALENT"
    DIVERGENT = "DIVERGENT"


@dataclass(frozen=True)
class ScaleMetadata:
    """Complete observed-to-liability scale provenance record."""

    input_scale: EvidenceScale
    output_scale: EvidenceScale
    transformation_name: Optional[str] = None
    population_prevalence: Optional[float] = None
    sample_prevalence: Optional[float] = None
    transformation_factor: Optional[float] = None
    prevalence_source: Optional[str] = None
    uncertainty_propagated: bool = False
    verified: bool = False


@dataclass(frozen=True)
class VariantUniverse:
    """Explicit separation between reference, LD-score, and regression SNP universes."""

    n_reference_variants: int
    n_ld_score_variants: int
    n_regression_variants: int
    n_harmonized_variants: int
    n_weight_variants: int
    m_model: Optional[float]
    m_source: str
    universe_hash: str


@dataclass(frozen=True)
class EvidenceAssessment:
    """Multi-axis scientific evidence record decoupling validity from interpretation."""

    estimate_status: EstimateStatus
    uncertainty_status: UncertaintyStatus
    reference_validation: ValidationStatus
    interpretation_scope: InterpretationScope
    mechanistic_claim_established: bool = False
    clinical_claim_established: bool = False
    bar_increment: int = BAR_INCREMENT

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError("BAR_INCREMENT must remain 0 in EvidenceAssessment.")
        if self.clinical_claim_established:
            raise ValueError("BAR_INCREMENT = 0: clinical_claim_established must remain False.")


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
    """Oai290-A witness-carrying value wrapper enforcing bot_MISS != 0.0."""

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
    """Pure typed return envelope for all Enter-LDSC stages."""

    value: Union[T, Lifted[T], MissingSentinel]
    stage: str
    schema: str
    flags: Tuple[AuditFlag, ...] = ()
    certificates: Dict[str, Any] = field(default_factory=dict)
    scale: EvidenceScale = EvidenceScale.OBSERVED
    tier: EvidenceTier = EvidenceTier.H1_HERITABILITY_OR_RG
    bar_increment: int = BAR_INCREMENT
    evidence: Optional[EvidenceAssessment] = None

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
        out: Dict[str, Any] = {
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
        if self.evidence is not None:
            out["evidence"] = serialize_value(self.evidence)
        return out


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
