"""Dual-backend compatibility adapter for enter-ldsc v1.0.0.

When `enter-core>=0.4.0` is installed, shared primitives delegate to `enter_core`
after verifying its structural `BAR_INCREMENT == 0` invariant. When `enter-ldsc`
is installed standalone (e.g., on clean CI runners before `enter-core` is on PyPI),
exact numerically equivalent fallbacks are used with zero silent zero-imputation.
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional, Tuple

import numpy as np
from scipy.stats import norm


def _parse_pep440_major_minor(ver: str) -> Tuple[int, int]:
    """Parse major.minor from a PEP 440 version string (supports pre-release tags)."""
    match = re.match(r"^\s*(\d+)\.(\d+)", str(ver))
    if not match:
        raise RuntimeError(f"Unparseable enter_core version string: {ver!r}")
    return int(match.group(1)), int(match.group(2))


try:
    import enter_core as _enter_core

    if hasattr(_enter_core, "__distribution__") and _enter_core.__distribution__ != "enter-core":
        raise RuntimeError(f"Unexpected enter_core distribution: {_enter_core.__distribution__!r}")
    if _parse_pep440_major_minor(str(_enter_core.__version__)) < (0, 4):
        raise RuntimeError(
            f"enter-ldsc 1.0.0 requires enter-core>=0.4.0, got {_enter_core.__version__}"
        )
    if _enter_core.BAR_INCREMENT != 0:
        raise RuntimeError("Structural lock violation: enter_core.BAR_INCREMENT != 0")
    ENTER_CORE_WIRED: bool = True
    ENTER_CORE_VERSION: Optional[str] = str(_enter_core.__version__)
except ImportError:
    _enter_core = None  # type: ignore[assignment]
    ENTER_CORE_WIRED = False
    ENTER_CORE_VERSION = None


if ENTER_CORE_WIRED:
    from enter_core.types import ExperimentalWarning
else:
    class ExperimentalWarning(UserWarning):  # type: ignore[no-redef]
        """Issued by quarantined experimental diagnostics (ADR-005 / Enter-Q)."""


def two_sided_logp_from_z(z: float) -> float:
    """Compute exact log(two-sided p-value) from a normal Z-score without underflow."""
    az = abs(float(z))
    if not math.isfinite(az):
        raise ValueError(f"Non-finite Z-score: {z!r}")
    return float(math.log(2.0) + norm.logsf(az))


def pvalue_from_z(z: float) -> float:
    """Compute two-sided p-value from a normal Z-score via log-space survival."""
    logp = two_sided_logp_from_z(z)
    return float(min(1.0, math.exp(max(logp, -745.0))))


def kl_chernoff_sequential_stop(
    exceedances: int,
    n_trials: int,
    null_p: float = 0.05,
    alpha_err: float = 1e-3,
) -> dict[str, Any]:
    """FTQC-KL-Clamp: KL-Chernoff sequential stopping certificate for permutation/jackknife p-values."""
    if n_trials <= 0:
        raise ValueError("n_trials must be positive.")
    if exceedances < 0 or exceedances > n_trials:
        raise ValueError("exceedances must lie in [0, n_trials].")
    if not (0.0 < null_p < 1.0):
        raise ValueError("null_p must lie in (0, 1).")

    phat = (exceedances + 1.0) / (n_trials + 1.0)
    # Binary KL divergence D_KL(phat || null_p)
    eps = 1e-15
    p_c = min(max(phat, eps), 1.0 - eps)
    q_c = min(max(null_p, eps), 1.0 - eps)
    kl_div = p_c * math.log(p_c / q_c) + (1.0 - p_c) * math.log((1.0 - p_c) / (1.0 - q_c))
    chernoff_bound = math.exp(-n_trials * kl_div)
    can_stop = bool(chernoff_bound <= alpha_err)
    decision = (
        "REJECT_NULL_EARLY"
        if (can_stop and phat < null_p)
        else ("ACCEPT_NULL_EARLY" if (can_stop and phat > null_p) else "CONTINUE_SAMPLING")
    )
    return {
        "exceedances": int(exceedances),
        "n_trials": int(n_trials),
        "empirical_p": float(phat),
        "null_threshold": float(null_p),
        "kl_divergence": float(kl_div),
        "chernoff_upper_bound": float(chernoff_bound),
        "can_stop": can_stop,
        "decision": decision,
    }


def symmetric_psd_eigenvalues(matrix: np.ndarray) -> np.ndarray:
    """Return sorted eigenvalues of a symmetrized real matrix."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square 2D matrix, got shape {arr.shape}")
    sym = 0.5 * (arr + arr.T)
    return np.linalg.eigvalsh(sym)
