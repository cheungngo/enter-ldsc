"""VPVNP-CAT0-Price-A: Quarantined CAT(0) cross-ancestry LD curvature diagnostic (ADR-005).

Always emits ExperimentalWarning and is statically quarantined from production gates
via Enter-Q (`enter_ldsc/governance/ast_guard.py`).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Mapping

import numpy as np

from enter_ldsc._compat import ExperimentalWarning
from enter_ldsc.types import BAR_INCREMENT


@dataclass(frozen=True)
class CAT0CurvatureResult:
    """Exploratory CAT(0) Alexandrov comparison curvature across ancestry LD score profiles."""

    n_ancestries: int
    mean_excess_contraction: float
    max_excess_contraction: float
    is_cat0_compatible: bool
    quarantined: bool = True
    bar_increment: int = BAR_INCREMENT


def cat0_ancestry_ld_curvature(
    ancestry_ld_profiles: Mapping[str, np.ndarray],
) -> CAT0CurvatureResult:
    """Compute exploratory CAT(0) parallelogram excess across >= 3 ancestry LD score vectors."""
    warnings.warn(
        "cat0_ancestry_ld_curvature is EXPERIMENTAL (quarantined per ADR-005 / VPVNP-CAT0-Price-A) "
        "and must never gate production LDSC decisions.",
        ExperimentalWarning,
        stacklevel=2,
    )
    keys = sorted(ancestry_ld_profiles.keys())
    if len(keys) < 3:
        raise ValueError("CAT(0) curvature requires at least 3 ancestry LD profiles.")

    vecs = [np.asarray(ancestry_ld_profiles[k], dtype=np.float64) for k in keys]
    excesses = []
    # Check Alexandrov midpoint inequality: d(x, m)^2 <= 0.5 d(x, y)^2 + 0.5 d(x, z)^2 - 0.25 d(y, z)^2
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            for k in range(j + 1, len(vecs)):
                x, y, z = vecs[i], vecs[j], vecs[k]
                m_yz = 0.5 * (y + z)
                lhs = float(np.sum((x - m_yz) ** 2))
                rhs = (
                    0.5 * float(np.sum((x - y) ** 2))
                    + 0.5 * float(np.sum((x - z) ** 2))
                    - 0.25 * float(np.sum((y - z) ** 2))
                )
                excesses.append(lhs - rhs)

    mean_exc = float(np.mean(excesses))
    max_exc = float(np.max(excesses))
    return CAT0CurvatureResult(
        n_ancestries=len(keys),
        mean_excess_contraction=mean_exc,
        max_excess_contraction=max_exc,
        is_cat0_compatible=bool(max_exc <= 1e-8),
    )
