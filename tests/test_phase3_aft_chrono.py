"""Phase 3 / Stage 3 tests: Dual-Ledger Chrono-AFT survival LDSC."""

from __future__ import annotations

import numpy as np

from enter_ldsc.survival.aft_chrono import AFTH2Result, AFTRGResult, fit_aft_ldsc_h2, fit_aft_ldsc_rg
from enter_ldsc.types import LedgerOrientation


def test_aft_h2_censoring_recovery_clock_drift_and_stokes_tail() -> None:
    rng = np.random.default_rng(123)
    m = 900
    ld = rng.uniform(1.0, 18.0, size=m)
    n_tot = np.full(m, 60_000.0)
    cens = 0.55
    n_eff = n_tot * (1.0 - cens)
    true_h2 = 0.24
    chi2 = rng.chisquare(df=1, size=m) * (1.0 + (n_eff * true_h2 / float(m)) * ld)

    # Synthetic ascertainment clock drift between early and late strata
    early = rng.chisquare(df=1, size=m) * (1.0 + (0.5 * n_eff * 0.45 / float(m)) * ld)
    late = rng.chisquare(df=1, size=m) * (1.0 + (0.5 * n_eff * 0.06 / float(m)) * ld)

    res = fit_aft_ldsc_h2(
        chi2=chi2,
        ld_scores=ld,
        n_total=n_tot,
        censoring_rate=cens,
        orientation=LedgerOrientation.PROSPECTIVE_HAZARD,
        distribution="weibull",
        m_total=float(m),
        n_blocks=40,
        early_strata_chi2=early,
        late_strata_chi2=late,
        early_n_eff=0.5 * n_eff,
        late_n_eff=0.5 * n_eff,
    )
    assert res.ok
    val = res.value
    assert isinstance(val, AFTH2Result)
    assert abs(val.h2_aft - true_h2) < 0.08
    assert res.has_flag("CLOCK_DRIFT_DETECTED")
    assert not res.has_flag("STOKES_TAIL_CENSORING_INSTABILITY")

    # Heavy censoring (>65%) must trigger X-Stokes-Resurgence-GS-A warning
    res_heavy = fit_aft_ldsc_h2(
        chi2=chi2,
        ld_scores=ld,
        n_total=n_tot,
        censoring_rate=0.75,
        distribution="lognormal",
        m_total=float(m),
        n_blocks=30,
    )
    assert res_heavy.has_flag("STOKES_TAIL_CENSORING_INSTABILITY")


def test_aft_dual_ledger_orientation_guard() -> None:
    rng = np.random.default_rng(77)
    m = 300
    ld = rng.uniform(1.0, 12.0, size=m)
    shared = rng.standard_normal(m) * np.sqrt(1.0 + 0.06 * ld)
    z1 = shared + rng.standard_normal(m) * 0.3
    z2 = shared + rng.standard_normal(m) * 0.3
    n_tot = np.full(m, 40_000.0)

    # Silent cross-orientation merge must be BLOCKED
    blocked = fit_aft_ldsc_rg(
        z1,
        z2,
        ld,
        n_tot,
        n_tot,
        censoring_rate_1=0.3,
        censoring_rate_2=0.3,
        orientation_1=LedgerOrientation.PROSPECTIVE_HAZARD,
        orientation_2=LedgerOrientation.RETROSPECTIVE_ASCERTAINMENT,
        allow_cross_orientation_contrast=False,
    )
    assert not blocked.ok
    assert blocked.has_flag("DUAL_LEDGER_ORIENTATION_CONFLICT")

    # Explicit dual-ledger contrast is permitted and flagged
    allowed = fit_aft_ldsc_rg(
        z1,
        z2,
        ld,
        n_tot,
        n_tot,
        censoring_rate_1=0.3,
        censoring_rate_2=0.3,
        orientation_1=LedgerOrientation.PROSPECTIVE_HAZARD,
        orientation_2=LedgerOrientation.RETROSPECTIVE_ASCERTAINMENT,
        allow_cross_orientation_contrast=True,
    )
    assert allowed.ok
    assert isinstance(allowed.value, AFTRGResult)
    assert allowed.value.cross_orientation_contrast
    assert allowed.has_flag("EXPLICIT_DUAL_LEDGER_CONTRAST")
