"""Phase 5 tests: AST guard, 1,518-sheet registry, VPVNP-Bridge-0, Merkle ledger replay, CAT(0), and CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from enter_ldsc import ExperimentalWarning
from enter_ldsc.cli import main as cli_main
from enter_ldsc.experimental.cat0_curvature import cat0_ancestry_ld_curvature
from enter_ldsc.governance.ast_guard import lint_directory, lint_file
from enter_ldsc.governance.ledger import verify_bar_increment_gate
from enter_ldsc.governance.negative_controls import border_audit_variance_floor, run_vpvnp_bridge0_suite
from enter_ldsc.governance.sheet_registry import TOTAL_SURVEYED_SHEETS, audit_sheet_registry
from enter_ldsc.pipeline import run_synthetic_five_stage_pipeline


def test_ast_guard_clean_on_package_and_catches_violations(tmp_path: Path) -> None:
    repo_pkg = Path(__file__).resolve().parent.parent / "enter_ldsc"
    violations = lint_directory(repo_pkg)
    assert violations == [], f"Unexpected AST violations: {violations}"

    bad_file = tmp_path / "bad_code.py"
    bad_file.write_text(
        "from enter_ldsc.experimental import cat0_ancestry_ld_curvature\n"
        "BAR_INCREMENT = 1\n"
        "def f(df, d):\n"
        "    x = df.fillna(0)\n"
        "    y = d.get('a', 0.0)\n"
        "    return x, y\n",
        encoding="utf-8",
    )
    found = lint_file(bad_file)
    rules = {v.rule for v in found}
    assert "ENTER_Q_QUARANTINE" in rules
    assert "BAR_INCREMENT_LOCK" in rules
    assert "ZERO_IMPUTATION" in rules


def test_exhaustive_1518_sheet_registry() -> None:
    audit = audit_sheet_registry()
    assert audit["exhaustive_match"] is True
    assert audit["total_accounted"] == TOTAL_SURVEYED_SHEETS == 1518
    assert audit["browse_registered_sheets"] == 649
    assert audit["openai_catalog_manuscripts"] == 719
    assert audit["openai_catalog_families"] == 372
    assert audit["problems_cards"] == 17


def test_vpvnp_bridge0_and_border_audit() -> None:
    report = run_vpvnp_bridge0_suite(seed=2026)
    assert report.passed, f"Failed cases: {[c for c in report.cases if not c.passed]}"
    assert report.n_passed == report.n_total == 9

    border_ok = border_audit_variance_floor(np.array([0.01, 0.02, 0.015]))
    border_bad = border_audit_variance_floor(np.array([0.01, 1e-9]))
    assert border_ok["passed"] is True
    assert border_bad["passed"] is False


def test_deterministic_byte_identical_merkle_replay_and_tamper_detection(tmp_path: Path) -> None:
    out1 = run_synthetic_five_stage_pipeline(run_id="replay-test", n_samples=120, n_snps=80, seed=42, output_dir=tmp_path / "r1")
    out2 = run_synthetic_five_stage_pipeline(run_id="replay-test", n_samples=120, n_snps=80, seed=42, output_dir=tmp_path / "r2")
    assert out1.merkle_root == out2.merkle_root
    assert out1.oai280c_report.passed
    assert (tmp_path / "r1" / "ledger.json").read_bytes() == (tmp_path / "r2" / "ledger.json").read_bytes()

    # Tamper with BAR_INCREMENT -> Oai280-C verifier must reject
    tampered = dict(out1.ledger_dict)
    tampered["bar_increment"] = 1
    rep = verify_bar_increment_gate(tampered)
    assert not rep.passed


def test_quarantined_cat0_emits_experimental_warning() -> None:
    profiles = {
        "EUR": np.array([1.0, 2.0, 3.0]),
        "AFR": np.array([1.5, 1.8, 2.2]),
        "SAS": np.array([1.2, 2.1, 2.7]),
    }
    with pytest.warns(ExperimentalWarning):
        res = cat0_ancestry_ld_curvature(profiles)
    assert res.quarantined is True
    assert res.bar_increment == 0


def test_cli_subcommands_end_to_end(tmp_path: Path) -> None:
    repo_pkg = str(Path(__file__).resolve().parent.parent / "enter_ldsc")
    assert cli_main(["lint", repo_pkg]) == 0
    assert cli_main(["audit-sheets", "--strict"]) == 0
    assert cli_main(["verify-controls"]) == 0
    assert cli_main(["demo", "--output-dir", str(tmp_path / "cli_demo")]) == 0
    assert (tmp_path / "cli_demo" / "ledger.json").exists()
