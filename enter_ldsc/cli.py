"""Command-line interface (`enter-ldsc`) for the Enter-LDSC audited genomic engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from enter_ldsc import ENTER_CORE_VERSION, ENTER_CORE_WIRED, __version__
from enter_ldsc.governance.ast_guard import lint_directory
from enter_ldsc.governance.negative_controls import run_vpvnp_bridge0_suite
from enter_ldsc.governance.sheet_registry import SHEET_CLUSTERS, audit_sheet_registry
from enter_ldsc.io.cbiit_compat import read_ldscores, read_plink_bed, read_sumstats
from enter_ldsc.ld.summit_rp import compute_summit_rp_ld_scores
from enter_ldsc.pipeline import run_synthetic_five_stage_pipeline
from enter_ldsc.regress.segmented_ims import (
    fit_ldsc_pp_segmented,
    ldsc_h2_baseline,
    ldsc_rg_baseline,
)
from enter_ldsc.survival.aft_chrono import fit_aft_ldsc_h2
from enter_ldsc.types import BAR_INCREMENT, LedgerOrientation, serialize_value


def _align_sumstats_and_ld(sumstats_path: str, ld_path: str, m_path: Optional[str] = None):
    ss = read_sumstats(sumstats_path)
    ld = read_ldscores(ld_path, m_path=m_path)
    ld_map = {snp: idx for idx, snp in enumerate(ld.snp)}

    z_vals: List[float] = []
    n_vals: List[float] = []
    ld_vals: List[float] = []
    info_lifted = []
    for i, snp in enumerate(ss.snp):
        if snp not in ld_map:
            continue
        if ss.z[i].is_missing or ss.n[i].is_missing:
            continue
        z_vals.append(ss.z[i].unwrap())
        n_vals.append(ss.n[i].unwrap())
        ld_vals.append(float(ld.scores[ld_map[snp], 0]))
        info_lifted.append(ss.info[i])

    m_total = float(ld.m_total[0]) if ld.m_total is not None else float(len(ld_vals))
    return (
        np.array(z_vals, dtype=np.float64),
        np.array(n_vals, dtype=np.float64),
        np.array(ld_vals, dtype=np.float64),
        info_lifted,
        m_total,
    )


def _cmd_h2(args: argparse.Namespace) -> int:
    z, n_vec, ld, info_lifted, m_tot = _align_sumstats_and_ld(args.sumstats, args.ld, args.m_file)
    if args.mode == "segmented":
        res = fit_ldsc_pp_segmented(
            chi2=z * z,
            ld_scores=ld,
            n_sample=n_vec,
            info_scores=info_lifted,
            m_total=m_tot,
            n_segments=args.segments,
        )
    else:
        res = ldsc_h2_baseline(chi2=z * z, ld_scores=ld, n_sample=n_vec, m_total=m_tot)
    print(json.dumps(serialize_value(res.to_dict()), indent=2))
    return 0 if res.ok else 1


def _cmd_rg(args: argparse.Namespace) -> int:
    ss1 = read_sumstats(args.sumstats1)
    ss2 = read_sumstats(args.sumstats2)
    ld = read_ldscores(args.ld, m_path=args.m_file)
    m2 = {s: i for i, s in enumerate(ss2.snp)}
    mld = {s: i for i, s in enumerate(ld.snp)}

    z1_l, z2_l, n1_l, n2_l, ld_l = [], [], [], [], []
    for i, snp in enumerate(ss1.snp):
        if snp not in m2 or snp not in mld:
            continue
        j = m2[snp]
        if ss1.z[i].is_missing or ss1.n[i].is_missing or ss2.z[j].is_missing or ss2.n[j].is_missing:
            continue
        z1_l.append(ss1.z[i].unwrap())
        z2_l.append(ss2.z[j].unwrap())
        n1_l.append(ss1.n[i].unwrap())
        n2_l.append(ss2.n[j].unwrap())
        ld_l.append(float(ld.scores[mld[snp], 0]))

    m_tot = float(ld.m_total[0]) if ld.m_total is not None else float(len(ld_l))
    res = ldsc_rg_baseline(
        np.array(z1_l), np.array(z2_l), np.array(ld_l), np.array(n1_l), np.array(n2_l), m_total=m_tot
    )
    print(json.dumps(serialize_value(res.to_dict()), indent=2))
    return 0 if res.ok else 1


def _cmd_summit_ld(args: argparse.Namespace) -> int:
    plink = read_plink_bed(args.bfile)
    res = compute_summit_rp_ld_scores(
        genotypes=plink.genotypes,
        n_pcs=args.pcs,
        n_probes=args.probes,
        probe_family=args.probe_family,
        seed=args.seed,
    )
    summary = {
        "stage": res.stage,
        "ok": res.ok,
        "n_snps": len(plink.snp),
        "n_samples": len(plink.sample_ids),
        "certificates": serialize_value(res.certificates),
        "flags": [f.to_dict() for f in res.flags],
    }
    print(json.dumps(summary, indent=2))
    return 0 if res.ok else 1


def _cmd_aft(args: argparse.Namespace) -> int:
    z, n_vec, ld, _, m_tot = _align_sumstats_and_ld(args.sumstats, args.ld, args.m_file)
    orient = (
        LedgerOrientation.PROSPECTIVE_HAZARD
        if args.orientation == "prospective"
        else LedgerOrientation.RETROSPECTIVE_ASCERTAINMENT
    )
    res = fit_aft_ldsc_h2(
        chi2=z * z,
        ld_scores=ld,
        n_total=n_vec,
        censoring_rate=args.censoring_rate,
        orientation=orient,
        distribution=args.distribution,
        m_total=m_tot,
    )
    print(json.dumps(serialize_value(res.to_dict()), indent=2))
    return 0 if res.ok else 1


def _cmd_lint(args: argparse.Namespace) -> int:
    violations = lint_directory(args.target)
    if violations:
        for v in violations:
            print(f"{v.file_path}:{v.line} [{v.rule}] {v.message}", file=sys.stderr)
        print(f"FAILED: {len(violations)} AST governance violation(s) found.", file=sys.stderr)
        return 1
    print(f"PASSED: 0 AST violations under {args.target} (BAR_INCREMENT={BAR_INCREMENT}, bot_MISS!=0.0).")
    return 0


def _cmd_verify_controls(args: argparse.Namespace) -> int:
    report = run_vpvnp_bridge0_suite(seed=args.seed)
    for case in report.cases:
        status = "PASS" if case.passed else "FAIL"
        print(f"[{status}] {case.name} ({case.sheet_id}): {case.detail}")
    print(f"VPVNP-Bridge-0 summary: {report.n_passed}/{report.n_total} passed.")
    return 0 if report.passed else 1


def _cmd_audit_sheets(args: argparse.Namespace) -> int:
    summary = audit_sheet_registry()
    if args.json:
        print(json.dumps({"summary": summary, "clusters": [serialize_value(c) for c in SHEET_CLUSTERS]}, indent=2))
    else:
        print(
            f"Enter-LDSC Sheet Registry: {summary['total_accounted']}/{summary['expected_total']} "
            f"(active={summary['active_mapped_records']}, quarantined={summary['quarantined_records']}, "
            f"browse={summary['browse_registered_sheets']}, openai={summary['openai_catalog_manuscripts']}/"
            f"{summary['openai_catalog_families']} families, problems={summary['problems_cards']})"
        )
        for c in SHEET_CLUSTERS:
            print(f"  - {c.cluster_id:8s} | {c.record_count:4d} | {c.disposition.value:14s} | {c.title}")
    if args.strict and not summary["exhaustive_match"]:
        return 1
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    out = run_synthetic_five_stage_pipeline(
        run_id=args.run_id,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "version": __version__,
                "enter_core_wired": ENTER_CORE_WIRED,
                "enter_core_version": ENTER_CORE_VERSION,
                "run_id": out.run_id,
                "merkle_root": out.merkle_root,
                "oai280c_passed": out.oai280c_report.passed,
                "n_entries": out.oai280c_report.n_entries_checked,
                "bar_increment": out.bar_increment,
                "ledger_path": str(out.ledger_path) if out.ledger_path else None,
            },
            indent=2,
        )
    )
    return 0 if out.oai280c_report.passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="enter-ldsc",
        description="Enter-LDSC: Audited Python 3 Genomic LD Score Regression Engine (BAR_INCREMENT=0).",
    )
    parser.add_argument("--version", action="version", version=f"enter-ldsc {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_h2 = sub.add_parser("h2", help="Estimate univariate heritability (CBIIT baseline or LDSC++ IMS-segmented).")
    p_h2.add_argument("--sumstats", required=True)
    p_h2.add_argument("--ld", required=True)
    p_h2.add_argument("--m-file", default=None)
    p_h2.add_argument("--mode", choices=("baseline", "segmented"), default="segmented")
    p_h2.add_argument("--segments", type=int, default=8)
    p_h2.set_defaults(func=_cmd_h2)

    p_rg = sub.add_parser("rg", help="Estimate bivariate genetic covariance and genetic correlation.")
    p_rg.add_argument("--sumstats1", required=True)
    p_rg.add_argument("--sumstats2", required=True)
    p_rg.add_argument("--ld", required=True)
    p_rg.add_argument("--m-file", default=None)
    p_rg.set_defaults(func=_cmd_rg)

    p_sum = sub.add_parser("summit-ld", help="Stage 1: SUMMIT+ random-projection LD scores from PLINK1 .bed.")
    p_sum.add_argument("--bfile", required=True, help="PLINK1 prefix (.bed/.bim/.fam)")
    p_sum.add_argument("--pcs", type=int, default=5)
    p_sum.add_argument("--probes", type=int, default=128)
    p_sum.add_argument("--probe-family", choices=("rademacher", "sylvester_hadamard"), default="sylvester_hadamard")
    p_sum.add_argument("--seed", type=int, default=42)
    p_sum.set_defaults(func=_cmd_summit_ld)

    p_aft = sub.add_parser("aft", help="Stage 3: Dual-Ledger Chrono-AFT survival LDSC.")
    p_aft.add_argument("--sumstats", required=True)
    p_aft.add_argument("--ld", required=True)
    p_aft.add_argument("--m-file", default=None)
    p_aft.add_argument("--censoring-rate", type=float, required=True)
    p_aft.add_argument("--orientation", choices=("prospective", "retrospective"), default="prospective")
    p_aft.add_argument("--distribution", choices=("weibull", "lognormal"), default="weibull")
    p_aft.set_defaults(func=_cmd_aft)

    p_lint = sub.add_parser("lint", help="Run AST zero-imputation, BAR_INCREMENT=0, and Enter-Q quarantine linter.")
    p_lint.add_argument("target", nargs="?", default="enter_ldsc")
    p_lint.set_defaults(func=_cmd_lint)

    p_vc = sub.add_parser("verify-controls", help="Run VPVNP-Bridge-0 mandatory negative-control CI gate.")
    p_vc.add_argument("--seed", type=int, default=2026)
    p_vc.set_defaults(func=_cmd_verify_controls)

    p_sh = sub.add_parser("audit-sheets", help="Verify exhaustive 1,518-sheet and 372-OpenAI-family registry.")
    p_sh.add_argument("--strict", action="store_true")
    p_sh.add_argument("--json", action="store_true")
    p_sh.set_defaults(func=_cmd_audit_sheets)

    p_demo = sub.add_parser("demo", help="Run deterministic synthetic 5-stage Enter-LDSC pipeline.")
    p_demo.add_argument("--run-id", default="enter-ldsc-demo")
    p_demo.add_argument("--seed", type=int, default=2026)
    p_demo.add_argument("--output-dir", default=None)
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
