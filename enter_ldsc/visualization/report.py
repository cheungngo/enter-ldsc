"""Static self-contained HTML diagnostic report generator (Panels A-H) for enter-ldsc v2.0.0."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from enter_ldsc.types import BAR_INCREMENT, EPISTEMIC_LOCK_STATEMENT


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _fmt_num(val: Any, digits: int = 4) -> str:
    if isinstance(val, dict) and "__lifted__" in val:
        if val.get("status") == "OBSERVED":
            return _fmt_num(val.get("value"), digits=digits)
        return f"MISSING ({val.get('reason', 'UNSPECIFIED')})"
    if isinstance(val, float):
        return f"{val:.{digits}g}"
    return str(val)


def generate_html_report(
    ledger_dict: Mapping[str, Any],
    output_path: Optional[Union[str, Path]] = None,
    title: str = "Enter-LDSC v2.0.0 Audited Diagnostic Report",
) -> str:
    """Render a self-contained static HTML diagnostic report with Panels A-H from a Merkle ledger."""
    run_id = ledger_dict.get("run_id", "unknown")
    merkle_root = ledger_dict.get("merkle_root", "N/A")
    entries = list(ledger_dict.get("entries", []))
    by_stage: Dict[str, Dict[str, Any]] = {}
    all_flags: List[Dict[str, Any]] = []

    for e in entries:
        stage = str(e.get("stage", ""))
        payload = e.get("payload", {})
        by_stage[stage] = payload
        for fl in payload.get("flags", []):
            fl_copy = dict(fl)
            fl_copy["step_id"] = e.get("step_id", "")
            all_flags.append(fl_copy)

    # Panel A: Executive Summary
    panel_a = f"""
    <section class="panel" id="panel-a">
      <h2>Panel A — Executive Summary &amp; Epistemic Locks</h2>
      <div class="kpi-grid">
        <div class="kpi"><span class="label">Run ID</span><span class="val">{_esc(run_id)}</span></div>
        <div class="kpi"><span class="label">BAR_INCREMENT</span><span class="val">{BAR_INCREMENT}</span></div>
        <div class="kpi"><span class="label">Stages Recorded</span><span class="val">{len(entries)}</span></div>
        <div class="kpi"><span class="label">Audit Flags</span><span class="val">{len(all_flags)}</span></div>
      </div>
      <p class="lock-note">{_esc(EPISTEMIC_LOCK_STATEMENT)}</p>
      <p class="mono"><strong>Merkle Root:</strong> {_esc(merkle_root)}</p>
    </section>
    """

    # Panel B: Stage 1 SUMMIT+
    s1 = by_stage.get("stage1_summit_rp_ld", {})
    s1_certs = s1.get("certificates", {})
    paving = s1_certs.get("oai300_paving", {}) or {}
    val_rep = paving.get("validation_report") or {}
    panel_b = f"""
    <section class="panel" id="panel-b">
      <h2>Panel B — Stage 1: SUMMIT+ Random-Projection LD &amp; Paving Validation</h2>
      <table>
        <tr><th>Metric</th><th>Value</th></tr>
        <tr><td>Probe Family (Resolved)</td><td>{_esc(paving.get('probe_family_resolved', 'N/A'))}</td></tr>
        <tr><td>Probes / Replicates</td><td>{_esc(paving.get('n_probes', 'N/A'))} / {_esc(paving.get('n_replicates', 'N/A'))}</td></tr>
        <tr><td>Validation Status</td><td>{_esc(paving.get('validation_status', 'N/A'))}</td></tr>
        <tr><td>Empirical Relative RMSE</td><td>{_esc(_fmt_num(val_rep.get('relative_rmse', 'N/A')))}</td></tr>
        <tr><td>Empirical Mean Bias</td><td>{_esc(_fmt_num(val_rep.get('mean_bias', 'N/A')))}</td></tr>
        <tr><td>Paving Certified</td><td>{_esc(paving.get('certified', 'N/A'))}</td></tr>
      </table>
    </section>
    """

    # Panel C: Stage 2 Regression
    s2 = by_stage.get("stage2_ldsc_pp_segmented") or by_stage.get("stage2_ldsc_h2_baseline") or {}
    s2_val = s2.get("value", {}) if isinstance(s2.get("value"), dict) else {}
    panel_c = f"""
    <section class="panel" id="panel-c">
      <h2>Panel C — Stage 2: Heritability Regression &amp; Intercept Diagnostics</h2>
      <table>
        <tr><th>Metric</th><th>Value</th></tr>
        <tr><td>Schema</td><td>{_esc(s2.get('schema', 'N/A'))}</td></tr>
        <tr><td>h2 (Global / Pooled)</td><td>{_esc(_fmt_num(s2_val.get('h2_global', s2_val.get('h2', 'N/A'))))}</td></tr>
        <tr><td>h2 SE</td><td>{_esc(_fmt_num(s2_val.get('h2_global_se', s2_val.get('h2_se', 'N/A'))))}</td></tr>
        <tr><td>Intercept</td><td>{_esc(_fmt_num(s2_val.get('intercept_global', s2_val.get('intercept', 'N/A'))))}</td></tr>
        <tr><td>SNPs Used</td><td>{_esc(s2_val.get('n_snps_used', 'N/A'))}</td></tr>
      </table>
    </section>
    """

    # Panel D: Stage 3 AFT-LDSC+
    s3 = by_stage.get("stage3_aft_chrono_h2", {})
    s3_val = s3.get("value", {}) if isinstance(s3.get("value"), dict) else {}
    snap = s3_val.get("snapshot", {}) if isinstance(s3_val.get("snapshot"), dict) else {}
    panel_d = f"""
    <section class="panel" id="panel-d">
      <h2>Panel D — Stage 3: Dual-Ledger Chrono-AFT Survival LDSC</h2>
      <table>
        <tr><th>Metric</th><th>Value</th></tr>
        <tr><td>Orientation</td><td>{_esc(s3_val.get('orientation', 'N/A'))}</td></tr>
        <tr><td>Distribution / Censoring Rate</td><td>{_esc(snap.get('distribution', 'N/A'))} / {_esc(_fmt_num(snap.get('censoring_rate', 'N/A')))}</td></tr>
        <tr><td>h2_aft (SE)</td><td>{_esc(_fmt_num(s3_val.get('h2_aft', 'N/A')))} ({_esc(_fmt_num(s3_val.get('h2_aft_se', 'N/A')))})</td></tr>
        <tr><td>Censoring Factor Validation</td><td>{_esc(snap.get('censoring_factor_validation', 'N/A'))}</td></tr>
      </table>
    </section>
    """

    # Panel E: Stage 4 LDSPEC+
    s4 = by_stage.get("stage4_ldspec_pair_ldsc", {})
    s4_val = s4.get("value", {}) if isinstance(s4.get("value"), dict) else {}
    cancel = s4_val.get("sign_cancellation", {}) if isinstance(s4_val.get("sign_cancellation"), dict) else {}
    panel_e = f"""
    <section class="panel" id="panel-e">
      <h2>Panel E — Stage 4: LDSPEC+ Sign-Cancellation &amp; Block-Split Audit</h2>
      <table>
        <tr><th>Metric</th><th>Value</th></tr>
        <tr><td>Sign-Cancellation Classification</td><td>{_esc(cancel.get('classification', 'N/A'))}</td></tr>
        <tr><td>RSCI / Cochran's Q (p)</td><td>{_esc(_fmt_num(cancel.get('rsci', 'N/A')))} / {_esc(_fmt_num(cancel.get('cochran_q', 'N/A')))} (p={_esc(_fmt_num(cancel.get('cochran_q_pvalue', 'N/A')))})</td></tr>
        <tr><td>Stabilizing Selection Detected</td><td>{_esc(s4_val.get('stabilizing_selection_detected', 'N/A'))}</td></tr>
      </table>
    </section>
    """

    # Panel F: Stage 5 PHBC & J-PEP
    s5p = by_stage.get("stage5_phbc", {})
    s5p_val = s5p.get("value", {}) if isinstance(s5p.get("value"), dict) else {}
    s5j = by_stage.get("stage5_jpep", {})
    s5j_val = s5j.get("value", {}) if isinstance(s5j.get("value"), dict) else {}
    panel_f = f"""
    <section class="panel" id="panel-f">
      <h2>Panel F — Stage 5: PHBC Pleiotropy &amp; J-PEP Epigenomic Partitioning</h2>
      <table>
        <tr><th>Metric</th><th>Value</th></tr>
        <tr><td>PHBC Target Liability h2</td><td>{_esc(_fmt_num(s5p_val.get('h2_target_liability', 'N/A')))}</td></tr>
        <tr><td>PHBC Unconstrained / Cone Shared h2</td><td>{_esc(_fmt_num(s5p_val.get('h2_shared_unconstrained', 'N/A')))} / {_esc(_fmt_num(s5p_val.get('h2_shared_pleiotropic', 'N/A')))}</td></tr>
        <tr><td>PHBC Shared Fraction</td><td>{_esc(_fmt_num(s5p_val.get('shared_fraction', 'N/A')))}</td></tr>
        <tr><td>J-PEP Total Partitioned h2</td><td>{_esc(_fmt_num(s5j_val.get('total_partitioned_h2', 'N/A')))}</td></tr>
        <tr><td>J-PEP Retained Annotations</td><td>{_esc(', '.join(s5j_val.get('retained_annotations', [])) or 'N/A')}</td></tr>
      </table>
    </section>
    """

    # Panel G: Audit Flags
    flag_rows = "".join(
        f"<tr><td>{_esc(fl.get('step_id', ''))}</td><td>{_esc(fl.get('severity', ''))}</td>"
        f"<td>{_esc(fl.get('code', ''))}</td><td>{_esc(fl.get('sheet_id', ''))}</td>"
        f"<td>{_esc(fl.get('message', ''))}</td></tr>"
        for fl in all_flags
    ) or "<tr><td colspan='5'>No audit flags raised.</td></tr>"
    panel_g = f"""
    <section class="panel" id="panel-g">
      <h2>Panel G — Audit Flags &amp; Governance Diagnostics</h2>
      <table>
        <tr><th>Step</th><th>Severity</th><th>Code</th><th>Sheet</th><th>Message</th></tr>
        {flag_rows}
      </table>
    </section>
    """

    # Panel H: Merkle DAG Provenance
    dag_rows = "".join(
        f"<tr><td>{_esc(e.get('step_id', ''))}</td><td>{_esc(e.get('stage', ''))}</td>"
        f"<td>{_esc(', '.join(e.get('depends_on', [])) or 'ROOT')}</td>"
        f"<td class='mono'>{_esc(str(e.get('leaf_sha256', ''))[:16])}...</td></tr>"
        for e in entries
    )
    panel_h = f"""
    <section class="panel" id="panel-h">
      <h2>Panel H — X-Form-Index-v4 Merkle DAG Provenance</h2>
      <table>
        <tr><th>Step ID</th><th>Stage</th><th>Depends On</th><th>Leaf SHA-256</th></tr>
        {dag_rows}
      </table>
    </section>
    """

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{_esc(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px auto; max-width: 1020px; color: #1f2937; background: #f8fafc; line-height: 1.5; }}
  h1 {{ font-size: 1.65rem; border-bottom: 2px solid #0f172a; padding-bottom: 8px; }}
  h2 {{ font-size: 1.15rem; color: #0f172a; margin-top: 0; }}
  .panel {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px 20px; margin-bottom: 16px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 12px; }}
  .kpi {{ background: #f1f5f9; border-radius: 6px; padding: 10px 12px; }}
  .kpi .label {{ display: block; font-size: 0.78rem; color: #475569; text-transform: uppercase; }}
  .kpi .val {{ font-size: 1.15rem; font-weight: 700; color: #0f172a; }}
  .lock-note {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 8px 12px; font-size: 0.9rem; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85rem; word-break: break-all; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 6px 10px; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
</style>
</head>
<body>
  <h1>{_esc(title)}</h1>
  {panel_a}
  {panel_b}
  {panel_c}
  {panel_d}
  {panel_e}
  {panel_f}
  {panel_g}
  {panel_h}
</body>
</html>
"""
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(doc, encoding="utf-8")
    return doc
