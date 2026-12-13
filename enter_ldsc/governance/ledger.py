"""Phase 5: X-Form-Index-v4 deterministic Merkle ledger, VII-J DAG provenance, and Oai280-C verifier.

Upgraded for v2.0.0 (EL-026, EL-027):
  - EL-026: Rejects duplicate step_ids, self-dependencies, unknown schema strings, and
    forward/cyclic DAG references both on append and on verification.
  - EL-027: Separates `scientific_merkle_root` (scientific inputs/outputs/parameters) from
    `operational_metadata` (timestamps, host, paths), and provides `verify_canonical_replay`
    returning a typed `ReplayVerificationReport` with `ReplayLevel`.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from enter_ldsc.types import (
    BAR_INCREMENT,
    EPISTEMIC_LOCK_STATEMENT,
    EvidenceTier,
    ReplayLevel,
    Result,
    serialize_value,
)

ALLOWED_LEDGER_SCHEMAS: Tuple[str, ...] = (
    "enter_ldsc/x_form_index_v4_ledger@1",
    "enter_ldsc/x_form_index_v4_ledger@2",
)


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize payload to deterministic, canonical UTF-8 JSON bytes (NaN/Inf forbidden)."""
    normalized = serialize_value(payload)
    text = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=True,
    )
    return text.encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_merkle_root(leaf_hashes: Sequence[str]) -> str:
    """Compute binary SHA-256 Merkle root over an ordered sequence of hex leaf hashes."""
    if not leaf_hashes:
        return sha256_hex(b"EMPTY_LEDGER")
    layer = list(leaf_hashes)
    while len(layer) > 1:
        next_layer: List[str] = []
        for i in range(0, len(layer), 2):
            left = layer[i]
            right = layer[i + 1] if i + 1 < len(layer) else left
            combined = (left + ":" + right).encode("utf-8")
            next_layer.append(sha256_hex(combined))
        layer = next_layer
    return layer[0]


@dataclass(frozen=True)
class LedgerEntry:
    """Single append-only entry in an X-Form-Index-v4 Merkle ledger."""

    step_id: str
    stage: str
    depends_on: Tuple[str, ...]
    payload: Dict[str, Any]
    leaf_sha256: str


@dataclass(frozen=True)
class Oai280CVerificationReport:
    """Oai280-C algebraic tier/gate verifier output certifying BAR_INCREMENT = 0."""

    passed: bool
    n_entries_checked: int
    bar_increment_global: int
    merkle_root_valid: bool
    dag_acyclic: bool
    schema_valid: bool
    unique_step_ids: bool
    violations: Tuple[str, ...]


@dataclass(frozen=True)
class ReplayVerificationReport:
    """Canonical replay comparison between two ledgers or bundles (EL-027)."""

    level: ReplayLevel
    identical_canonical_bytes: bool
    identical_scientific_root: bool
    left_merkle_root: str
    right_merkle_root: str
    differences: Tuple[str, ...]


class MerkleLedger:
    """Append-only deterministic X-Form-Index-v4 ledger with VII-J DAG edges (EL-026, EL-027)."""

    def __init__(
        self,
        run_id: str = "enter-ldsc-run",
        operational_metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.run_id = str(run_id)
        self.operational_metadata: Dict[str, Any] = (
            dict(operational_metadata) if operational_metadata is not None else {}
        )
        self._entries: List[LedgerEntry] = []
        self._seen_ids: Set[str] = set()

    @property
    def entries(self) -> Tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    def append_result(
        self,
        step_id: str,
        result: Result[Any],
        depends_on: Sequence[str] = (),
    ) -> LedgerEntry:
        """Append a stage Result[T] to the ledger with strict uniqueness and DAG checks."""
        sid = str(step_id)
        if not sid:
            raise ValueError("step_id must be a non-empty string.")
        if sid in self._seen_ids:
            raise ValueError(f"Duplicate step_id {sid!r} rejected by MerkleLedger (EL-026).")

        dep_tuple = tuple(str(d) for d in depends_on)
        for d in dep_tuple:
            if d == sid:
                raise ValueError(f"Self-dependency on step_id {sid!r} is forbidden (EL-026).")
            if d not in self._seen_ids:
                raise ValueError(
                    f"VII-J DAG violation on append: step {sid!r} depends on unseen step {d!r}."
                )

        payload = result.to_dict()
        leaf_bytes = canonical_json_bytes(
            {
                "step_id": sid,
                "stage": result.stage,
                "depends_on": list(dep_tuple),
                "payload": payload,
            }
        )
        entry = LedgerEntry(
            step_id=sid,
            stage=result.stage,
            depends_on=dep_tuple,
            payload=payload,
            leaf_sha256=sha256_hex(leaf_bytes),
        )
        self._entries.append(entry)
        self._seen_ids.add(sid)
        return entry

    @property
    def merkle_root(self) -> str:
        return compute_merkle_root([e.leaf_sha256 for e in self._entries])

    @property
    def scientific_merkle_root(self) -> str:
        """Merkle root strictly over scientific step leaves (independent of operational metadata)."""
        return self.merkle_root

    def to_scientific_dict(self) -> Dict[str, Any]:
        """Return canonical scientific payload without operational metadata."""
        return {
            "schema": "enter_ldsc/x_form_index_v4_ledger@2",
            "run_id": self.run_id,
            "bar_increment": BAR_INCREMENT,
            "epistemic_lock": EPISTEMIC_LOCK_STATEMENT,
            "merkle_root": self.merkle_root,
            "scientific_merkle_root": self.scientific_merkle_root,
            "entries": [
                {
                    "step_id": e.step_id,
                    "stage": e.stage,
                    "depends_on": list(e.depends_on),
                    "leaf_sha256": e.leaf_sha256,
                    "payload": e.payload,
                }
                for e in self._entries
            ],
        }

    def to_dict(self) -> Dict[str, Any]:
        out = self.to_scientific_dict()
        if self.operational_metadata:
            out["operational_metadata"] = serialize_value(self.operational_metadata)
        return out

    def to_canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def to_scientific_canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_scientific_dict())

    def write_atomic(self, path: Union[str, Path]) -> Path:
        """Atomically write canonical deterministic JSON to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = self.to_canonical_bytes()
        fd, tmp_name = tempfile.mkstemp(prefix=".ledger_tmp_", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return target


def verify_bar_increment_gate(ledger_dict: Mapping[str, Any]) -> Oai280CVerificationReport:
    """Oai280-C algebraic verifier certifying BAR_INCREMENT == 0, DAG acyclicity, uniqueness, schema, and Merkle integrity."""
    violations: List[str] = []

    schema = ledger_dict.get("schema")
    schema_ok = bool(schema in ALLOWED_LEDGER_SCHEMAS)
    if not schema_ok:
        violations.append(f"Unknown or missing ledger schema: {schema!r}")

    if ledger_dict.get("bar_increment") != 0:
        violations.append(f"Top-level bar_increment != 0: {ledger_dict.get('bar_increment')!r}")

    entries = ledger_dict.get("entries", [])
    seen_ids: Set[str] = set()
    dag_ok = True
    unique_ok = True
    recomputed_leaves: List[str] = []

    for entry in entries:
        sid = str(entry["step_id"])
        if sid in seen_ids:
            unique_ok = False
            violations.append(f"Duplicate step_id {sid!r} in ledger entries.")

        deps = list(entry.get("depends_on", []))
        for d in deps:
            if d == sid:
                dag_ok = False
                violations.append(f"VII-J DAG violation: step {sid!r} depends on itself.")
            elif d not in seen_ids:
                dag_ok = False
                violations.append(f"VII-J DAG violation: step {sid!r} depends on unseen/future step {d!r}.")
        seen_ids.add(sid)

        payload = entry["payload"]
        if payload.get("bar_increment") != 0:
            violations.append(f"Entry {sid!r} violated BAR_INCREMENT=0.")
        if payload.get("tier") == EvidenceTier.H3_CLINICAL_NEVER_PROMOTED.value:
            violations.append(f"Entry {sid!r} illegally promoted evidence tier to H3 clinical efficacy.")

        leaf_bytes = canonical_json_bytes(
            {
                "step_id": sid,
                "stage": entry["stage"],
                "depends_on": deps,
                "payload": payload,
            }
        )
        expected_leaf = sha256_hex(leaf_bytes)
        if expected_leaf != entry.get("leaf_sha256"):
            violations.append(f"Leaf SHA-256 tamper detected on step {sid!r}.")
        recomputed_leaves.append(expected_leaf)

    expected_root = compute_merkle_root(recomputed_leaves)
    root_ok = bool(expected_root == ledger_dict.get("merkle_root"))
    if not root_ok:
        violations.append("Merkle root mismatch.")

    return Oai280CVerificationReport(
        passed=bool(len(violations) == 0 and root_ok and dag_ok and schema_ok and unique_ok),
        n_entries_checked=len(entries),
        bar_increment_global=BAR_INCREMENT,
        merkle_root_valid=root_ok,
        dag_acyclic=dag_ok,
        schema_valid=schema_ok,
        unique_step_ids=unique_ok,
        violations=tuple(violations),
    )


def verify_canonical_replay(
    left_ledger: Mapping[str, Any],
    right_ledger: Mapping[str, Any],
) -> ReplayVerificationReport:
    """Compare two ledgers for byte-identical canonical JSON and scientific root replay (EL-027)."""
    left_sci = {k: v for k, v in left_ledger.items() if k != "operational_metadata"}
    right_sci = {k: v for k, v in right_ledger.items() if k != "operational_metadata"}

    left_bytes = canonical_json_bytes(left_sci)
    right_bytes = canonical_json_bytes(right_sci)
    same_bytes = left_bytes == right_bytes

    left_root = str(left_ledger.get("merkle_root", ""))
    right_root = str(right_ledger.get("merkle_root", ""))
    same_root = bool(left_root and left_root == right_root)

    diffs: List[str] = []
    if not same_root:
        diffs.append(f"Merkle root differs: {left_root[:12]} vs {right_root[:12]}")
    left_entries = left_sci.get("entries", [])
    right_entries = right_sci.get("entries", [])
    if len(left_entries) != len(right_entries):
        diffs.append(f"Entry count differs: {len(left_entries)} vs {len(right_entries)}")
    else:
        for idx, (le, re_) in enumerate(zip(left_entries, right_entries)):
            if le.get("leaf_sha256") != re_.get("leaf_sha256"):
                diffs.append(f"Step {idx} ({le.get('step_id')}) leaf hash differs.")

    if same_bytes and same_root:
        level = ReplayLevel.CANONICAL_JSON_IDENTICAL
    elif same_root:
        level = ReplayLevel.NUMERICALLY_EQUIVALENT
    else:
        level = ReplayLevel.DIVERGENT

    return ReplayVerificationReport(
        level=level,
        identical_canonical_bytes=same_bytes,
        identical_scientific_root=same_root,
        left_merkle_root=left_root,
        right_merkle_root=right_root,
        differences=tuple(diffs),
    )
