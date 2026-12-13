"""Phase 5: X-Form-Index-v4 deterministic Merkle ledger, VII-J DAG provenance, and Oai280-C verifier.

Produces byte-identical canonical JSON ledgers with SHA-256 leaf and Merkle root hashes,
atomic file writes, and algebraic Oai280-C verification that BAR_INCREMENT == 0 across
every recorded stage result.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from enter_ldsc.types import (
    BAR_INCREMENT,
    EPISTEMIC_LOCK_STATEMENT,
    EvidenceTier,
    Result,
    serialize_value,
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
    violations: Tuple[str, ...]


class MerkleLedger:
    """Append-only deterministic X-Form-Index-v4 ledger with VII-J DAG edges."""

    def __init__(self, run_id: str = "enter-ldsc-run") -> None:
        self.run_id = str(run_id)
        self._entries: List[LedgerEntry] = []

    @property
    def entries(self) -> Tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    def append_result(
        self,
        step_id: str,
        result: Result[Any],
        depends_on: Sequence[str] = (),
    ) -> LedgerEntry:
        """Append a stage Result[T] to the ledger and compute its deterministic leaf hash."""
        payload = result.to_dict()
        dep_tuple = tuple(str(d) for d in depends_on)
        leaf_bytes = canonical_json_bytes(
            {
                "step_id": step_id,
                "stage": result.stage,
                "depends_on": list(dep_tuple),
                "payload": payload,
            }
        )
        entry = LedgerEntry(
            step_id=str(step_id),
            stage=result.stage,
            depends_on=dep_tuple,
            payload=payload,
            leaf_sha256=sha256_hex(leaf_bytes),
        )
        self._entries.append(entry)
        return entry

    @property
    def merkle_root(self) -> str:
        return compute_merkle_root([e.leaf_sha256 for e in self._entries])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "enter_ldsc/x_form_index_v4_ledger@1",
            "run_id": self.run_id,
            "bar_increment": BAR_INCREMENT,
            "epistemic_lock": EPISTEMIC_LOCK_STATEMENT,
            "merkle_root": self.merkle_root,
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

    def to_canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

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
    """Oai280-C algebraic verifier certifying BAR_INCREMENT == 0, DAG acyclicity, and Merkle integrity."""
    violations: List[str] = []

    if ledger_dict.get("bar_increment") != 0:
        violations.append(f"Top-level bar_increment != 0: {ledger_dict.get('bar_increment')!r}")

    entries = ledger_dict.get("entries", [])
    seen_ids: set[str] = set()
    dag_ok = True
    recomputed_leaves: List[str] = []

    for entry in entries:
        sid = str(entry["step_id"])
        deps = list(entry.get("depends_on", []))
        for d in deps:
            if d not in seen_ids:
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
        passed=bool(len(violations) == 0 and root_ok and dag_ok),
        n_entries_checked=len(entries),
        bar_increment_global=BAR_INCREMENT,
        merkle_root_valid=root_ok,
        dag_acyclic=dag_ok,
        violations=tuple(violations),
    )
