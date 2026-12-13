"""Phase 5: Static AST guard enforcing bot_MISS != 0.0, BAR_INCREMENT = 0, and v2.0.0 statistical locks.

Checks Python source files for:
  1. Silent zero-imputation patterns (.fillna(0), np.nan_to_num, .get(k, 0), .where(c, 0),
     .mask(c, 0), .filled(0), getattr(..., 0), defaultdict(int/float)).
     (Bypassable ONLY with `# enter-ldsc: allow-zero-default` on the line.)
  2. Structural lock tampering: reassignment or setattr on BAR_INCREMENT outside types.py.
  3. Enter-Q / C10 quarantine boundary: production modules cannot import enter_ldsc.experimental.
  4. v2.0.0 statistical guardrails:
     - Forbidden `1e-18` synthetic SE/variance floor constants (EL-009).
     - Forbidden `np.maximum(y - 1.0, 0.0)` chi2 response clipping (EL-019).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Union

ALLOW_MARKER = "enter-ldsc: allow-zero-default"
ALLOW_FLOOR_MARKER = "enter-ldsc: allow-floor"


@dataclass(frozen=True)
class ASTViolation:
    """Single static governance lint violation."""

    file_path: str
    line: int
    rule: str
    message: str


def _is_zero_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value == 0 or node.value == 0.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_zero_literal(node.operand)
    return False


def _is_synthetic_se_floor_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, float):
        return 0.0 < node.value <= 1e-17
    return False


def _line_has_marker(lines: Sequence[str], lineno: int, marker: str) -> bool:
    if 1 <= lineno <= len(lines):
        return marker in lines[lineno - 1]
    return False


def _is_types_module(path: Path) -> bool:
    return path.name == "types.py" and path.parent.name == "enter_ldsc"


def _is_experimental_module(path: Path) -> bool:
    return "experimental" in path.parts


def _is_ast_guard_module(path: Path) -> bool:
    return path.name == "ast_guard.py" and path.parent.name == "governance"


def lint_file(path: Union[str, Path]) -> List[ASTViolation]:
    """Run all Enter-LDSC AST governance checks on a single Python file."""
    p = Path(path)
    source = p.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source, filename=str(p))
    violations: List[ASTViolation] = []

    allow_bar_def = _is_types_module(p)
    in_experimental = _is_experimental_module(p)
    in_self = _is_ast_guard_module(p)

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", -1)

        # Rule 1: Enter-Q quarantine boundary (production cannot import experimental)
        if not in_experimental:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "enter_ldsc.experimental" in alias.name:
                        violations.append(
                            ASTViolation(
                                file_path=str(p),
                                line=lineno,
                                rule="ENTER_Q_QUARANTINE",
                                message=f"Production module imports quarantined module {alias.name!r}.",
                            )
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "enter_ldsc.experimental" in mod or mod == "experimental":
                    violations.append(
                        ASTViolation(
                            file_path=str(p),
                            line=lineno,
                            rule="ENTER_Q_QUARANTINE",
                            message=f"Production module imports from quarantined package {mod!r}.",
                        )
                    )

        # Rule 2: BAR_INCREMENT immutability outside types.py
        if not allow_bar_def:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    for sub in ast.walk(tgt):
                        if isinstance(sub, ast.Name) and sub.id == "BAR_INCREMENT":
                            violations.append(
                                ASTViolation(
                                    file_path=str(p),
                                    line=lineno,
                                    rule="BAR_INCREMENT_LOCK",
                                    message="Reassignment of BAR_INCREMENT is forbidden outside enter_ldsc/types.py.",
                                )
                            )
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Name) and node.target.id == "BAR_INCREMENT":
                    violations.append(
                        ASTViolation(
                            file_path=str(p),
                            line=lineno,
                            rule="BAR_INCREMENT_LOCK",
                            message="Reassignment of BAR_INCREMENT is forbidden outside enter_ldsc/types.py.",
                        )
                    )

        # Rule 3 & 4: Call-level checks
        if isinstance(node, ast.Call):
            has_zero_allow = _line_has_marker(lines, lineno, ALLOW_MARKER)
            has_floor_allow = _line_has_marker(lines, lineno, ALLOW_FLOOR_MARKER)
            func = node.func

            # EL-009: Forbidden synthetic 1e-18 SE/variance floor in max()/np.maximum()
            if not in_self and not has_floor_allow:
                is_max_call = (isinstance(func, ast.Name) and func.id == "max") or (
                    isinstance(func, ast.Attribute) and func.attr == "maximum"
                )
                if is_max_call and any(_is_synthetic_se_floor_literal(arg) for arg in node.args):
                    violations.append(
                        ASTViolation(
                            str(p),
                            lineno,
                            "SYNTHETIC_SE_FLOOR",
                            "Forbidden <=1e-17 synthetic variance/SE floor (EL-009); use evaluate_se_from_variance.",
                        )
                    )

                # EL-019: Forbidden np.maximum(y - 1.0, 0.0) response clipping
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr == "maximum"
                    and len(node.args) == 2
                    and _is_zero_literal(node.args[1])
                    and isinstance(node.args[0], ast.BinOp)
                    and isinstance(node.args[0].op, ast.Sub)
                    and isinstance(node.args[0].right, ast.Constant)
                    and node.args[0].right.value in (1, 1.0)
                ):
                    violations.append(
                        ASTViolation(
                            str(p),
                            lineno,
                            "RESPONSE_CLIPPING_BIAS",
                            "Forbidden np.maximum(chi2 - 1.0, 0.0) response clipping (EL-019).",
                        )
                    )

            if has_zero_allow:
                continue

            if isinstance(func, ast.Attribute):
                attr = func.attr
                if attr == "fillna":
                    if node.args and _is_zero_literal(node.args[0]):
                        violations.append(
                            ASTViolation(str(p), lineno, "ZERO_IMPUTATION", "Forbidden .fillna(0) coercion.")
                        )
                    for kw in node.keywords:
                        if kw.arg == "value" and _is_zero_literal(kw.value):
                            violations.append(
                                ASTViolation(str(p), lineno, "ZERO_IMPUTATION", "Forbidden .fillna(value=0).")
                            )
                elif attr == "nan_to_num":
                    for kw in node.keywords:
                        if kw.arg == "nan" and _is_zero_literal(kw.value):
                            violations.append(
                                ASTViolation(str(p), lineno, "ZERO_IMPUTATION", "Forbidden nan_to_num(nan=0).")
                            )
                    if not any(kw.arg == "nan" for kw in node.keywords):
                        violations.append(
                            ASTViolation(
                                str(p),
                                lineno,
                                "ZERO_IMPUTATION",
                                "np.nan_to_num defaults nan=0.0; forbidden without allow comment.",
                            )
                        )
                elif attr == "get" and len(node.args) >= 2 and _is_zero_literal(node.args[1]):
                    violations.append(
                        ASTViolation(str(p), lineno, "ZERO_IMPUTATION", "Forbidden .get(key, 0) default.")
                    )
                elif attr in ("where", "mask"):
                    if len(node.args) == 2 and _is_zero_literal(node.args[1]):
                        violations.append(
                            ASTViolation(str(p), lineno, "ZERO_IMPUTATION", f"Forbidden .{attr}(cond, 0).")
                        )
                    elif len(node.args) >= 3 and (_is_zero_literal(node.args[1]) or _is_zero_literal(node.args[2])):
                        violations.append(
                            ASTViolation(str(p), lineno, "ZERO_IMPUTATION", f"Forbidden .{attr} zero fallback.")
                        )
                elif attr == "filled" and node.args and _is_zero_literal(node.args[0]):
                    violations.append(
                        ASTViolation(str(p), lineno, "ZERO_IMPUTATION", "Forbidden .filled(0) masked-array coercion.")
                    )

            elif isinstance(func, ast.Name):
                fname = func.id
                if fname == "getattr" and len(node.args) >= 3 and _is_zero_literal(node.args[2]):
                    violations.append(
                        ASTViolation(str(p), lineno, "ZERO_IMPUTATION", "Forbidden getattr(..., 0) default.")
                    )
                elif fname == "defaultdict" and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Name) and arg0.id in ("int", "float"):
                        violations.append(
                            ASTViolation(
                                str(p),
                                lineno,
                                "ZERO_IMPUTATION",
                                f"Forbidden defaultdict({arg0.id}) implicit zero factory.",
                            )
                        )
                elif fname == "setattr" and len(node.args) >= 2:
                    if isinstance(node.args[1], ast.Constant) and node.args[1].value == "BAR_INCREMENT":
                        violations.append(
                            ASTViolation(str(p), lineno, "BAR_INCREMENT_LOCK", "Forbidden setattr on BAR_INCREMENT.")
                        )

    return violations


def lint_directory(root: Union[str, Path]) -> List[ASTViolation]:
    """Recursively lint all Python files under `root`."""
    base = Path(root)
    if base.is_file():
        return lint_file(base)
    violations: List[ASTViolation] = []
    for py_file in sorted(base.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        violations.extend(lint_file(py_file))
    return violations
