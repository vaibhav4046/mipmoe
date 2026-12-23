"""Deterministic external verifiers (AST, subprocess check, safe math, constraints, citations, Meta-Harness guard).

Zero ``eval`` / ``exec`` calls anywhere in this module.
"""
from __future__ import annotations

import ast
import json
import math
import operator
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .check import run_check
from .research import verify_claim

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "factorial": math.factorial,
    "gcd": math.gcd,
    "floor": math.floor,
    "ceil": math.ceil,
    "fabs": math.fabs,
}
_SAFE_CONSTS = {"pi": math.pi, "e": math.e}
PROTECTED_META_HARNESS_PREFIXES = (
    "meta_harness/eval/",
    "benchmarks/suites/",
    "apex_harness/agent/verifiers.py",
    "apex_harness/agent/check.py",
    "meta_harness/release_eval.py",
)
_BULLET_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+", re.M)


@dataclass(frozen=True)
class VerifyResult:
    passed: bool
    stage: str
    reason: str
    raw_trace: str = ""


def verify_python_code(code: str, *, test_cmd: str | None = None, folder: Path | None = None) -> VerifyResult:
    """AST syntax check followed by optional bounded subprocess check."""
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return VerifyResult(False, "ast", f"SyntaxError line {exc.lineno}: {exc.msg}", str(exc))
    if test_cmd and folder is not None:
        ok, output = run_check(test_cmd, folder)
        return VerifyResult(ok, "test", "tests passed" if ok else "tests failed", output)
    return VerifyResult(True, "ast", "syntax ok")


def _eval_math_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return float(_SAFE_CONSTS[node.id])
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
        return float(_SAFE_UNARY[type(node.op)](_eval_math_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return float(_SAFE_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS and not node.keywords:
        args = [_eval_math_node(a) for a in node.args]
        if node.func.id in ("factorial", "gcd"):
            int_args = [int(a) for a in args]
            if node.func.id == "factorial" and (len(int_args) != 1 or int_args[0] < 0 or int_args[0] > 170):
                raise ValueError("factorial argument out of range")
            return float(_SAFE_FUNCS[node.func.id](*int_args))
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError(f"disallowed expression node: {type(node).__name__}")


def verify_math_expression(claimed_value: float | str, expression: str, *, tol: float = 1e-6) -> VerifyResult:
    """Safely evaluate ``expression`` via AST whitelist and compare with ``claimed_value``."""
    try:
        claimed = float(claimed_value)
        tree = ast.parse(expression, mode="eval")
        actual = _eval_math_node(tree)
    except Exception as exc:
        return VerifyResult(False, "math", f"rejected expression or value: {exc}", expression)
    if math.isclose(claimed, actual, rel_tol=tol, abs_tol=tol):
        return VerifyResult(True, "math", f"{claimed} == {actual}", f"{expression} = {actual}")
    return VerifyResult(False, "math", f"mismatch: claimed {claimed}, actual {actual}", f"{expression} = {actual}")


def verify_constraints(text: str, constraints: dict) -> VerifyResult:
    """Deterministic IFBench-style constraint checker."""
    failures: list[str] = []
    words = text.split()
    if "min_words" in constraints and len(words) < int(constraints["min_words"]):
        failures.append(f"word count {len(words)} < {constraints['min_words']}")
    if "max_words" in constraints and len(words) > int(constraints["max_words"]):
        failures.append(f"word count {len(words)} > {constraints['max_words']}")
    for needle in constraints.get("required_substrings", ()):
        if str(needle) not in text:
            failures.append(f"missing required substring {needle!r}")
    for banned in constraints.get("forbidden_substrings", ()):
        if str(banned).lower() in text.lower():
            failures.append(f"contains forbidden substring {banned!r}")
    if "exact_paragraphs" in constraints:
        paras = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        if len(paras) != int(constraints["exact_paragraphs"]):
            failures.append(f"paragraph count {len(paras)} != {constraints['exact_paragraphs']}")
    if constraints.get("json_valid"):
        try:
            json.loads(text)
        except ValueError as exc:
            failures.append(f"invalid JSON: {exc}")
    if "min_bullets" in constraints:
        bullets = len(_BULLET_RE.findall(text))
        if bullets < int(constraints["min_bullets"]):
            failures.append(f"bullet count {bullets} < {constraints['min_bullets']}")
    if failures:
        return VerifyResult(False, "constraints", "; ".join(failures), "\n".join(failures))
    return VerifyResult(True, "constraints", "all constraints satisfied")


def verify_citations(claims: list[dict], passages: dict[str, dict], *, require_nonempty: bool = True) -> VerifyResult:
    """Verify every claim quote exists verbatim inside its cited passage."""
    if not claims:
        if require_nonempty:
            return VerifyResult(False, "citations", "no claims provided")
        return VerifyResult(True, "citations", "no claims to check")
    bad: list[str] = []
    for idx, claim in enumerate(claims, 1):
        res = verify_claim(claim, passages)
        if not res.get("verified"):
            bad.append(f"claim {idx}: {res.get('reason')}")
    if bad:
        return VerifyResult(False, "citations", "; ".join(bad), "\n".join(bad))
    return VerifyResult(True, "citations", f"all {len(claims)} citations verified")


def check_meta_harness_paths(changed_paths: Sequence[str]) -> VerifyResult:
    """Prevent Meta-Harness proposer from mutating eval suites, verifiers, or evaluator."""
    blocked: list[str] = []
    for raw in changed_paths:
        norm = str(raw).replace("\\", "/").strip().removeprefix("./").lower()
        for prefix in PROTECTED_META_HARNESS_PREFIXES:
            p = prefix.lower()
            if norm == p.rstrip("/") or norm.startswith(p):
                blocked.append(norm)
                break
    if blocked:
        return VerifyResult(False, "meta_harness_guard", f"protected paths modified: {', '.join(blocked)}", "\n".join(blocked))
    return VerifyResult(True, "meta_harness_guard", "all changed paths allowed")
