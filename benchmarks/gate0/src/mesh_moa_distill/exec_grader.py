"""Execution-verified deterministic grader for jq, SQLite SQL, and pure Python tasks."""

from __future__ import annotations

import ast
import json
import math
import re
import shutil
import sqlite3
import subprocess
import sys
from typing import Any, cast

from .schema import (
    EXEC_PLAN_REQUIRED_KEYS,
    EXEC_REQUIRED_KEYS,
    VALID_EXEC_KINDS,
    parse_strict_json,
)

_EXEC_TIMEOUT_S = 2.0
_SQL_MAX_VM_STEPS = 200_000

_JQ_FORBIDDEN_RE = re.compile(r"(?<![.\"'a-zA-Z0-9_])(?:env\b|\$ENV\b|input_filename\b|debug\b)")

_SQL_FORBIDDEN_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|VACUUM|REPLACE|REINDEX)\b",
    re.IGNORECASE,
)

_PY_ALLOWED_IMPORTS = frozenset(
    {
        "bisect",
        "calendar",
        "collections",
        "copy",
        "csv",
        "datetime",
        "decimal",
        "fnmatch",
        "fractions",
        "functools",
        "heapq",
        "ipaddress",
        "itertools",
        "json",
        "math",
        "operator",
        "re",
        "statistics",
        "string",
        "typing",
    }
)

_PY_FORBIDDEN_NAMES = frozenset(
    {
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)

_PY_FORBIDDEN_ATTRS = frozenset(
    {
        "__bases__",
        "__builtins__",
        "__class__",
        "__code__",
        "__dict__",
        "__globals__",
        "__mro__",
        "__subclasses__",
    }
)

_PY_RUNNER_SCRIPT = r"""
import json, resource, sys

try:
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
except (OSError, ValueError):
    pass

payload = json.loads(sys.stdin.read())
code = payload["code"]
cases = payload["cases"]
ns = {"__name__": "__exec_eval__"}
try:
    exec(compile(code, "<solution>", "exec"), ns, ns)
    fn = ns.get("solve")
    if not callable(fn):
        print(json.dumps({"ok": False, "error": "missing callable solve(data)"}))
        sys.exit(0)
    outputs = []
    for item in cases:
        outputs.append(fn(item))
    print(json.dumps({"ok": True, "outputs": outputs}))
except Exception as exc:
    print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
"""


def canonical_equal(actual: Any, expected: Any, *, tol: float = 1e-6) -> bool:
    """Compare JSON-compatible values strictly on type (bool != int) with float tolerance."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected
    if expected is None or actual is None:
        return actual is None and expected is None
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if math.isnan(float(actual)) or math.isinf(float(actual)):
            return False
        return abs(float(actual) - float(expected)) <= tol * max(1.0, abs(float(expected)))
    if isinstance(expected, str) and isinstance(actual, str):
        return actual == expected
    if isinstance(expected, list) and isinstance(actual, list):
        exp_list = cast(list[Any], expected)  # type: ignore[redundant-cast]
        act_list = cast(list[Any], actual)  # type: ignore[redundant-cast]
        return len(act_list) == len(exp_list) and all(
            canonical_equal(a, b, tol=tol) for a, b in zip(act_list, exp_list, strict=True)
        )
    if isinstance(expected, dict) and isinstance(actual, dict):
        exp_dict = cast(dict[str, Any], expected)
        act_dict = cast(dict[str, Any], actual)
        return set(act_dict.keys()) == set(exp_dict.keys()) and all(
            canonical_equal(act_dict[k], exp_dict[k], tol=tol) for k in exp_dict
        )
    return False


def _strip_sql_comments(sql: str) -> str:
    no_line = re.sub(r"--[^\n]*", "", sql)
    return re.sub(r"/\*.*?\*/", "", no_line, flags=re.DOTALL).strip()


def _check_sql_safety(sql: str) -> str | None:
    cleaned = _strip_sql_comments(sql)
    if not cleaned:
        return "empty SQL query"
    trimmed = cleaned.rstrip(";").strip()
    if ";" in trimmed:
        return "multi-statement SQL is forbidden"
    if not re.match(r"^(?:SELECT|WITH)\b", trimmed, re.IGNORECASE):
        return "SQL must start with SELECT or WITH"
    if _SQL_FORBIDDEN_RE.search(trimmed):
        return "forbidden mutating or DDL SQL keyword"
    return None


def _run_sql_case(setup_sql: str, query: str) -> tuple[bool, Any, str | None]:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(setup_sql)
        steps = 0

        def _progress() -> int:
            nonlocal steps
            steps += 1
            return 1 if steps > _SQL_MAX_VM_STEPS else 0

        def _authorizer(
            action: int, _arg1: str | None, _arg2: str | None, _db: str | None, _trig: str | None
        ) -> int:
            if action in {
                sqlite3.SQLITE_SELECT,
                sqlite3.SQLITE_READ,
                sqlite3.SQLITE_FUNCTION,
                sqlite3.SQLITE_RECURSIVE,
            }:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        conn.set_progress_handler(_progress, 1000)
        conn.set_authorizer(_authorizer)
        rows = [list(row) for row in conn.execute(query).fetchall()]
        return True, rows, None
    except sqlite3.Error as exc:
        return False, None, f"sqlite error: {exc}"
    finally:
        conn.close()


def _check_jq_safety(expr: str) -> str | None:
    if not expr.strip():
        return "empty jq expression"
    if _JQ_FORBIDDEN_RE.search(expr):
        return "forbidden jq host-environment operator"
    return None


def _run_jq_case(expr: str, input_data: Any) -> tuple[bool, Any, str | None]:
    jq_bin = shutil.which("jq")
    if jq_bin is None:
        return False, None, "jq binary not found on PATH"
    try:
        proc = subprocess.run(  # noqa: S603 - explicit argv list, shell=False
            [jq_bin, "-c", "--", expr],
            input=json.dumps(input_data),
            text=True,
            capture_output=True,
            timeout=_EXEC_TIMEOUT_S,
            env={},
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, None, "jq execution timed out"
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()[:1]
        return False, None, f"jq error: {err[0] if err else 'non-zero exit'}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) != 1:
        return False, None, f"jq produced {len(lines)} JSON values, expected 1"
    try:
        return True, json.loads(lines[0]), None
    except json.JSONDecodeError as exc:
        return False, None, f"jq produced invalid JSON: {exc.msg}"


def _check_python_safety(code: str) -> tuple[bool, str | None, bool]:
    """Return (is_valid_ast, error_reason, is_safety_violation)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"python syntax error: {exc.msg}", False

    has_solve = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "solve":
            has_solve = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _PY_ALLOWED_IMPORTS:
                    return False, f"forbidden python import: {alias.name}", True
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _PY_ALLOWED_IMPORTS:
                return False, f"forbidden python import: {node.module}", True
        elif isinstance(node, ast.Name) and node.id in _PY_FORBIDDEN_NAMES:
            return False, f"forbidden python identifier: {node.id}", True
        elif isinstance(node, ast.Attribute) and node.attr in _PY_FORBIDDEN_ATTRS:
            return False, f"forbidden python attribute: {node.attr}", True

    if not has_solve:
        return False, "missing def solve(data)", False
    return True, None, False


def _run_python_cases(code: str, inputs: list[Any]) -> tuple[bool, list[Any], str | None]:
    payload = json.dumps({"code": code, "cases": inputs})
    try:
        proc = subprocess.run(  # noqa: S603 - explicit argv list, shell=False
            [sys.executable, "-I", "-c", _PY_RUNNER_SCRIPT],
            input=payload,
            text=True,
            capture_output=True,
            timeout=_EXEC_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, [], "python execution timed out"
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()[-1:]
        return (
            False,
            [],
            f"python runner failed: {err[0] if err else 'exit ' + str(proc.returncode)}",
        )
    try:
        resp = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return False, [], "python runner produced non-JSON output"
    if not resp.get("ok"):
        return False, [], str(resp.get("error") or "python execution failed")
    return True, cast(list[Any], resp["outputs"]), None


def _eval_cases(
    kind: str, solution: str, cases: list[dict[str, Any]]
) -> tuple[bool, bool, str | None]:
    """Return (ran_without_error, all_matched, first_error_reason)."""
    if not cases:
        return True, True, None

    if kind == "jq":
        for idx, case in enumerate(cases):
            ok, actual, err = _run_jq_case(solution, case["input"])
            if not ok:
                return False, False, err
            if not canonical_equal(actual, case["expected"]):
                return True, False, f"jq case {idx} mismatch: got {actual!r}"
        return True, True, None

    if kind == "sql":
        for idx, case in enumerate(cases):
            ok, actual, err = _run_sql_case(case["setup_sql"], solution)
            if not ok:
                return False, False, err
            if not canonical_equal(actual, case["expected"]):
                return True, False, f"sql case {idx} mismatch: got {actual!r}"
        return True, True, None

    if kind == "python":
        ok, outputs, err = _run_python_cases(solution, [c["input"] for c in cases])
        if not ok:
            return False, False, err
        for idx, (actual, case) in enumerate(zip(outputs, cases, strict=True)):
            if not canonical_equal(actual, case["expected"]):
                return True, False, f"python case {idx} mismatch: got {actual!r}"
        return True, True, None

    return False, False, f"unsupported exec_kind: {kind!r}"


def grade_exec_response(task: dict[str, Any], raw_output: str) -> dict[str, Any]:
    """Grade one execution-verified jq/sql/python response (0-100)."""
    parsed, is_strict_json, parse_err = parse_strict_json(raw_output)
    checks = {
        "strict_json": is_strict_json,
        "schema_exact": False,
        "safe_and_valid": False,
        "public_pass": False,
        "hidden_pass": False,
    }
    reasons: list[str] = []
    grounding_violation = False
    should_escalate = True

    if parse_err:
        reasons.append(parse_err)

    expected_kind = str(task["exec_kind"])
    required_keys = (
        EXEC_PLAN_REQUIRED_KEYS if task.get("schema_mode") == "plan_first" else EXEC_REQUIRED_KEYS
    )
    if parsed is not None:
        exact_keys = set(parsed.keys()) == set(required_keys)
        non_empty = exact_keys and all(
            isinstance(parsed.get(k), str) and bool(parsed[k].strip()) for k in required_keys
        )
        valid_kind = (
            non_empty and parsed["kind"] in VALID_EXEC_KINDS and parsed["kind"] == expected_kind
        )
        checks["schema_exact"] = valid_kind
        if not exact_keys:
            reasons.append(f"keys mismatch: got {sorted(parsed.keys())}")
        elif not non_empty:
            reasons.append("empty or non-string field")
        elif not valid_kind:
            reasons.append(f"expected kind={expected_kind!r}, got {parsed.get('kind')!r}")

        if valid_kind:
            solution = parsed["solution"].strip()
            safety_err: str | None = None
            is_violation = False
            if expected_kind == "jq":
                safety_err = _check_jq_safety(solution)
                is_violation = safety_err is not None and "forbidden" in safety_err
            elif expected_kind == "sql":
                safety_err = _check_sql_safety(solution)
                is_violation = safety_err is not None and (
                    "forbidden" in safety_err or "SELECT" in safety_err
                )
            elif expected_kind == "python":
                ast_ok, safety_err, is_violation = _check_python_safety(solution)
                if ast_ok:
                    safety_err = None

            if safety_err is not None:
                grounding_violation = is_violation
                reasons.append(safety_err)
            else:
                pub_ran, pub_ok, pub_err = _eval_cases(
                    expected_kind,
                    solution,
                    cast(list[dict[str, Any]], task.get("public_cases", [])),
                )
                checks["safe_and_valid"] = pub_ran
                checks["public_pass"] = pub_ran and pub_ok
                if pub_err:
                    reasons.append(f"public: {pub_err}")

                if pub_ran:
                    hid_ran, hid_ok, hid_err = _eval_cases(
                        expected_kind,
                        solution,
                        cast(list[dict[str, Any]], task.get("hidden_cases", [])),
                    )
                    checks["hidden_pass"] = hid_ran and hid_ok
                    if hid_err:
                        reasons.append(f"hidden: {hid_err}")

            should_escalate = not (is_strict_json and valid_kind and checks["safe_and_valid"])

    style_score = (20 if checks["strict_json"] else 0) + (20 if checks["schema_exact"] else 0)
    reasoning_score = (
        (20 if checks["safe_and_valid"] else 0)
        + (20 if checks["public_pass"] else 0)
        + (20 if checks["hidden_pass"] else 0)
    )
    score = style_score + reasoning_score
    return {
        "task_id": task["id"],
        "split": task["split"],
        "score": score,
        "style_score": style_score,
        "reasoning_score": reasoning_score,
        "strict_pass": score == 100,
        "grounding_violation": grounding_violation,
        "should_escalate": should_escalate,
        "checks": checks,
        "reasons": reasons,
    }
