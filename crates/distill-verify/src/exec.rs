//! Sandboxed deterministic execution graders for SQLite SQL, `jq`, and Python (`v2`–`v4.1`).

use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use distill_core::{
    ExecCase, ExecKind, ParseJsonOutcome, SchemaMode, Task, parse_strict_json_object,
};
use regex::Regex;
use rusqlite::Connection;
use rusqlite::types::ValueRef;
use serde_json::{Number, Value};

use crate::rubric::GradedTaskResult;

const EXEC_TIMEOUT: Duration = Duration::from_secs(2);
const SQL_MAX_VM_OPS: i32 = 200_000;

static SQL_LINE_COMMENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"--[^\n]*").expect("valid sql line comment regex"));
static SQL_BLOCK_COMMENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)/\*.*?\*/").expect("valid sql block comment regex"));
static SQL_SELECT_OR_WITH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:SELECT|WITH)\b").expect("valid sql prefix regex"));
static SQL_FORBIDDEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|VACUUM|REPLACE|REINDEX)\b",
    )
    .expect("valid sql forbidden regex")
});

const PY_RUNNER: &str = r#"
import ast, json, sys

ALLOWED_IMPORTS = {
    "bisect","calendar","collections","copy","csv","datetime","decimal",
    "fnmatch","fractions","functools","heapq","ipaddress","itertools",
    "json","math","operator","re","statistics","string","typing",
}
FORBIDDEN_NAMES = {
    "__builtins__","__import__","__loader__","__spec__","breakpoint",
    "compile","delattr","eval","exec","getattr","globals","input","locals",
    "open","setattr","vars",
}
FORBIDDEN_ATTRS = {
    "__bases__","__builtins__","__class__","__code__","__dict__",
    "__globals__","__mro__","__subclasses__",
}

payload = json.loads(sys.stdin.read())
code = payload["code"]
try:
    tree = ast.parse(code)
except SyntaxError as exc:
    print(json.dumps({"ok": False, "violation": False, "error": f"python syntax error: {exc.msg}"}))
    sys.exit(0)

has_solve = False
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name == "solve":
        has_solve = True
    elif isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                print(json.dumps({"ok": False, "violation": True, "error": f"forbidden python import: {alias.name}"}))
                sys.exit(0)
    elif isinstance(node, ast.ImportFrom):
        root = (node.module or "").split(".")[0]
        if root not in ALLOWED_IMPORTS:
            print(json.dumps({"ok": False, "violation": True, "error": f"forbidden python import: {node.module}"}))
            sys.exit(0)
    elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
        print(json.dumps({"ok": False, "violation": True, "error": f"forbidden python identifier: {node.id}"}))
        sys.exit(0)
    elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
        print(json.dumps({"ok": False, "violation": True, "error": f"forbidden python attribute: {node.attr}"}))
        sys.exit(0)

if not has_solve:
    print(json.dumps({"ok": False, "violation": False, "error": "missing def solve(data)"}))
    sys.exit(0)

ns = {"__name__": "__exec_eval__"}
try:
    exec(compile(code, "<solution>", "exec"), ns, ns)
    fn = ns.get("solve")
    if not callable(fn):
        print(json.dumps({"ok": False, "violation": False, "error": "missing callable solve(data)"}))
        sys.exit(0)
    outputs = [fn(item) for item in payload["cases"]]
    print(json.dumps({"ok": True, "violation": False, "outputs": outputs}))
except Exception as exc:
    print(json.dumps({"ok": False, "violation": False, "error": f"{type(exc).__name__}: {exc}"}))
"#;

/// Compare two JSON values strictly on type (`bool != int`), using relative tolerance `tol` on numbers.
#[must_use]
pub fn canonical_equal(actual: &Value, expected: &Value, tol: f64) -> bool {
    match (actual, expected) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::Number(a), Value::Number(b)) => {
            let Some(af) = a.as_f64() else {
                return false;
            };
            let Some(bf) = b.as_f64() else {
                return false;
            };
            if af.is_nan() || af.is_infinite() || bf.is_nan() || bf.is_infinite() {
                return false;
            }
            (af - bf).abs() <= tol * bf.abs().max(1.0)
        }
        (Value::String(a), Value::String(b)) => a == b,
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|(x, y)| canonical_equal(x, y, tol))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, av)| b.get(k).is_some_and(|bv| canonical_equal(av, bv, tol)))
        }
        _ => false,
    }
}

fn check_sql_safety(sql: &str) -> Result<(), (String, bool)> {
    let no_line = SQL_LINE_COMMENT_RE.replace_all(sql, "");
    let cleaned = SQL_BLOCK_COMMENT_RE.replace_all(&no_line, "");
    let cleaned = cleaned.trim();
    if cleaned.is_empty() {
        return Err(("empty SQL query".to_string(), false));
    }
    let trimmed = cleaned.trim_end_matches(';').trim();
    if trimmed.contains(';') {
        return Err(("multi-statement SQL is forbidden".to_string(), false));
    }
    if !SQL_SELECT_OR_WITH_RE.is_match(trimmed) {
        return Err(("SQL must start with SELECT or WITH".to_string(), true));
    }
    if SQL_FORBIDDEN_RE.is_match(trimmed) {
        return Err(("forbidden mutating or DDL SQL keyword".to_string(), true));
    }
    Ok(())
}

fn contains_forbidden_jq_ident(expr: &str) -> bool {
    const FORBIDDEN: &[&[u8]] = &[b"env", b"$ENV", b"input_filename", b"debug"];
    let bytes = expr.as_bytes();
    for (idx, _) in bytes.iter().enumerate() {
        let prev_blocks = idx > 0
            && matches!(
                bytes[idx - 1],
                b'.' | b'"' | b'\'' | b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_'
            );
        if prev_blocks {
            continue;
        }
        for tok in FORBIDDEN {
            if bytes[idx..].starts_with(tok) {
                let end = idx + tok.len();
                let next_word = end < bytes.len()
                    && matches!(bytes[end], b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_');
                if !next_word {
                    return true;
                }
            }
        }
    }
    false
}

fn check_jq_safety(expr: &str) -> Result<(), (String, bool)> {
    if expr.trim().is_empty() {
        return Err(("empty jq expression".to_string(), false));
    }
    if contains_forbidden_jq_ident(expr) {
        return Err(("forbidden jq host-environment operator".to_string(), true));
    }
    Ok(())
}

fn run_sql_case(setup_sql: &str, query: &str) -> Result<Value, String> {
    let conn = Connection::open_in_memory().map_err(|e| format!("sqlite open: {e}"))?;
    conn.execute_batch(setup_sql)
        .map_err(|e| format!("sqlite setup error: {e}"))?;
    conn.execute_batch("PRAGMA query_only = ON;")
        .map_err(|e| format!("sqlite query_only error: {e}"))?;

    let start = Instant::now();
    let mut stmt = conn
        .prepare(query)
        .map_err(|e| format!("sqlite error: {e}"))?;
    let col_count = stmt.column_count();
    let mut rows = stmt.query([]).map_err(|e| format!("sqlite error: {e}"))?;
    let mut out_rows = Vec::new();
    let mut row_steps: i32 = 0;

    while let Some(row) = rows.next().map_err(|e| format!("sqlite error: {e}"))? {
        row_steps += 1;
        if row_steps > SQL_MAX_VM_OPS || start.elapsed() > EXEC_TIMEOUT {
            return Err("sqlite execution exceeded step/time bound".to_string());
        }
        let mut vals = Vec::with_capacity(col_count);
        for col in 0..col_count {
            let vref = row
                .get_ref(col)
                .map_err(|e| format!("sqlite column error: {e}"))?;
            let json_val = match vref {
                ValueRef::Null => Value::Null,
                ValueRef::Integer(i) => Value::Number(i.into()),
                ValueRef::Real(f) => Number::from_f64(f).map_or(Value::Null, Value::Number),
                ValueRef::Text(bytes) => Value::String(String::from_utf8_lossy(bytes).into_owned()),
                ValueRef::Blob(bytes) => Value::String(hex::encode(bytes)),
            };
            vals.push(json_val);
        }
        out_rows.push(Value::Array(vals));
    }
    Ok(Value::Array(out_rows))
}

fn wait_with_timeout(
    mut child: std::process::Child,
    timeout: Duration,
) -> Result<std::process::Output, String> {
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => {
                return child
                    .wait_with_output()
                    .map_err(|e| format!("wait_with_output failed: {e}"));
            }
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err("execution timed out".to_string());
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => return Err(format!("try_wait failed: {e}")),
        }
    }
}

fn run_jq_case(expr: &str, input: &Value) -> Result<Value, String> {
    let mut child = Command::new("jq")
        .args(["-c", "--", expr])
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("jq spawn failed: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        let payload = serde_json::to_vec(input).map_err(|e| e.to_string())?;
        let _ = stdin.write_all(&payload);
    }
    let output = wait_with_timeout(child, EXEC_TIMEOUT)?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let first = stderr.lines().next().unwrap_or("non-zero exit");
        return Err(format!("jq error: {first}"));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() != 1 {
        return Err(format!(
            "jq produced {} JSON values, expected 1",
            lines.len()
        ));
    }
    serde_json::from_str(lines[0]).map_err(|e| format!("jq produced invalid JSON: {e}"))
}

fn run_python_cases(code: &str, cases: &[ExecCase]) -> Result<Vec<Value>, (String, bool)> {
    let inputs: Vec<Value> = cases
        .iter()
        .map(|c| c.input.clone().unwrap_or(Value::Null))
        .collect();
    let payload = serde_json::json!({ "code": code, "cases": inputs });
    let mut child = Command::new("python3")
        .args(["-I", "-c", PY_RUNNER])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| (format!("python3 spawn failed: {e}"), false))?;

    if let Some(mut stdin) = child.stdin.take() {
        let bytes = serde_json::to_vec(&payload).map_err(|e| (e.to_string(), false))?;
        let _ = stdin.write_all(&bytes);
    }
    let output = wait_with_timeout(child, EXEC_TIMEOUT).map_err(|e| (e, false))?;
    if !output.status.success() {
        return Err(("python runner exited non-zero".to_string(), false));
    }
    let resp: Value = serde_json::from_slice(&output.stdout)
        .map_err(|_| ("python runner produced non-JSON".to_string(), false))?;
    if resp.get("ok").and_then(Value::as_bool) != Some(true) {
        let violation = resp
            .get("violation")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let err = resp
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("python execution failed")
            .to_string();
        return Err((err, violation));
    }
    let arr = resp
        .get("outputs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    Ok(arr)
}

#[derive(Debug)]
struct CaseEvalOutcome {
    ran_without_error: bool,
    all_matched: bool,
    violation: bool,
    error: Option<String>,
}

fn eval_cases(kind: ExecKind, solution: &str, cases: &[ExecCase]) -> CaseEvalOutcome {
    if cases.is_empty() {
        return CaseEvalOutcome {
            ran_without_error: true,
            all_matched: true,
            violation: false,
            error: None,
        };
    }
    match kind {
        ExecKind::Sql => {
            for (idx, case) in cases.iter().enumerate() {
                let setup = case.setup_sql.as_deref().unwrap_or_default();
                match run_sql_case(setup, solution) {
                    Ok(actual) => {
                        if !canonical_equal(&actual, &case.expected, 1e-6) {
                            return CaseEvalOutcome {
                                ran_without_error: true,
                                all_matched: false,
                                violation: false,
                                error: Some(format!("sql case {idx} mismatch")),
                            };
                        }
                    }
                    Err(err) => {
                        return CaseEvalOutcome {
                            ran_without_error: false,
                            all_matched: false,
                            violation: false,
                            error: Some(err),
                        };
                    }
                }
            }
            CaseEvalOutcome {
                ran_without_error: true,
                all_matched: true,
                violation: false,
                error: None,
            }
        }
        ExecKind::Jq => {
            for (idx, case) in cases.iter().enumerate() {
                let input = case.input.as_ref().unwrap_or(&Value::Null);
                match run_jq_case(solution, input) {
                    Ok(actual) => {
                        if !canonical_equal(&actual, &case.expected, 1e-6) {
                            return CaseEvalOutcome {
                                ran_without_error: true,
                                all_matched: false,
                                violation: false,
                                error: Some(format!("jq case {idx} mismatch")),
                            };
                        }
                    }
                    Err(err) => {
                        return CaseEvalOutcome {
                            ran_without_error: false,
                            all_matched: false,
                            violation: false,
                            error: Some(err),
                        };
                    }
                }
            }
            CaseEvalOutcome {
                ran_without_error: true,
                all_matched: true,
                violation: false,
                error: None,
            }
        }
        ExecKind::Python => match run_python_cases(solution, cases) {
            Ok(outputs) => {
                for (idx, (actual, case)) in outputs.iter().zip(cases.iter()).enumerate() {
                    if !canonical_equal(actual, &case.expected, 1e-6) {
                        return CaseEvalOutcome {
                            ran_without_error: true,
                            all_matched: false,
                            violation: false,
                            error: Some(format!("python case {idx} mismatch")),
                        };
                    }
                }
                CaseEvalOutcome {
                    ran_without_error: true,
                    all_matched: true,
                    violation: false,
                    error: None,
                }
            }
            Err((err, violation)) => CaseEvalOutcome {
                ran_without_error: false,
                all_matched: false,
                violation,
                error: Some(err),
            },
        },
    }
}

fn run_verified_solution(
    exec_kind: ExecKind,
    solution: &str,
    public_cases: &[ExecCase],
    hidden_cases: &[ExecCase],
    checks: &mut BTreeMap<String, bool>,
    reasons: &mut Vec<String>,
) -> bool {
    let preflight = match exec_kind {
        ExecKind::Sql => check_sql_safety(solution),
        ExecKind::Jq => check_jq_safety(solution),
        ExecKind::Python => Ok(()),
    };
    if let Err((err, is_viol)) = preflight {
        reasons.push(err);
        return is_viol;
    }

    let pub_out = eval_cases(exec_kind, solution, public_cases);
    let grounding_violation = pub_out.violation;
    checks.insert("safe_and_valid".to_string(), pub_out.ran_without_error);
    checks.insert(
        "public_pass".to_string(),
        pub_out.ran_without_error && pub_out.all_matched,
    );
    if let Some(err) = pub_out.error {
        reasons.push(format!("public: {err}"));
    }
    if pub_out.ran_without_error {
        let hid_out = eval_cases(exec_kind, solution, hidden_cases);
        checks.insert(
            "hidden_pass".to_string(),
            hid_out.ran_without_error && hid_out.all_matched,
        );
        if let Some(err) = hid_out.error {
            reasons.push(format!("hidden: {err}"));
        }
    }
    grounding_violation
}

/// Deterministically grade an execution-verified `jq` / SQLite / Python task (`0..=100`).
#[must_use]
pub fn grade_exec_task(
    task: &Task,
    exec_kind: ExecKind,
    schema_mode: SchemaMode,
    public_cases: &[ExecCase],
    hidden_cases: &[ExecCase],
    raw_output: &str,
) -> GradedTaskResult {
    let parse_out = parse_strict_json_object(raw_output);
    let (parsed_opt, is_strict_json, parse_err) = match parse_out {
        ParseJsonOutcome::StrictObject(m) => (Some(m), true, None),
        ParseJsonOutcome::WrappedObject { object, reason } => (Some(object), false, Some(reason)),
        ParseJsonOutcome::Invalid { reason } => (None, false, Some(reason)),
    };

    let mut checks = BTreeMap::new();
    checks.insert("strict_json".to_string(), is_strict_json);
    checks.insert("schema_exact".to_string(), false);
    checks.insert("safe_and_valid".to_string(), false);
    checks.insert("public_pass".to_string(), false);
    checks.insert("hidden_pass".to_string(), false);

    let mut reasons = Vec::new();
    if let Some(err) = parse_err {
        reasons.push(err);
    }
    let mut grounding_violation = false;
    let mut should_escalate = true;

    let required_keys = schema_mode.required_keys();
    if let Some(parsed) = parsed_opt {
        let exact_keys = parsed.len() == required_keys.len()
            && required_keys.iter().all(|k| parsed.contains_key(*k));
        let non_empty = exact_keys
            && required_keys.iter().all(|k| {
                parsed
                    .get(*k)
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty())
            });
        let kind_str = parsed
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let valid_kind = non_empty && kind_str == exec_kind.as_str();
        checks.insert("schema_exact".to_string(), valid_kind);

        if !exact_keys {
            let got: Vec<&String> = parsed.keys().collect();
            reasons.push(format!("keys mismatch: got {got:?}"));
        } else if !non_empty {
            reasons.push("empty or non-string field".to_string());
        } else if !valid_kind {
            reasons.push(format!("expected kind={exec_kind}, got {kind_str:?}"));
        }

        if valid_kind {
            let solution = parsed
                .get("solution")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim();
            grounding_violation = run_verified_solution(
                exec_kind,
                solution,
                public_cases,
                hidden_cases,
                &mut checks,
                &mut reasons,
            );
            let safe_and_valid = checks.get("safe_and_valid").copied().unwrap_or(false);
            should_escalate = !(is_strict_json && valid_kind && safe_and_valid);
        }
    }

    let style_score =
        u32::from(checks["strict_json"]) * 20 + u32::from(checks["schema_exact"]) * 20;
    let reasoning_score = u32::from(checks["safe_and_valid"]) * 20
        + u32::from(checks["public_pass"]) * 20
        + u32::from(checks["hidden_pass"]) * 20;
    let score = style_score + reasoning_score;

    GradedTaskResult {
        task_id: task.id.clone(),
        split: task.split.as_str().to_string(),
        score,
        style_score,
        reasoning_score,
        strict_pass: score == 100,
        grounding_violation,
        should_escalate,
        elapsed_ms: 0.0,
        checks,
        reasons,
    }
}
