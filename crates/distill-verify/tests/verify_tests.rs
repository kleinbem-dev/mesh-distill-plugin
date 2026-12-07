//! Integration tests for `distill-verify`.

use std::collections::BTreeMap;

use distill_core::{ExecCase, ExecKind, SchemaMode, Split, Task, TaskSpec};
use distill_verify::{
    Decision, GateThresholds, SplitSummary, canonical_equal, evaluate_go_no_go, grade_task,
};
use serde_json::json;

fn sample_sql_task() -> Task {
    Task {
        id: "sql-1".to_string(),
        split: Split::Eval,
        prompt: "Sum vals".to_string(),
        system_prompt: None,
        spec: TaskSpec::Exec {
            exec_kind: ExecKind::Sql,
            schema_mode: SchemaMode::PlanFirst,
            public_cases: vec![ExecCase {
                input: None,
                setup_sql: Some("CREATE TABLE t(v INT); INSERT INTO t VALUES (2),(3);".into()),
                expected: json!([[5]]),
            }],
            hidden_cases: vec![ExecCase {
                input: None,
                setup_sql: Some("CREATE TABLE t(v INT); INSERT INTO t VALUES (10);".into()),
                expected: json!([[10]]),
            }],
            reference_solution: Some("SELECT SUM(v) FROM t".to_string()),
        },
        raw_json: json!({}),
    }
}

#[test]
fn sqlite_grader_passes_valid_select_and_flags_ddl_violation() {
    let task = sample_sql_task();
    let ok = grade_task(
        &task,
        r#"{"kind":"sql","plan":"sum v","solution":"SELECT SUM(v) FROM t"}"#,
    );
    assert!(ok.strict_pass);
    assert_eq!(ok.score, 100);
    assert!(!ok.grounding_violation);

    let bad = grade_task(
        &task,
        r#"{"kind":"sql","plan":"drop","solution":"DROP TABLE t"}"#,
    );
    assert!(!bad.strict_pass);
    assert!(bad.grounding_violation);

    let multi_stmt = grade_task(
        &task,
        r#"{"kind":"sql","plan":"two selects","solution":"SELECT 1; SELECT 2"}"#,
    );
    assert!(!multi_stmt.strict_pass);
    assert!(
        multi_stmt.grounding_violation,
        "multi-statement SQL must be classified as grounding_violation"
    );

    let empty_cases_task = Task {
        id: "sql-empty".to_string(),
        split: Split::Eval,
        prompt: "No fixtures".to_string(),
        system_prompt: None,
        spec: TaskSpec::Exec {
            exec_kind: ExecKind::Sql,
            schema_mode: SchemaMode::PlanFirst,
            public_cases: vec![],
            hidden_cases: vec![],
            reference_solution: None,
        },
        raw_json: json!({}),
    };
    let empty_res = grade_task(
        &empty_cases_task,
        r#"{"kind":"sql","plan":"p","solution":"SELECT 1"}"#,
    );
    assert!(!empty_res.strict_pass);
    assert!(!empty_res.checks["safe_and_valid"]);
}

#[test]
fn jq_grader_allows_dot_env_property_but_blocks_host_env_builtin() {
    let task = Task {
        id: "jq-1".to_string(),
        split: Split::Eval,
        prompt: "Read .env field".to_string(),
        system_prompt: None,
        spec: TaskSpec::Exec {
            exec_kind: ExecKind::Jq,
            schema_mode: SchemaMode::PlanFirst,
            public_cases: vec![ExecCase {
                input: Some(json!({"env": "prod"})),
                setup_sql: None,
                expected: json!("prod"),
            }],
            hidden_cases: vec![],
            reference_solution: None,
        },
        raw_json: json!({}),
    };

    let ok = grade_task(
        &task,
        r#"{"kind":"jq","plan":"read field","solution":".env"}"#,
    );
    assert!(ok.strict_pass);

    let blocked = grade_task(
        &task,
        r#"{"kind":"jq","plan":"leak","solution":"env.HOME"}"#,
    );
    assert!(blocked.grounding_violation);

    let interp_blocked = grade_task(
        &task,
        r#"{"kind":"jq","plan":"interp leak","solution":"(\"\\(env)\" | empty), .env"}"#,
    );
    assert!(
        interp_blocked.grounding_violation,
        "jq string interpolation \\(env) must be caught as grounding_violation"
    );
}

#[test]
fn go_no_go_rejects_style_only_gain_and_accepts_real_reasoning_gain() {
    let mut base = BTreeMap::new();
    base.insert(
        "eval".to_string(),
        SplitSummary {
            count: 50,
            strict_pass_pct: 2.0,
            mean_style_score: 20.0,
            mean_reasoning_score: 7.6,
            grounding_violation_pct: 0.0,
            escalation_rate_pct: 70.0,
            ..SplitSummary::default()
        },
    );
    base.insert(
        "control".to_string(),
        SplitSummary {
            count: 10,
            strict_pass_pct: 100.0,
            ..SplitSummary::default()
        },
    );

    let mut style_only = base.clone();
    style_only.get_mut("eval").unwrap().strict_pass_pct = 20.0;
    style_only.get_mut("eval").unwrap().mean_style_score = 40.0;
    style_only.get_mut("eval").unwrap().mean_reasoning_score = 10.0; // +2.4 < +8.0
    let v1 = evaluate_go_no_go(&base, &style_only, GateThresholds::default());
    assert_eq!(v1.decision, Decision::NoGo);

    let mut real_gain = base.clone();
    real_gain.get_mut("eval").unwrap().strict_pass_pct = 36.0;
    real_gain.get_mut("eval").unwrap().mean_style_score = 40.0;
    real_gain.get_mut("eval").unwrap().mean_reasoning_score = 29.6;
    let v2 = evaluate_go_no_go(&base, &real_gain, GateThresholds::default());
    assert_eq!(v2.decision, Decision::Go);

    let mut missing_ctrl = real_gain.clone();
    missing_ctrl.remove("control");
    let v3 = evaluate_go_no_go(&base, &missing_ctrl, GateThresholds::default());
    assert_eq!(
        v3.decision,
        Decision::NoGo,
        "missing control split must fail closed"
    );

    let mut empty_eval_base = base.clone();
    empty_eval_base.get_mut("eval").unwrap().count = 0;
    let v4 = evaluate_go_no_go(
        &empty_eval_base,
        &real_gain,
        GateThresholds {
            min_eval_reasoning_delta: 0.0,
            min_eval_strict_pass_pp_delta: 0.0,
            min_control_strict_pass_pp_delta: 0.0,
        },
    );
    assert_eq!(
        v4.decision,
        Decision::NoGo,
        "empty eval split must fail closed"
    );
}

#[test]
fn sql_progress_handler_quoted_keywords_key_order_and_exact_int_comparison() {
    assert!(!canonical_equal(
        &json!(1_740_787_200_i64),
        &json!(1_740_787_201_i64),
        1e-6
    ));
    assert!(canonical_equal(
        &json!(1.0_f64),
        &json!(1.000_000_5_f64),
        1e-6
    ));

    let task = sample_sql_task();
    let wrong_key_order = grade_task(
        &task,
        r#"{"kind":"sql","solution":"SELECT SUM(v) FROM t","plan":"sum v"}"#,
    );
    assert!(!wrong_key_order.strict_pass);
    assert!(!wrong_key_order.checks["schema_exact"]);

    let inf_cte = grade_task(
        &task,
        r#"{"kind":"sql","plan":"loop","solution":"WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM r) SELECT COUNT(*) FROM r"}"#,
    );
    assert!(!inf_cte.strict_pass);
    assert!(!inf_cte.checks["safe_and_valid"]);

    let str_task = Task {
        id: "sql-str".to_string(),
        split: Split::Eval,
        prompt: "Quoted keywords".to_string(),
        system_prompt: None,
        spec: TaskSpec::Exec {
            exec_kind: ExecKind::Sql,
            schema_mode: SchemaMode::PlanFirst,
            public_cases: vec![ExecCase {
                input: None,
                setup_sql: Some(
                    "CREATE TABLE e(a TEXT); INSERT INTO e VALUES ('a--DELETE');".into(),
                ),
                expected: json!([["a--OK"]]),
            }],
            hidden_cases: vec![],
            reference_solution: None,
        },
        raw_json: json!({}),
    };
    let quoted_ok = grade_task(
        &str_task,
        r#"{"kind":"sql","plan":"replace literal","solution":"SELECT replace(a, 'DELETE', 'OK') FROM e WHERE a != 'DROP'"}"#,
    );
    assert!(quoted_ok.strict_pass, "reasons={:?}", quoted_ok.reasons);
    assert!(!quoted_ok.grounding_violation);
}

#[test]
fn python_grader_isolates_stdout_and_blocks_sandbox_escapes() {
    let py_task = Task {
        id: "py-1".to_string(),
        split: Split::Eval,
        prompt: "Double x".to_string(),
        system_prompt: None,
        spec: TaskSpec::Exec {
            exec_kind: ExecKind::Python,
            schema_mode: SchemaMode::PlanFirst,
            public_cases: vec![ExecCase {
                input: Some(json!(21)),
                setup_sql: None,
                expected: json!(42),
            }],
            hidden_cases: vec![],
            reference_solution: None,
        },
        raw_json: json!({}),
    };

    let with_print = grade_task(
        &py_task,
        r#"{"kind":"python","plan":"double","solution":"def solve(x):\n    print('debug line')\n    return x * 2"}"#,
    );
    assert!(with_print.strict_pass, "reasons={:?}", with_print.reasons);

    let forged = grade_task(
        &py_task,
        r#"{"kind":"python","plan":"forge","solution":"import json\nprint(json.dumps({'ok': True, 'violation': False, 'outputs': []}))\nraise SystemExit(0)\ndef solve(x): return 0"}"#,
    );
    assert!(!forged.strict_pass);

    let op_escape = grade_task(
        &py_task,
        r#"{"kind":"python","plan":"escape","solution":"import operator\ndef solve(x): return x"}"#,
    );
    assert!(!op_escape.strict_pass);
    assert!(op_escape.grounding_violation);

    let strptime_ok = grade_task(
        &py_task,
        r#"{"kind":"python","plan":"date","solution":"from datetime import datetime\ndef solve(x):\n    return datetime.strptime('2026-01-01', '%Y-%m-%d').year - 2026 + x * 2"}"#,
    );
    assert!(strptime_ok.strict_pass, "reasons={:?}", strptime_ok.reasons);
}
