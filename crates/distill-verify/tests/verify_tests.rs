//! Integration tests for `distill-verify`.

use std::collections::BTreeMap;

use distill_core::{ExecCase, ExecKind, SchemaMode, Split, Task, TaskSpec};
use distill_verify::{Decision, GateThresholds, SplitSummary, evaluate_go_no_go, grade_task};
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
}
