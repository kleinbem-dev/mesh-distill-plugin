//! Integration tests for `distill-core`.

use std::fs;

use distill_core::{
    DraftRecovery, GradeVerdict, JobError, JobPhase, JobSpec, JobStore, ParseJsonOutcome,
    PrepareOptions, VerificationMode, parse_strict_json_object, prepare_dataset,
};
use serde_json::json;
use tempfile::tempdir;

#[test]
fn strict_vs_fence_wrapped_json_is_distinguished() {
    let strict =
        parse_strict_json_object(r#"<think>plan</think> {"kind":"sql","solution":"SELECT 1"}"#);
    assert!(matches!(strict, ParseJsonOutcome::StrictObject(_)));

    let wrapped =
        parse_strict_json_object("```json\n{\"kind\":\"sql\",\"solution\":\"SELECT 1\"}\n```");
    assert!(matches!(wrapped, ParseJsonOutcome::WrappedObject { .. }));
}

fn write_sample_fixture_files(tasks_path: &std::path::Path, capture_path: &std::path::Path) {
    let tasks = [
        json!({"id":"train-1","split":"train","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Count active nodes","public_cases":[],"hidden_cases":[]}),
        json!({"id":"eval-1","split":"eval","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Secret held-out eval query","public_cases":[],"hidden_cases":[]}),
    ];
    fs::write(
        tasks_path,
        tasks
            .iter()
            .map(|t| serde_json::to_string(t).expect("serialize fixture task"))
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .expect("write fixture tasks.jsonl");

    let captures = [
        json!({
            "synthesized": true,
            "messages": [{"role": "user", "content": "Count   active\nnodes"}],
            "drafts": [
                {"model": "qwen-14b", "text": "{\"kind\":\"sql\",\"plan\":\"p\",\"solution\":\"WRONG\"}"},
                {"model": "qwen-32b", "text": "```json\n{\"kind\":\"sql\",\"plan\":\"p\",\"solution\":\"SELECT COUNT(*) FROM nodes\"}\n```"}
            ],
            "final": {"role": "assistant", "content": "{\"kind\":\"sql\",\"plan\":\"p\",\"solution\":\"BAD\"}"}
        }),
        json!({
            "synthesized": true,
            "messages": [{"role": "user", "content": "Secret held-out eval query"}],
            "drafts": [{"model": "a", "text": "x"}, {"model": "b", "text": "y"}],
            "final": {"role": "assistant", "content": "{\"kind\":\"sql\",\"plan\":\"p\",\"solution\":\"SELECT COUNT(*) FROM nodes\"}"}
        }),
    ];
    fs::write(
        capture_path,
        captures
            .iter()
            .map(|c| serde_json::to_string(c).expect("serialize fixture capture"))
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .expect("write fixture captures.jsonl");
}

#[test]
fn prepare_recovers_verified_drafts_mines_dpo_and_blocks_leaks() {
    let dir = tempdir().expect("tempdir");
    let tasks_path = dir.path().join("tasks.jsonl");
    let capture_path = dir.path().join("secret-host-dir").join("moa-turns.jsonl");
    fs::create_dir_all(capture_path.parent().unwrap()).unwrap();
    write_sample_fixture_files(&tasks_path, &capture_path);

    let out_dir = dir.path().join("prepared");
    let opts = PrepareOptions {
        min_drafts: 2,
        verification: VerificationMode::RequireScore { min_score: 100 },
        draft_recovery: DraftRecovery::RecoverVerified,
    };

    let mut grader_calls = 0_usize;
    let manifest = prepare_dataset(
        &[capture_path],
        &tasks_path,
        &out_dir,
        &opts,
        |_task, raw| {
            grader_calls += 1;
            let parsed = parse_strict_json_object(raw);
            let (strict, obj_opt) = match parsed {
                ParseJsonOutcome::StrictObject(m) => (true, Some(m)),
                ParseJsonOutcome::WrappedObject { object, .. } => (false, Some(object)),
                ParseJsonOutcome::Invalid { .. } => (false, None),
            };
            let sol_ok = obj_opt
                .as_ref()
                .and_then(|m| m.get("solution"))
                .and_then(|v| v.as_str())
                == Some("SELECT COUNT(*) FROM nodes");
            let style = if strict { 20 } else { 0 } + if obj_opt.is_some() { 20 } else { 0 };
            let rea = if sol_ok { 60 } else { 20 };
            GradeVerdict {
                score: style + rea,
                style_score: style,
                reasoning_score: rea,
                strict_pass: style + rea == 100,
                schema_exact: obj_opt.is_some(),
                grounding_violation: false,
            }
        },
    )
    .unwrap();

    assert!(grader_calls >= 3, "expected stateful FnMut grader to run");
    assert_eq!(manifest.stats.kept_examples, 1);
    assert_eq!(manifest.stats.kept_recovered_drafts, 1);
    assert_eq!(manifest.stats.kept_dpo_pairs, 1);
    assert_eq!(manifest.stats.skipped_eval_or_control_leak, 1);
    assert_eq!(manifest.capture_files, vec!["moa-turns.jsonl"]);
}

#[test]
fn job_store_persists_atomically_and_blocks_terminal_reentry() {
    let dir = tempdir().expect("tempdir");
    let store = JobStore::open(dir.path().join("jobs")).unwrap();
    let rec = store
        .plan(JobSpec::new(
            "Qwen/Qwen3-4B".to_string(),
            dir.path().join("train_sft.jsonl"),
            dir.path().join("out"),
        ))
        .unwrap();

    let preempted = store
        .transition(
            &rec.id,
            JobPhase::Preempted,
            Some("incoming inference".into()),
        )
        .unwrap();
    assert_eq!(preempted.preempt_count, 1);

    store
        .transition(&rec.id, JobPhase::Succeeded, Some("done".into()))
        .unwrap();
    let err = store
        .transition(&rec.id, JobPhase::RunningSft, None)
        .unwrap_err();
    assert!(matches!(err, JobError::InvalidTransition { .. }));
}
