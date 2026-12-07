//! Integration tests for `distill-export`.

use std::fs;
use std::path::Path;

use distill_export::{
    DatasetStageSpec, ExportBackend, ExportError, ModelStageSpec, build_export_plan, promote_if_go,
    promote_verified_if_go, rollback_promotion, stage_dataset_repo, stage_model_repo,
    verify_gguf_header,
};
use distill_verify::{Decision, GateCheckResults, GateStatus, GoNoGoVerdict};
use serde_json::json;
use tempfile::tempdir;

fn write_minimal_gguf_v3(path: &Path, payload_tag: &[u8]) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u64.to_le_bytes());
    bytes.extend_from_slice(&1_u64.to_le_bytes());

    let key = b"general.name";
    bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
    bytes.extend_from_slice(key);
    bytes.extend_from_slice(&8_u32.to_le_bytes());
    bytes.extend_from_slice(&(payload_tag.len() as u64).to_le_bytes());
    bytes.extend_from_slice(payload_tag);

    let tname = b"weight";
    bytes.extend_from_slice(&(tname.len() as u64).to_le_bytes());
    bytes.extend_from_slice(tname);
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u64.to_le_bytes());
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    bytes.extend_from_slice(&0_u64.to_le_bytes());

    while !bytes.len().is_multiple_of(32) {
        bytes.push(0);
    }
    bytes.extend_from_slice(&1.0_f32.to_le_bytes());
    fs::write(path, bytes).expect("write synthetic gguf");
}

fn dummy_verdict(decision: Decision) -> GoNoGoVerdict {
    let st = GateStatus::from(decision == Decision::Go);
    GoNoGoVerdict {
        decision,
        eval_reasoning_delta: 22.0,
        eval_style_delta: 0.0,
        eval_strict_pass_pp_delta: 34.0,
        eval_grounding_violation_pp_delta: 0.0,
        eval_escalation_pp_delta: -42.0,
        control_strict_pass_pp_delta: 0.0,
        gates: GateCheckResults {
            reasoning_gain: st,
            strict_pass_gain: st,
            no_control_regression: GateStatus::Pass,
            no_grounding_regression: GateStatus::Pass,
        },
    }
}

#[test]
fn promote_blocks_no_go_truncated_and_digest_mismatch_and_supports_atomic_rollback() {
    let dir = tempdir().expect("tempdir");
    let bad_gguf = dir.path().join("corrupt.gguf");
    fs::write(&bad_gguf, b"not-a-gguf").unwrap();

    let header_only_gguf = dir.path().join("header_only.gguf");
    let mut hdr_only = Vec::new();
    hdr_only.extend_from_slice(b"GGUF");
    hdr_only.extend_from_slice(&3_u32.to_le_bytes());
    hdr_only.extend_from_slice(&1_u64.to_le_bytes());
    hdr_only.extend_from_slice(&0_u64.to_le_bytes());
    fs::write(&header_only_gguf, hdr_only).unwrap();
    assert!(
        matches!(
            verify_gguf_header(&header_only_gguf),
            Err(ExportError::InvalidGguf { .. })
        ),
        "24-byte header-only truncated GGUF must be rejected"
    );

    let v1_gguf = dir.path().join("m1.gguf");
    let v2_gguf = dir.path().join("m2.gguf");
    write_minimal_gguf_v3(&v1_gguf, b"v1");
    write_minimal_gguf_v3(&v2_gguf, b"v2");
    let slot_dir = dir.path().join("slot");

    let hdr = verify_gguf_header(&v1_gguf).unwrap();
    assert_eq!(hdr.version, 3);
    assert_eq!(hdr.tensor_count, 1);

    let corrupt = promote_if_go(&bad_gguf, &dummy_verdict(Decision::Go), &slot_dir);
    assert!(matches!(corrupt, Err(ExportError::InvalidGguf { .. })));

    let rejected = promote_if_go(&v1_gguf, &dummy_verdict(Decision::NoGo), &slot_dir);
    assert!(matches!(rejected, Err(ExportError::GateRejected)));

    let canonical_v1 = fs::canonicalize(&v1_gguf).unwrap();
    let canonical_v2 = fs::canonicalize(&v2_gguf).unwrap();

    let first = promote_if_go(&v1_gguf, &dummy_verdict(Decision::Go), &slot_dir).unwrap();
    assert_eq!(first.active_gguf, canonical_v1);
    assert!(first.previous_gguf.is_none());

    let wrong_digest = promote_verified_if_go(
        &v2_gguf,
        &dummy_verdict(Decision::Go),
        Some(&first.active_sha256),
        &slot_dir,
    );
    assert!(matches!(
        wrong_digest,
        Err(ExportError::DigestMismatch { .. })
    ));

    let second = promote_if_go(&v2_gguf, &dummy_verdict(Decision::Go), &slot_dir).unwrap();
    assert_eq!(second.active_gguf, canonical_v2);
    assert_eq!(
        second.previous_gguf.as_deref(),
        Some(canonical_v1.as_path())
    );

    let repromoted = promote_if_go(&v2_gguf, &dummy_verdict(Decision::Go), &slot_dir).unwrap();
    assert_eq!(
        repromoted.previous_gguf.as_deref(),
        Some(canonical_v1.as_path()),
        "re-promoting the same path must preserve previous_gguf"
    );

    let rolled_back = rollback_promotion(&slot_dir).unwrap();
    assert_eq!(rolled_back.active_gguf, canonical_v1);

    // Truncated 2-element F32 tensor (needs 8 bytes, only 4 bytes written) must be rejected.
    let truncated_payload = dir.path().join("truncated_tensor.gguf");
    let mut trunc_bytes = Vec::new();
    trunc_bytes.extend_from_slice(b"GGUF");
    trunc_bytes.extend_from_slice(&3_u32.to_le_bytes());
    trunc_bytes.extend_from_slice(&1_u64.to_le_bytes());
    trunc_bytes.extend_from_slice(&0_u64.to_le_bytes());
    trunc_bytes.extend_from_slice(&1_u64.to_le_bytes());
    trunc_bytes.extend_from_slice(b"w");
    trunc_bytes.extend_from_slice(&1_u32.to_le_bytes());
    trunc_bytes.extend_from_slice(&2_u64.to_le_bytes()); // 2 F32 elements = 8 bytes required
    trunc_bytes.extend_from_slice(&0_u32.to_le_bytes());
    trunc_bytes.extend_from_slice(&0_u64.to_le_bytes());
    while !trunc_bytes.len().is_multiple_of(32) {
        trunc_bytes.push(0);
    }
    trunc_bytes.extend_from_slice(&1.0_f32.to_le_bytes()); // only 4 bytes!
    fs::write(&truncated_payload, &trunc_bytes).unwrap();
    assert!(matches!(
        verify_gguf_header(&truncated_payload),
        Err(ExportError::InvalidGguf { .. })
    ));

    // Retired GGML type ID 4 and unaligned rel_offset=4 must both be rejected.
    let retired_type = dir.path().join("retired_type.gguf");
    let mut ret_bytes = Vec::new();
    ret_bytes.extend_from_slice(b"GGUF");
    ret_bytes.extend_from_slice(&3_u32.to_le_bytes());
    ret_bytes.extend_from_slice(&1_u64.to_le_bytes());
    ret_bytes.extend_from_slice(&0_u64.to_le_bytes());
    ret_bytes.extend_from_slice(&1_u64.to_le_bytes());
    ret_bytes.extend_from_slice(b"w");
    ret_bytes.extend_from_slice(&1_u32.to_le_bytes());
    ret_bytes.extend_from_slice(&32_u64.to_le_bytes());
    ret_bytes.extend_from_slice(&4_u32.to_le_bytes()); // retired type 4
    ret_bytes.extend_from_slice(&0_u64.to_le_bytes());
    ret_bytes.resize(128, 0);
    fs::write(&retired_type, &ret_bytes).unwrap();
    assert!(matches!(
        verify_gguf_header(&retired_type),
        Err(ExportError::InvalidGguf { .. })
    ));
}

#[test]
fn stage_dataset_repo_sanitizes_host_paths_and_blocks_prompt_leaks() {
    let dir = tempdir().expect("tempdir");
    let tasks_path = dir.path().join("tasks.jsonl");
    fs::write(
        &tasks_path,
        concat!(
            r#"{"id":"t-1","split":"train","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Train query","public_cases":[],"hidden_cases":[]}"#,
            "\n",
            r#"{"id":"e-1","split":"eval","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Held-out secret eval query","public_cases":[],"hidden_cases":[]}"#,
            "\n",
            r#"{"id":"c-1","split":"control","prompt":"Plain control","answer_any":["ok"]}"#,
            "\n",
        ),
    )
    .unwrap();

    let prep = dir.path().join("prepared");
    fs::create_dir_all(&prep).unwrap();
    for name in ["train_provenance.jsonl", "train_sft.jsonl"] {
        fs::write(
            prep.join(name),
            r#"{"messages":[{"role":"user","content":"Train query"},{"role":"assistant","content":"ok"}]}"#,
        )
        .unwrap();
    }
    fs::write(
        prep.join("train_dpo.jsonl"),
        r#"{"prompt_messages":[{"role":"user","content":"Train query"}],"chosen":"a","rejected":"b"}"#,
    )
    .unwrap();
    fs::write(
        prep.join("manifest.json"),
        serde_json::to_string_pretty(&json!({
            "capture_files": [r"C:\Users\alice\secret\moa-turns.jsonl", "/home/bob/moa-2.jsonl"],
            "tasks_file": "/private/host/tasks.jsonl",
            "stats": {"kept_examples": 1, "kept_dpo_pairs": 1},
            "outputs": {"train_sft": "/private/train_sft.jsonl"}
        }))
        .unwrap(),
    )
    .unwrap();

    let base_rep = dir.path().join("base.json");
    fs::write(
        &base_rep,
        serde_json::to_string(&json!({
            "model": "Qwen3-4B-Base",
            "summary": {"eval": {"count": 1, "strict_pass_pct": 0.0}, "control": {"count": 1, "strict_pass_pct": 100.0}},
            "results": [{"task_id": "e-1", "split": "eval", "score": 20, "style_score": 20, "reasoning_score": 0, "strict_pass": false, "grounding_violation": false, "should_escalate": true, "elapsed_ms": 10.0, "checks": {}, "reasons": []}]
        }))
        .unwrap(),
    )
    .unwrap();

    let ds_out = stage_dataset_repo(&DatasetStageSpec {
        prepared_dir: prep.clone(),
        tasks_path: tasks_path.clone(),
        eval_reports: vec![("base".to_string(), base_rep)],
        out_dir: dir.path().join("hf-ds"),
        repo_id: "kleinbem/test-ds".to_string(),
        source_repo_url: "https://example.invalid/repo".to_string(),
        domain_summary: None,
        capture_note: Some("Synthetic test note.".to_string()),
    })
    .unwrap();
    let staged_manifest = fs::read_to_string(ds_out.join("manifest.json")).unwrap();
    assert!(!staged_manifest.contains("alice") && !staged_manifest.contains("bob"));
    assert!(ds_out.join("raw/eval_runs.jsonl").is_file());

    fs::write(
        prep.join("train_sft.jsonl"),
        r#"{"messages":[{"role":"user","content":"Held-out   secret\neval query"}]}"#,
    )
    .unwrap();
    let leak_res = stage_dataset_repo(&DatasetStageSpec {
        prepared_dir: prep,
        tasks_path,
        eval_reports: Vec::new(),
        out_dir: dir.path().join("hf-ds-leak"),
        repo_id: "kleinbem/test-ds".to_string(),
        source_repo_url: "https://example.invalid/repo".to_string(),
        domain_summary: None,
        capture_note: None,
    });
    assert!(matches!(leak_res, Err(ExportError::PromptLeak { .. })));
}

#[test]
fn stage_model_repo_scrubs_urls_and_excludes_pickle_files() {
    let dir = tempdir().expect("tempdir");
    let plan = build_export_plan(
        "Qwen/Qwen3-4B",
        Some("rev123".to_string()),
        &dir.path().join("adapter"),
        &dir.path().join("work"),
        "Q4_K_M",
        None,
        &ExportBackend::default(),
    );
    assert!(plan.convert_cmd.iter().any(|a| a == "convert"));
    assert!(plan.quantize_cmd.iter().any(|a| a == "skippy-abi"));

    let base_rep = dir.path().join("base.json");
    let tuned_rep = dir.path().join("tuned.json");
    fs::write(
        &base_rep,
        serde_json::to_string(&json!({
            "model": "/home/secret/models/Qwen3-4B-Base.gguf",
            "base_url": "http://192.168.1.50:9338/v1",
            "tasks_file": r"C:\secret\tasks.jsonl",
            "summary": {"eval": {"count": 1, "strict_pass_pct": 0.0, "mean_reasoning_score": 0.0}, "control": {"count": 1, "strict_pass_pct": 100.0}},
            "results": []
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        &tuned_rep,
        serde_json::to_string(&json!({
            "model": "Qwen3-4B-Distill",
            "base_url": "http://127.0.0.1:9338/v1",
            "tasks_file": "/secret/tasks.jsonl",
            "summary": {"eval": {"count": 1, "strict_pass_pct": 100.0, "mean_reasoning_score": 60.0}, "control": {"count": 1, "strict_pass_pct": 100.0}},
            "results": []
        }))
        .unwrap(),
    )
    .unwrap();

    let adapter_in = dir.path().join("adapter_in");
    fs::create_dir_all(&adapter_in).unwrap();
    fs::write(adapter_in.join("adapter_model.safetensors"), b"safe").unwrap();
    fs::write(adapter_in.join("pytorch_model.bin"), b"pickle").unwrap();
    let model_out = stage_model_repo(&ModelStageSpec {
        base_report: base_rep,
        tuned_report: tuned_rep,
        teacher_report: None,
        run_config_path: None,
        dpo_config_path: None,
        adapter_dir: Some(adapter_in),
        quant_gguf_name: "model-Q4_K_M.gguf".to_string(),
        quant_gguf_sha256: Some("deadbeef".to_string()),
        quant_gguf_bytes: Some(1024),
        export_method: None,
        out_dir: dir.path().join("hf-model"),
        repo_id: "kleinbem/test-model".to_string(),
        base_model: "Qwen/Qwen3-4B".to_string(),
        dataset_repo_id: "kleinbem/test-ds".to_string(),
        source_repo_url: "https://example.invalid/repo".to_string(),
    })
    .unwrap();
    assert!(
        model_out
            .join("adapter/adapter_model.safetensors")
            .is_file()
    );
    assert!(!model_out.join("adapter/pytorch_model.bin").exists());
    let clean_base = fs::read_to_string(model_out.join("eval-base.json")).unwrap();
    assert!(!clean_base.contains("192.168.1.50") && !clean_base.contains("/home/secret"));
}
