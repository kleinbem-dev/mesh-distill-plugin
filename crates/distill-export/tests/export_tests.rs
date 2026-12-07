//! Integration tests for `distill-export`.

use std::fs;
use std::path::Path;

use distill_export::{ExportError, promote_if_go, rollback_promotion, verify_gguf_header};
use distill_verify::{Decision, GateCheckResults, GateStatus, GoNoGoVerdict};
use tempfile::tempdir;

fn write_minimal_gguf_v3(path: &Path, tensor_count: u64, payload_tag: &[u8]) {
    let mut bytes = Vec::with_capacity(24 + payload_tag.len());
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3_u32.to_le_bytes());
    bytes.extend_from_slice(&tensor_count.to_le_bytes());
    bytes.extend_from_slice(&12_u64.to_le_bytes());
    bytes.extend_from_slice(payload_tag);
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
fn promote_blocks_no_go_and_corrupt_gguf_and_supports_atomic_rollback() {
    let dir = tempdir().expect("tempdir");
    let bad_gguf = dir.path().join("corrupt.gguf");
    fs::write(&bad_gguf, b"not-a-gguf").unwrap();
    let v1_gguf = dir.path().join("m1.gguf");
    let v2_gguf = dir.path().join("m2.gguf");
    write_minimal_gguf_v3(&v1_gguf, 399, b"v1");
    write_minimal_gguf_v3(&v2_gguf, 399, b"v2");
    let slot_dir = dir.path().join("slot");

    let hdr = verify_gguf_header(&v1_gguf).unwrap();
    assert_eq!(hdr.version, 3);
    assert_eq!(hdr.tensor_count, 399);

    let corrupt = promote_if_go(&bad_gguf, &dummy_verdict(Decision::Go), &slot_dir);
    assert!(matches!(corrupt, Err(ExportError::InvalidGguf { .. })));

    let rejected = promote_if_go(&v1_gguf, &dummy_verdict(Decision::NoGo), &slot_dir);
    assert!(matches!(rejected, Err(ExportError::GateRejected)));

    let first = promote_if_go(&v1_gguf, &dummy_verdict(Decision::Go), &slot_dir).unwrap();
    assert_eq!(first.active_gguf, v1_gguf);
    assert!(first.previous_gguf.is_none());

    let second = promote_if_go(&v2_gguf, &dummy_verdict(Decision::Go), &slot_dir).unwrap();
    assert_eq!(second.active_gguf, v2_gguf);
    assert_eq!(second.previous_gguf.as_deref(), Some(v1_gguf.as_path()));

    let rolled_back = rollback_promotion(&slot_dir).unwrap();
    assert_eq!(rolled_back.active_gguf, v1_gguf);
}
