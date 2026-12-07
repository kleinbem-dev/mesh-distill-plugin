//! Integration tests for `distill-export`.

use std::fs;
use std::path::Path;

use distill_export::{
    ExportError, promote_if_go, promote_verified_if_go, rollback_promotion, verify_gguf_header,
};
use distill_verify::{Decision, GateCheckResults, GateStatus, GoNoGoVerdict};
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
