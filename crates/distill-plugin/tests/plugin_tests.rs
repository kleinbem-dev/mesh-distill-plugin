//! Integration tests for `mesh-distill` plugin manifest and `TrainerSupervisor` preemption.

use std::fs;

use distill_core::{JobPhase, JobSpec, JobStore};
use mesh_distill::cli::PluginArgs;
use mesh_distill::mesh_adapter::{
    DEFAULT_PLUGIN_NAME, ObservationHandle, build_manifest, build_plugin,
};
use mesh_distill::supervisor::{PreemptPolicy, SupervisorError, TrainerSupervisor};
use mesh_llm_plugin::{Plugin, proto};
use tempfile::tempdir;

#[test]
fn manifest_declares_model_trainer_observation_status_and_operations() {
    let store_dir = tempdir().unwrap();
    let store = JobStore::open(store_dir.path().join("jobs")).unwrap();
    let args = PluginArgs {
        jobs_dir: store_dir.path().join("jobs"),
        worker_python: "python3".into(),
        worker_script: "workers/cuda-qlora/worker.py".into(),
        mesh_llm: "mesh-llm".to_string(),
        no_preempt: false,
    };
    let sup = TrainerSupervisor::new(
        store,
        args.worker_python.clone(),
        args.worker_script.clone(),
        PreemptPolicy::PreemptOnInference,
    );
    let obs_handle = ObservationHandle::default();
    let plugin = build_plugin(&args, sup, &obs_handle);
    let manifest = plugin.manifest().expect("manifest");

    assert!(
        manifest
            .capabilities
            .iter()
            .any(|c| c == "model-trainer.v1")
    );
    assert!(manifest.inference_observation.is_some());
    assert!(manifest.plugin_status.is_some());
    let schema = manifest.config_schema.as_ref().expect("config_schema");
    assert!(
        schema
            .settings
            .iter()
            .any(|s| s.key == "preempt_on_inference")
    );
    for op in [
        "status",
        "check",
        "prepare",
        "plan_job",
        "run_job",
        "cancel_job",
        "compare",
    ] {
        assert!(
            manifest.operations.iter().any(|o| o.name == op),
            "missing operation {op}"
        );
    }

    let standalone = build_manifest(DEFAULT_PLUGIN_NAME);
    assert!(
        standalone
            .capabilities
            .iter()
            .any(|c| c == "model-trainer.v1")
    );
}

#[tokio::test]
async fn supervisor_preempts_worker_on_inference_start_and_blocks_until_ended() {
    let dir = tempdir().unwrap();
    let dummy_worker = dir.path().join("sleep_worker.py");
    fs::write(
        &dummy_worker,
        "import sys, time\nsys.stdin.readline()\ntime.sleep(30)\n",
    )
    .unwrap();

    let store = JobStore::open(dir.path().join("jobs")).unwrap();
    let sup = TrainerSupervisor::new(
        store.clone(),
        "python3".into(),
        dummy_worker,
        PreemptPolicy::PreemptOnInference,
    );

    let planned = store
        .plan(JobSpec::new(
            "Qwen/Qwen3-4B".to_string(),
            dir.path().join("sft.jsonl"),
            dir.path().join("out"),
        ))
        .unwrap();

    let started_rec = sup.start_job(&planned.id).await.unwrap();
    assert_eq!(started_rec.phase, JobPhase::RunningSft);
    assert_eq!(sup.status().await.active_job_id, Some(planned.id.clone()));

    // Simulate incoming local inference via local_inference_observation.v1.
    let start_batch = proto::InferenceObservationBatch {
        host_generation: 1,
        watermark_unix_ns: 1_000_000,
        loss: None,
        resync: None,
        events: vec![proto::InferenceObservationEvent {
            sequence: 1,
            at_unix_ns: 1_000_000,
            execution_id: 42,
            kind: Some(proto::inference_observation_event::Kind::Started(
                proto::InferenceExecutionStarted {
                    model: "Qwen3-4B".to_string(),
                    operation: proto::InferenceOperation::ChatCompletion as i32,
                    streaming: true,
                },
            )),
        }],
    };
    sup.apply_observation_batch(start_batch).await;

    let st_after = sup.status().await;
    assert!(st_after.active_job_id.is_none());
    assert_eq!(st_after.preemptions_total, 1);
    assert_eq!(st_after.active_inference_count, 1);
    assert!(!st_after.idle_gpu);

    let after_preempt = store.load(&planned.id).unwrap();
    assert_eq!(after_preempt.phase, JobPhase::Preempted);
    assert_eq!(after_preempt.preempt_count, 1);

    // Admission must be denied while execution_id=42 is still running.
    let denied = sup.start_job(&planned.id).await.unwrap_err();
    assert!(
        matches!(
            denied,
            SupervisorError::AdmissionDenied {
                active_inferences: 1
            }
        ),
        "unexpected error: {denied:?}"
    );

    // Once execution_id=42 ends, GPU returns to idle.
    let end_batch = proto::InferenceObservationBatch {
        host_generation: 1,
        watermark_unix_ns: 2_000_000,
        loss: None,
        resync: None,
        events: vec![proto::InferenceObservationEvent {
            sequence: 2,
            at_unix_ns: 2_000_000,
            execution_id: 42,
            kind: Some(proto::inference_observation_event::Kind::Ended(
                proto::InferenceExecutionEnded {
                    outcome: proto::InferenceExecutionOutcome::Completed as i32,
                },
            )),
        }],
    };
    sup.apply_observation_batch(end_batch).await;
    assert!(sup.status().await.idle_gpu);
}
