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

async fn wait_for_pid_file(path: &std::path::Path) -> String {
    for _ in 0..50 {
        if let Ok(raw) = fs::read_to_string(path)
            && !raw.trim().is_empty()
        {
            return raw.trim().to_string();
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    panic!("worker failed to spawn descendant and record PID");
}

async fn assert_pid_terminated(pid: &str) {
    for _ in 0..30 {
        let alive = std::process::Command::new("python3")
            .args([
                "-c",
                "import os, sys\ntry:\n    os.kill(int(sys.argv[1]), 0)\n    sys.exit(0)\nexcept ProcessLookupError:\n    sys.exit(1)",
                pid,
            ])
            .status()
            .expect("probe descendant pid")
            .success();
        if !alive {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    panic!("descendant PID {pid} survived process-group preemption");
}

#[tokio::test]
async fn supervisor_preempts_worker_on_inference_start_and_blocks_until_ended() {
    let dir = tempdir().unwrap();
    let child_pid_path = dir.path().join("descendant.pid");
    let dummy_worker = dir.path().join("sleep_worker.py");
    fs::write(
        &dummy_worker,
        format!(
            "import pathlib, subprocess, sys, time\n\
             sys.stdin.readline()\n\
             child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n\
             pathlib.Path({:?}).write_text(str(child.pid), encoding='utf-8')\n\
             time.sleep(30)\n",
            child_pid_path.display().to_string()
        ),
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

    let descendant_pid = wait_for_pid_file(&child_pid_path).await;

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

    assert_pid_terminated(&descendant_pid).await;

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

#[tokio::test]
async fn finished_worker_is_marked_succeeded_not_preempted_when_inference_arrives() {
    let dir = tempdir().unwrap();
    let ready_path = dir.path().join("fast_worker.ready");
    let lock_path = dir.path().join("fast_worker.lock");
    let fast_worker = dir.path().join("fast_worker.py");
    fs::write(
        &fast_worker,
        format!(
            "import fcntl, pathlib, sys\n\
             lock_fh = open({:?}, 'w', encoding='utf-8')\n\
             fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)\n\
             sys.stdin.readline()\n\
             pathlib.Path({:?}).write_text('ready', encoding='utf-8')\n",
            lock_path.display().to_string(),
            ready_path.display().to_string(),
        ),
    )
    .unwrap();

    let store = JobStore::open(dir.path().join("jobs")).unwrap();
    let sup = TrainerSupervisor::new(
        store.clone(),
        "python3".into(),
        fast_worker,
        PreemptPolicy::PreemptOnInference,
    );
    let planned = store
        .plan(JobSpec::new(
            "Qwen/Qwen3-4B".to_string(),
            dir.path().join("sft.jsonl"),
            dir.path().join("out"),
        ))
        .unwrap();
    sup.start_job(&planned.id).await.unwrap();
    let _ = wait_for_pid_file(&ready_path).await;
    // Kernel releases `LOCK_EX` in `do_exit()` only after the worker process has exited.
    let mut exited = false;
    for _ in 0..50 {
        let unlocked = std::process::Command::new("python3")
            .args([
                "-c",
                "import fcntl, sys\nf = open(sys.argv[1], 'w')\nfcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)",
                &lock_path.display().to_string(),
            ])
            .status()
            .expect("probe worker flock release")
            .success();
        if unlocked {
            exited = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert!(exited, "fast_worker must exit and release kernel flock");

    let start_batch = proto::InferenceObservationBatch {
        host_generation: 1,
        watermark_unix_ns: 1_000_000,
        loss: None,
        resync: None,
        events: vec![proto::InferenceObservationEvent {
            sequence: 1,
            at_unix_ns: 1_000_000,
            execution_id: 99,
            kind: Some(proto::inference_observation_event::Kind::Started(
                proto::InferenceExecutionStarted {
                    model: "Qwen3-4B".to_string(),
                    operation: proto::InferenceOperation::ChatCompletion as i32,
                    streaming: false,
                },
            )),
        }],
    };
    sup.apply_observation_batch(start_batch).await;

    let final_rec = store.load(&planned.id).unwrap();
    assert_eq!(final_rec.phase, JobPhase::Succeeded);
    assert_eq!(final_rec.preempt_count, 0);

    assert!(mesh_distill::eval_client::is_loopback_http(
        "http://localhost:9338/v1"
    ));
    assert!(mesh_distill::eval_client::is_loopback_http(
        "http://127.0.0.1:9338/v1"
    ));
    assert!(mesh_distill::eval_client::is_loopback_http(
        "http://[::1]:9338/v1"
    ));
    assert!(!mesh_distill::eval_client::is_loopback_http(
        "http://localhost.example.com/v1"
    ));
    assert!(!mesh_distill::eval_client::is_loopback_http(
        "http://127.0.0.1.example.com/v1"
    ));
}
