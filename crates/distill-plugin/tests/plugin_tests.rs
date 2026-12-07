//! Integration tests for `mesh-distill` manifest, `TrainerSupervisor` preemption, and framed host IPC.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use distill_core::{JobPhase, JobSpec, JobStore};
use mesh_distill::cli::{DEFAULT_WORKER_PYTHON, PluginArgs};
use mesh_distill::eval_client::{
    EvalClientError, GradeEndpointOptions, evaluate_endpoint, write_eval_report,
};
use mesh_distill::mesh_adapter::{
    DEFAULT_PLUGIN_NAME, ObservationHandle, build_manifest, build_plugin,
};
use mesh_distill::supervisor::{PreemptPolicy, SupervisorError, TrainerSupervisor};
use mesh_llm_plugin::{
    LocalStream, PROTOCOL_VERSION, Plugin, STARTUP_DISABLED_ERROR_CODE, bind_side_stream,
    host_capabilities, proto, read_envelope, write_envelope,
};
use serde_json::{Value, json};
use tempfile::tempdir;
use tokio::io::AsyncReadExt;
use tokio::net::TcpListener;
use tokio::process::{Child, Command};
use tokio::time::{sleep, timeout};
use uuid::Uuid;

fn probe_python3(candidate: &Path) -> bool {
    let Ok(mut child) = std::process::Command::new(candidate)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return false;
    };
    let deadline = Instant::now() + Duration::from_secs(2);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(_) => return false,
        }
    };
    if !status.success() {
        return false;
    }
    let mut out = String::new();
    if let Some(mut stdout) = child.stdout.take() {
        use std::io::Read;
        let _ = stdout.read_to_string(&mut out);
    }
    if let Some(mut stderr) = child.stderr.take() {
        use std::io::Read;
        let _ = stderr.read_to_string(&mut out);
    }
    out.lines()
        .any(|line| line.trim_start().starts_with("Python 3."))
}

static PYTHON_BIN: LazyLock<PathBuf> = LazyLock::new(|| {
    let candidates: &[&str] = &["python3", "python"];
    if let Some(path_os) = std::env::var_os("PATH") {
        let dirs: Vec<PathBuf> = std::env::split_paths(&path_os).collect();
        let exts: &[&str] = if cfg!(windows) { &[".exe", ""] } else { &[""] };
        for base in candidates {
            for dir in &dirs {
                for ext in exts {
                    let full = dir.join(format!("{base}{ext}"));
                    if full.is_file() && probe_python3(&full) {
                        return std::path::absolute(&full).unwrap_or(full);
                    }
                }
            }
        }
    }
    PathBuf::from(DEFAULT_WORKER_PYTHON)
});

#[test]
fn manifest_declares_model_trainer_observation_status_and_operations() {
    let store_dir = tempdir().unwrap();
    let store = JobStore::open(store_dir.path().join("jobs")).unwrap();
    let args = PluginArgs {
        jobs_dir: store_dir.path().join("jobs"),
        worker_python: PYTHON_BIN.clone(),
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
    let worker_py_setting = schema
        .settings
        .iter()
        .find(|s| s.key == "worker_python")
        .expect("worker_python setting");
    assert_eq!(
        worker_py_setting
            .default_json
            .as_deref()
            .map(|raw| serde_json::from_str::<Value>(raw).unwrap()),
        Some(json!(DEFAULT_WORKER_PYTHON))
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

#[cfg(unix)]
async fn wait_for_pid_file(path: &Path) -> String {
    for _ in 0..100 {
        if let Ok(raw) = fs::read_to_string(path)
            && !raw.trim().is_empty()
        {
            return raw.trim().to_string();
        }
        sleep(Duration::from_millis(20)).await;
    }
    panic!("worker failed to spawn descendant and record PID");
}

#[cfg(unix)]
async fn assert_pid_terminated(pid: &str) {
    for _ in 0..50 {
        let alive = std::process::Command::new(&*PYTHON_BIN)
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
        sleep(Duration::from_millis(20)).await;
    }
    panic!("descendant PID {pid} survived process-group preemption");
}

fn write_sleep_worker(dir: &Path, port: u16, child_pid_path: &Path) -> PathBuf {
    let worker_path = dir.join("sleep_worker.py");
    fs::write(
        &worker_path,
        format!(
            "import pathlib, socket, subprocess, sys, time\n\
             sys.stdin.readline()\n\
             child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n\
             pathlib.Path({:?}).write_text(str(child.pid), encoding='utf-8')\n\
             sock = socket.create_connection(('127.0.0.1', {port}))\n\
             sock.sendall(b'R')\n\
             time.sleep(30)\n",
            child_pid_path.display().to_string(),
        ),
    )
    .expect("write sleep_worker.py");
    worker_path
}

fn make_obs_batch(seq: u64, exec_id: u64, started: bool) -> proto::InferenceObservationBatch {
    let kind = if started {
        proto::inference_observation_event::Kind::Started(proto::InferenceExecutionStarted {
            model: "Qwen3-4B".to_string(),
            operation: proto::InferenceOperation::ChatCompletion as i32,
            streaming: true,
        })
    } else {
        proto::inference_observation_event::Kind::Ended(proto::InferenceExecutionEnded {
            outcome: proto::InferenceExecutionOutcome::Completed as i32,
        })
    };
    proto::InferenceObservationBatch {
        host_generation: 1,
        watermark_unix_ns: seq * 1_000_000,
        loss: None,
        resync: None,
        events: vec![proto::InferenceObservationEvent {
            sequence: seq,
            at_unix_ns: seq * 1_000_000,
            execution_id: exec_id,
            kind: Some(kind),
        }],
    }
}

#[tokio::test]
async fn supervisor_preempts_worker_on_inference_start_and_blocks_until_ended() {
    let dir = tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let child_pid_path = dir.path().join("descendant.pid");
    let dummy_worker = write_sleep_worker(dir.path(), port, &child_pid_path);

    let store = JobStore::open(dir.path().join("jobs")).unwrap();
    let sup = TrainerSupervisor::new(
        store.clone(),
        PYTHON_BIN.clone(),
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

    let (mut worker_conn, _) = timeout(Duration::from_secs(10), listener.accept())
        .await
        .unwrap()
        .unwrap();
    let mut ready_byte = [0_u8; 1];
    timeout(
        Duration::from_secs(5),
        worker_conn.read_exact(&mut ready_byte),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(&ready_byte, b"R");

    #[cfg(unix)]
    let descendant_pid = wait_for_pid_file(&child_pid_path).await;

    sup.apply_observation_batch(make_obs_batch(1, 42, true))
        .await;

    let st_after = sup.status().await;
    assert!(st_after.active_job_id.is_none());
    assert_eq!(st_after.preemptions_total, 1);
    assert_eq!(st_after.active_inference_count, 1);
    assert!(!st_after.idle_gpu);

    let after_preempt = store.load(&planned.id).unwrap();
    assert_eq!(after_preempt.phase, JobPhase::Preempted);
    assert_eq!(after_preempt.preempt_count, 1);

    let mut eof_buf = [0_u8; 8];
    let closed_read = timeout(Duration::from_secs(5), worker_conn.read(&mut eof_buf))
        .await
        .expect("worker socket must close upon preemption");
    assert!(
        matches!(closed_read, Ok(0) | Err(_)),
        "expected EOF or connection reset after worker kill, got {closed_read:?}"
    );

    #[cfg(unix)]
    assert_pid_terminated(&descendant_pid).await;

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

    sup.apply_observation_batch(make_obs_batch(2, 42, false))
        .await;
    assert!(sup.status().await.idle_gpu);
}

async fn wait_until_exited_unreaped(pid: u32) {
    #[cfg(target_os = "linux")]
    {
        let stat_path = format!("/proc/{pid}/stat");
        for _ in 0..250 {
            match fs::read_to_string(&stat_path) {
                Ok(raw) => {
                    if let Some((_, after_comm)) = raw.rsplit_once(") ")
                        && after_comm.starts_with('Z')
                    {
                        return;
                    }
                }
                Err(_) => return,
            }
            sleep(Duration::from_millis(10)).await;
        }
        panic!("worker pid {pid} never reached kernel zombie state");
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        for _ in 0..250 {
            let out = std::process::Command::new("ps")
                .args(["-o", "state=", "-p", &pid.to_string()])
                .output()
                .expect("ps state probe");
            let state = String::from_utf8_lossy(&out.stdout);
            let trimmed = state.trim();
            if trimmed.is_empty() || trimmed.starts_with('Z') {
                return;
            }
            sleep(Duration::from_millis(10)).await;
        }
        panic!("worker pid {pid} never reached macOS zombie state");
    }
    #[cfg(windows)]
    {
        let status = Command::new(&*PYTHON_BIN)
            .args([
                "-c",
                "import ctypes, sys\n\
                 k = ctypes.windll.kernel32\n\
                 k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]\n\
                 k.OpenProcess.restype = ctypes.c_void_p\n\
                 k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]\n\
                 k.WaitForSingleObject.restype = ctypes.c_uint32\n\
                 k.CloseHandle.argtypes = [ctypes.c_void_p]\n\
                 h = k.OpenProcess(0x00100000, 0, int(sys.argv[1]))\n\
                 if h:\n\
                     rc = k.WaitForSingleObject(h, 5000)\n\
                     k.CloseHandle(h)\n\
                     sys.exit(0 if rc == 0 else 1)\n",
                &pid.to_string(),
            ])
            .status()
            .await
            .expect("WaitForSingleObject probe");
        assert!(status.success(), "worker pid {pid} did not exit in time");
    }
}

#[tokio::test]
async fn finished_worker_is_marked_succeeded_not_preempted_when_inference_arrives() {
    let dir = tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let fast_worker = dir.path().join("fast_worker.py");
    fs::write(
        &fast_worker,
        format!(
            "import os, socket, sys\n\
             sock = socket.create_connection(('127.0.0.1', {port}))\n\
             sys.stdin.readline()\n\
             sock.sendall(str(os.getpid()).encode('ascii'))\n\
             sock.close()\n\
             os._exit(0)\n"
        ),
    )
    .unwrap();

    let store = JobStore::open(dir.path().join("jobs")).unwrap();
    let sup = TrainerSupervisor::new(
        store.clone(),
        PYTHON_BIN.clone(),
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

    let (mut conn, _) = timeout(Duration::from_secs(10), listener.accept())
        .await
        .unwrap()
        .unwrap();
    let mut pid_bytes = Vec::new();
    timeout(Duration::from_secs(10), conn.read_to_end(&mut pid_bytes))
        .await
        .unwrap()
        .unwrap();
    let worker_pid: u32 = String::from_utf8(pid_bytes)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    wait_until_exited_unreaped(worker_pid).await;

    sup.apply_observation_batch(make_obs_batch(1, 99, true))
        .await;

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

fn spawn_plugin_binary(endpoint: &str, jobs_dir: &Path, worker_script: &Path) -> Result<Child> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mesh-distill"));
    cmd.env("MESH_LLM_PLUGIN_ENDPOINT", endpoint)
        .env("MESH_LLM_PLUGIN_NAME", "mesh-distill")
        .env("RUST_LOG", "warn")
        .arg("--jobs-dir")
        .arg(jobs_dir)
        .arg("--worker-python")
        .arg(&*PYTHON_BIN)
        .arg("--worker-script")
        .arg(worker_script)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    Ok(cmd.spawn()?)
}

async fn send_ipc(
    stream: &mut LocalStream,
    id: u64,
    payload: proto::envelope::Payload,
) -> Result<()> {
    write_envelope(
        stream,
        &proto::Envelope {
            protocol_version: PROTOCOL_VERSION,
            plugin_id: "mesh-distill".into(),
            request_id: id,
            payload: Some(payload),
        },
    )
    .await
}

async fn exchange_ipc(
    stream: &mut LocalStream,
    id: u64,
    payload: proto::envelope::Payload,
) -> Result<proto::envelope::Payload> {
    send_ipc(stream, id, payload).await?;
    let response = timeout(Duration::from_secs(10), read_envelope(stream)).await??;
    assert_eq!(response.request_id, id);
    response.payload.context("missing IPC response payload")
}

async fn call_ipc_op(stream: &mut LocalStream, id: u64, op: &str, input: Value) -> Result<Value> {
    let payload = exchange_ipc(
        stream,
        id,
        proto::envelope::Payload::InvokeServiceRequest(proto::InvokeServiceRequest {
            kind: proto::ServiceKind::Operation as i32,
            service_name: op.into(),
            input_json: input.to_string(),
            invocation_id: None,
        }),
    )
    .await?;
    let proto::envelope::Payload::InvokeServiceResponse(resp) = payload else {
        bail!("expected InvokeServiceResponse for {op}, got {payload:?}");
    };
    if resp.is_error {
        bail!("operation {op} returned error: {}", resp.output_json);
    }
    let parsed: Value = serde_json::from_str(&resp.output_json)?;
    Ok(parsed.get("structuredContent").cloned().unwrap_or(parsed))
}

async fn handshake_and_subscribe(stream: &mut LocalStream) -> Result<()> {
    let init = exchange_ipc(
        stream,
        1,
        proto::envelope::Payload::InitializeRequest(proto::InitializeRequest {
            host_protocol_version: PROTOCOL_VERSION,
            host_version: "mesh-distill-ipc-test".into(),
            host_capabilities: vec![
                host_capabilities::LOCAL_INFERENCE_OBSERVATION.into(),
                host_capabilities::PLUGIN_STATUS.into(),
            ],
            ..Default::default()
        }),
    )
    .await?;
    let proto::envelope::Payload::InitializeResponse(init_resp) = init else {
        bail!("unexpected initialize response: {init:?}");
    };
    assert_eq!(init_resp.plugin_protocol_version, PROTOCOL_VERSION);
    let manifest = init_resp.manifest.context("missing manifest")?;
    assert!(
        manifest
            .capabilities
            .iter()
            .any(|c| c == "model-trainer.v1")
    );
    assert_eq!(manifest.operations.len(), 7);

    let sub_req = timeout(Duration::from_secs(10), read_envelope(stream)).await??;
    assert!(matches!(
        sub_req.payload,
        Some(proto::envelope::Payload::SubscribeInferenceObservationRequest(_))
    ));
    send_ipc(
        stream,
        sub_req.request_id,
        proto::envelope::Payload::SubscribeInferenceObservationResponse(
            proto::SubscribeInferenceObservationResponse {
                snapshot: Some(proto::InferenceObservationSnapshot {
                    host_generation: 1,
                    next_sequence: 1,
                    taken_at_unix_ns: 500_000,
                    ready_models: vec!["Qwen3-4B".into()],
                    active: Vec::new(),
                }),
            },
        ),
    )
    .await?;

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let st = call_ipc_op(stream, 2, "status", json!({})).await?;
        if st["supervisor"]["observation_state"] == "subscribed" {
            assert_eq!(st["supervisor"]["idle_gpu"], true);
            assert_eq!(st["negotiated_capabilities"]["inference_observation"], true);
            return Ok(());
        }
        if Instant::now() >= deadline {
            bail!("timed out waiting for observation_state=subscribed: {st}");
        }
        sleep(Duration::from_millis(20)).await;
    }
}

fn short_ipc_id() -> String {
    format!("{:016x}", Uuid::new_v4().as_u128() & 0xffff_ffff_ffff_ffff)
}

#[tokio::test]
async fn executable_ipc_handshake_operations_observation_preemption_and_zero_stdout() -> Result<()>
{
    let dir = tempdir()?;
    let jobs_dir = dir.path().join("jobs");
    let worker_listener = TcpListener::bind("127.0.0.1:0").await?;
    let worker_port = worker_listener.local_addr()?.port();
    let pid_file = dir.path().join("ipc_descendant.pid");
    let worker_script = write_sleep_worker(dir.path(), worker_port, &pid_file);

    let ipc_listener = bind_side_stream("md", &short_ipc_id()).await?;
    let endpoint = ipc_listener.endpoint();
    let mut child = spawn_plugin_binary(&endpoint, &jobs_dir, &worker_script)?;
    let mut child_stdout = child.stdout.take().context("piped stdout")?;
    let mut stream = timeout(Duration::from_secs(10), ipc_listener.accept()).await??;

    handshake_and_subscribe(&mut stream).await?;

    let health = exchange_ipc(
        &mut stream,
        3,
        proto::envelope::Payload::HealthRequest(proto::HealthRequest {}),
    )
    .await?;
    let proto::envelope::Payload::HealthResponse(health_resp) = health else {
        bail!("expected HealthResponse, got {health:?}");
    };
    assert_eq!(
        health_resp.status,
        proto::health_response::Status::Ok as i32
    );

    let check = call_ipc_op(&mut stream, 4, "check", json!({})).await?;
    assert_eq!(check["os"], std::env::consts::OS);
    assert!(check["worker_python_version"].as_str().is_some());

    let planned = call_ipc_op(
        &mut stream,
        5,
        "plan_job",
        json!({
            "base_model": "Qwen/Qwen3-4B",
            "train_sft_path": dir.path().join("sft.jsonl").display().to_string(),
            "output_dir": dir.path().join("out").display().to_string(),
        }),
    )
    .await?;
    let job_id = planned["id"].as_str().context("job id")?.to_string();
    assert_eq!(planned["phase"], "planned");

    let running = call_ipc_op(&mut stream, 6, "run_job", json!({ "job_id": job_id })).await?;
    assert_eq!(running["phase"], "running_sft");

    let (mut worker_conn, _) = timeout(Duration::from_secs(10), worker_listener.accept()).await??;
    let mut ready = [0_u8; 1];
    timeout(Duration::from_secs(5), worker_conn.read_exact(&mut ready)).await??;
    assert_eq!(&ready, b"R");

    send_ipc(
        &mut stream,
        0,
        proto::envelope::Payload::InferenceObservationBatch(make_obs_batch(1, 77, true)),
    )
    .await?;

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let st = call_ipc_op(&mut stream, 7, "status", json!({})).await?;
        if st["supervisor"]["preemptions_total"] == 1 {
            assert!(st["supervisor"]["active_job_id"].is_null());
            assert_eq!(st["supervisor"]["idle_gpu"], false);
            break;
        }
        if Instant::now() >= deadline {
            bail!("timed out waiting for IPC preemption: {st}");
        }
        sleep(Duration::from_millis(20)).await;
    }

    send_ipc(
        &mut stream,
        0,
        proto::envelope::Payload::InferenceObservationBatch(make_obs_batch(2, 77, false)),
    )
    .await?;
    let cancelled = call_ipc_op(&mut stream, 8, "cancel_job", json!({ "job_id": job_id })).await?;
    assert_eq!(cancelled["phase"], "cancelled");
    assert_eq!(cancelled["preempt_count"], 1);

    let shutdown = exchange_ipc(
        &mut stream,
        9,
        proto::envelope::Payload::ShutdownRequest(proto::ShutdownRequest {
            reason: "ipc roundtrip complete".into(),
        }),
    )
    .await?;
    assert!(matches!(
        shutdown,
        proto::envelope::Payload::ShutdownResponse(_)
    ));
    drop(stream);

    let exit_status = timeout(Duration::from_secs(10), child.wait()).await??;
    assert!(exit_status.success(), "plugin exited with {exit_status}");
    let mut stdout_bytes = Vec::new();
    child_stdout.read_to_end(&mut stdout_bytes).await?;
    assert!(
        stdout_bytes.is_empty(),
        "plugin wrote {} stray bytes to stdout",
        stdout_bytes.len()
    );
    Ok(())
}

#[tokio::test]
async fn executable_ipc_incompatible_protocol_returns_startup_disabled() -> Result<()> {
    let dir = tempdir()?;
    let jobs_dir = dir.path().join("jobs");
    let dummy_script = dir.path().join("noop.py");
    fs::write(&dummy_script, "pass\n")?;

    let ipc_listener = bind_side_stream("md", &short_ipc_id()).await?;
    let endpoint = ipc_listener.endpoint();
    let mut child = spawn_plugin_binary(&endpoint, &jobs_dir, &dummy_script)?;
    let mut stream = timeout(Duration::from_secs(10), ipc_listener.accept()).await??;

    let resp = exchange_ipc(
        &mut stream,
        1,
        proto::envelope::Payload::InitializeRequest(proto::InitializeRequest {
            host_protocol_version: PROTOCOL_VERSION + 99,
            host_version: "incompatible-host".into(),
            host_capabilities: Vec::new(),
            ..Default::default()
        }),
    )
    .await?;
    let proto::envelope::Payload::ErrorResponse(err) = resp else {
        bail!("expected ErrorResponse for incompatible protocol, got {resp:?}");
    };
    assert_eq!(err.code, STARTUP_DISABLED_ERROR_CODE);
    drop(stream);
    let _ = timeout(Duration::from_secs(5), child.wait()).await;
    Ok(())
}

#[test]
fn eval_client_grades_local_http_endpoint_and_blocks_cleartext_remote_api_keys() {
    let dir = tempdir().unwrap();
    let tasks_path = dir.path().join("tasks.jsonl");
    fs::write(
        &tasks_path,
        r#"{"id":"c-1","split":"control","prompt":"Say Dublin","answer_any":["Dublin"]}"#,
    )
    .unwrap();

    let insecure = evaluate_endpoint(&GradeEndpointOptions {
        base_url: "http://198.51.100.10:9338/v1",
        model: "Qwen3-4B",
        model_gguf: None,
        tasks_path: &tasks_path,
        splits: &[],
        max_tokens: 64,
        timeout_secs: 5,
        api_key: Some("secret-token"),
    });
    assert!(matches!(
        insecure,
        Err(EvalClientError::InsecureApiKeyUrl(_))
    ));

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        use std::io::{Read, Write};
        let (mut stream, _) = listener.accept().unwrap();
        let mut req_buf = [0_u8; 4096];
        let _ = stream.read(&mut req_buf).unwrap();
        let body = r#"{"model":"Qwen3-4B-Mock","choices":[{"message":{"role":"assistant","content":"Dublin is the capital."}}]}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(resp.as_bytes()).unwrap();
    });

    let base_url = format!("http://127.0.0.1:{port}/v1");
    let report = evaluate_endpoint(&GradeEndpointOptions {
        base_url: &base_url,
        model: "Qwen3-4B",
        model_gguf: None,
        tasks_path: &tasks_path,
        splits: &[],
        max_tokens: 64,
        timeout_secs: 5,
        api_key: Some("loopback-allowed"),
    })
    .unwrap();
    server.join().unwrap();

    assert_eq!(report.model, "Qwen3-4B-Mock");
    assert_eq!(report.summary["control"].strict_pass, 1);
    let out_report = dir.path().join("reports/eval.json");
    write_eval_report(&report, &out_report).unwrap();
    assert!(out_report.is_file());

    let jobs_dir = dir.path().join("cli-jobs");
    let plan_out = std::process::Command::new(env!("CARGO_BIN_EXE_mesh-distill"))
        .arg("--jobs-dir")
        .arg(&jobs_dir)
        .args([
            "job",
            "plan",
            "--train-sft",
            "sft.jsonl",
            "--output-dir",
            "out",
        ])
        .output()
        .unwrap();
    assert!(plan_out.status.success());
    let planned_json: Value = serde_json::from_slice(&plan_out.stdout).unwrap();
    let job_id = planned_json["id"].as_str().unwrap();

    let cancel_out = std::process::Command::new(env!("CARGO_BIN_EXE_mesh-distill"))
        .arg("--jobs-dir")
        .arg(&jobs_dir)
        .args(["job", "cancel", job_id])
        .output()
        .unwrap();
    assert!(cancel_out.status.success());
}
