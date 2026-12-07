//! Process-isolated GPU trainer coordinator (`WorkerCoordinator` pattern) with
//! instant `local_inference_observation.v1` process-group preemption (`0 MB` idle VRAM).

use std::collections::BTreeSet;
use std::fmt;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use distill_core::{JobError, JobId, JobPhase, JobRecord, JobSpec, JobStore};
use mesh_llm_plugin::proto;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

const REAP_TIMEOUT: Duration = Duration::from_secs(3);

/// Errors returned by [`TrainerSupervisor`] job admission and cancellation operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SupervisorError {
    /// Underlying durable [`JobStore`] error.
    #[error(transparent)]
    Job(#[from] JobError),
    /// GPU admission was refused because one or more local inferences are currently running.
    #[error("admission denied: {active_inferences} local inference execution(s) currently active")]
    AdmissionDenied {
        /// Number of in-flight local host inference executions.
        active_inferences: usize,
    },
    /// Another training worker is already active or mid-spawn.
    #[error("another training job is already active: {detail}")]
    Busy {
        /// Identifier or state of the competing job.
        detail: String,
    },
    /// Requested job is not in a startable phase (`Planned` or `Preempted`).
    #[error("job {id} cannot be started from phase {phase}")]
    InvalidStartPhase {
        /// Target job ID.
        id: JobId,
        /// Current non-startable phase.
        phase: JobPhase,
    },
    /// Spawning or feeding the isolated GPU worker subprocess failed.
    #[error("failed to launch isolated trainer worker `{command}`: {source}")]
    WorkerSpawn {
        /// Worker command summary.
        command: String,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },
    /// Serializing the worker job envelope failed.
    #[error("worker JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Preemption policy when local host inference starts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreemptPolicy {
    /// Immediately kill the worker process group and transition job to `Preempted`.
    #[default]
    PreemptOnInference,
    /// Allow a running job to continue alongside inference (testing only).
    AllowConcurrent,
}

/// Snapshot of [`TrainerSupervisor`] state exposed via `status` and `plugin_status.v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupervisorStatus {
    /// Current `local_inference_observation.v1` stream state.
    pub observation_state: String,
    /// Number of in-flight local inference executions reported by the host.
    pub active_inference_count: usize,
    /// `true` iff zero local inferences AND zero training workers are active.
    pub idle_gpu: bool,
    /// Currently running training job ID, if any.
    pub active_job_id: Option<JobId>,
    /// OS PID of the isolated GPU worker process group leader, if running.
    pub active_worker_pid: Option<u32>,
    /// Cumulative number of worker preemptions triggered since startup.
    pub preemptions_total: u64,
    /// Configured preemption policy.
    pub preempt_policy: PreemptPolicy,
}

#[derive(Debug, Serialize, Deserialize)]
struct WorkerJobEnvelope {
    job_id: String,
    spec: JobSpec,
}

struct RunningWorker {
    job_id: JobId,
    pid: Option<u32>,
    child: Child,
}

struct SupervisorInner {
    observation_state: String,
    active_inferences: BTreeSet<u64>,
    running: Option<RunningWorker>,
    admitting: Option<JobId>,
    preemptions_total: u64,
    preempt_policy: PreemptPolicy,
}

/// Coordinates isolated GPU training subprocesses against live Mesh-LLM inference activity.
#[derive(Clone)]
pub struct TrainerSupervisor {
    store: JobStore,
    worker_python: PathBuf,
    worker_script: PathBuf,
    inner: Arc<Mutex<SupervisorInner>>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<TrainerSupervisor>();
};

impl fmt::Debug for TrainerSupervisor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrainerSupervisor")
            .field("store", &self.store)
            .field("worker_python", &self.worker_python)
            .field("worker_script", &self.worker_script)
            .finish_non_exhaustive()
    }
}

impl TrainerSupervisor {
    /// Create a new [`TrainerSupervisor`].
    #[must_use]
    pub fn new(
        store: JobStore,
        worker_python: PathBuf,
        worker_script: PathBuf,
        preempt_policy: PreemptPolicy,
    ) -> Self {
        Self {
            store,
            worker_python,
            worker_script,
            inner: Arc::new(Mutex::new(SupervisorInner {
                observation_state: "unsubscribed".to_string(),
                active_inferences: BTreeSet::new(),
                running: None,
                admitting: None,
                preemptions_total: 0,
                preempt_policy,
            })),
        }
    }

    /// Borrow the underlying [`JobStore`].
    #[must_use]
    pub fn store(&self) -> &JobStore {
        &self.store
    }

    /// Update the human-readable observation subscription state.
    pub async fn set_observation_state(&self, state: impl Into<String>) {
        let mut guard = self.inner.lock().await;
        guard.observation_state = state.into();
    }

    /// Apply initial `InferenceObservationSnapshot` and preempt if host is already busy.
    pub async fn apply_observation_snapshot(&self, snap: &proto::InferenceObservationSnapshot) {
        let should_preempt = {
            let mut guard = self.inner.lock().await;
            guard.observation_state = "subscribed".to_string();
            guard.active_inferences = snap.active.iter().map(|a| a.execution_id).collect();
            !guard.active_inferences.is_empty()
                && guard.preempt_policy == PreemptPolicy::PreemptOnInference
                && guard.running.is_some()
        };
        if should_preempt {
            let _ = self
                .preempt_active("host snapshot reported active local inference")
                .await;
        }
    }

    /// Apply an incremental `InferenceObservationBatch` and preempt immediately on `Started`.
    pub async fn apply_observation_batch(&self, batch: proto::InferenceObservationBatch) {
        let should_preempt = {
            let mut guard = self.inner.lock().await;
            if let Some(resync) = &batch.resync {
                guard.active_inferences = resync.active.iter().map(|a| a.execution_id).collect();
            }
            for ev in batch.events {
                use proto::inference_observation_event::Kind;
                match ev.kind {
                    Some(Kind::Started(_)) => {
                        guard.active_inferences.insert(ev.execution_id);
                    }
                    Some(Kind::Ended(_)) => {
                        guard.active_inferences.remove(&ev.execution_id);
                    }
                    _ => {}
                }
            }
            !guard.active_inferences.is_empty()
                && guard.preempt_policy == PreemptPolicy::PreemptOnInference
                && guard.running.is_some()
        };
        if should_preempt {
            let _ = self
                .preempt_active("preempted immediately for incoming local inference")
                .await;
        }
    }

    /// Inspect current idle-GPU and active-worker status, reaping exited workers cleanly.
    pub async fn status(&self) -> SupervisorStatus {
        let mut guard = self.inner.lock().await;
        self.poll_finished_locked(&mut guard);
        SupervisorStatus {
            observation_state: guard.observation_state.clone(),
            active_inference_count: guard.active_inferences.len(),
            idle_gpu: guard.active_inferences.is_empty()
                && guard.running.is_none()
                && guard.admitting.is_none(),
            active_job_id: guard.running.as_ref().map(|w| w.job_id.clone()),
            active_worker_pid: guard.running.as_ref().and_then(|w| w.pid),
            preemptions_total: guard.preemptions_total,
            preempt_policy: guard.preempt_policy,
        }
    }

    fn poll_finished_locked(&self, guard: &mut SupervisorInner) {
        let finished_status = guard
            .running
            .as_mut()
            .and_then(|w| w.child.try_wait().ok().flatten());
        if let Some(exit_status) = finished_status
            && let Some(done) = guard.running.take()
        {
            if exit_status.success() {
                let _ = self.store.transition(
                    &done.job_id,
                    JobPhase::Succeeded,
                    Some("isolated trainer worker completed".to_string()),
                );
            } else {
                let _ = self.store.transition(
                    &done.job_id,
                    JobPhase::Failed,
                    Some(format!("trainer worker exited with {exit_status}")),
                );
            }
        }
    }

    /// Preempt any running GPU trainer worker, reclaiming 100% of VRAM and CUDA context.
    pub async fn preempt_active(&self, reason: &str) -> Option<JobId> {
        let worker = {
            let mut guard = self.inner.lock().await;
            let w = guard.running.take()?;
            guard.preemptions_total += 1;
            w
        };
        reap_process_group(worker.pid, worker.child).await;
        let _ = self.store.transition(
            &worker.job_id,
            JobPhase::Preempted,
            Some(reason.to_string()),
        );
        Some(worker.job_id)
    }

    /// Cancel a planned or actively running job (`tasks/cancel` / `mesh-distill job cancel`).
    ///
    /// # Errors
    ///
    /// Returns [`SupervisorError`] if the job does not exist or is already terminal.
    pub async fn cancel(&self, id: &JobId) -> Result<JobRecord, SupervisorError> {
        let active_match = {
            let mut guard = self.inner.lock().await;
            if guard.running.as_ref().is_some_and(|w| &w.job_id == id) {
                guard.running.take()
            } else {
                None
            }
        };
        if let Some(worker) = active_match {
            reap_process_group(worker.pid, worker.child).await;
        }
        Ok(self.store.transition(
            id,
            JobPhase::Cancelled,
            Some("cancelled by operator".to_string()),
        )?)
    }

    /// Reap any active worker during plugin/CLI shutdown.
    pub async fn shutdown(&self) {
        let _ = self.preempt_active("plugin shutting down").await;
    }

    async fn spawn_isolated_worker(
        &self,
        record: &JobRecord,
    ) -> Result<(Option<u32>, Child), SupervisorError> {
        let command_summary = format!(
            "{} {}",
            self.worker_python.display(),
            self.worker_script.display()
        );
        let mut cmd = Command::new(&self.worker_python);
        cmd.arg("-I")
            .arg(&self.worker_script)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);

        #[cfg(unix)]
        {
            cmd.process_group(0);
        }

        let mut child = cmd.spawn().map_err(|source| SupervisorError::WorkerSpawn {
            command: command_summary.clone(),
            source,
        })?;
        let pid = child.id();

        if let Some(mut stdin) = child.stdin.take() {
            let env = WorkerJobEnvelope {
                job_id: record.id.as_str().to_string(),
                spec: record.spec.clone(),
            };
            let mut line = serde_json::to_vec(&env)?;
            line.push(b'\n');
            if let Err(source) = stdin.write_all(&line).await {
                reap_process_group(pid, child).await;
                return Err(SupervisorError::WorkerSpawn {
                    command: command_summary,
                    source,
                });
            }
            if let Err(source) = stdin.flush().await {
                reap_process_group(pid, child).await;
                return Err(SupervisorError::WorkerSpawn {
                    command: command_summary,
                    source,
                });
            }
        }
        Ok((pid, child))
    }

    /// Admit and spawn an isolated GPU worker subprocess for `id` if the local GPU is idle.
    ///
    /// # Errors
    ///
    /// Returns [`SupervisorError`] if local inference is active, another job is running, or worker spawn fails.
    pub async fn start_job(&self, id: &JobId) -> Result<JobRecord, SupervisorError> {
        {
            let mut guard = self.inner.lock().await;
            self.poll_finished_locked(&mut guard);

            if guard.preempt_policy == PreemptPolicy::PreemptOnInference
                && !guard.active_inferences.is_empty()
            {
                return Err(SupervisorError::AdmissionDenied {
                    active_inferences: guard.active_inferences.len(),
                });
            }
            if let Some(existing) = &guard.running {
                return Err(SupervisorError::Busy {
                    detail: existing.job_id.to_string(),
                });
            }
            if let Some(admitting_id) = &guard.admitting {
                return Err(SupervisorError::Busy {
                    detail: format!("{admitting_id} (spawning)"),
                });
            }
            guard.admitting = Some(id.clone());
        }

        let record = match self.store.load(id) {
            Ok(rec) => rec,
            Err(err) => {
                self.inner.lock().await.admitting = None;
                return Err(SupervisorError::Job(err));
            }
        };
        if !matches!(record.phase, JobPhase::Planned | JobPhase::Preempted) {
            self.inner.lock().await.admitting = None;
            return Err(SupervisorError::InvalidStartPhase {
                id: record.id,
                phase: record.phase,
            });
        }

        let (pid, child) = match self.spawn_isolated_worker(&record).await {
            Ok(pair) => pair,
            Err(err) => {
                self.inner.lock().await.admitting = None;
                return Err(err);
            }
        };

        let raced_reap = {
            let mut guard = self.inner.lock().await;
            guard.admitting = None;
            if guard.preempt_policy == PreemptPolicy::PreemptOnInference
                && !guard.active_inferences.is_empty()
            {
                guard.preemptions_total += 1;
                Some((guard.active_inferences.len(), child))
            } else {
                guard.running = Some(RunningWorker {
                    job_id: record.id.clone(),
                    pid,
                    child,
                });
                None
            }
        };

        if let Some((active_inferences, raced_child)) = raced_reap {
            reap_process_group(pid, raced_child).await;
            let _ = self.store.transition(
                &record.id,
                JobPhase::Preempted,
                Some("preempted immediately for concurrent local inference".to_string()),
            );
            return Err(SupervisorError::AdmissionDenied { active_inferences });
        }

        let updated = self.store.transition(
            &record.id,
            JobPhase::RunningSft,
            Some(format!("spawned isolated worker pid={pid:?}")),
        )?;
        Ok(updated)
    }
}

async fn reap_process_group(pid: Option<u32>, mut child: Child) {
    #[cfg(unix)]
    if let Some(raw_pid) = pid
        && let Ok(pgid) = i32::try_from(raw_pid)
        && pgid > 1
    {
        // SAFETY: `child` was spawned with `process_group(0)`, so `pgid == raw_pid` names the
        // isolated worker's dedicated process group; sending SIGKILL to `-pgid` terminates both
        // the Python coordinator and any CUDA child workers without signalling our own group.
        unsafe {
            let _ = libc::kill(-pgid, libc::SIGKILL);
        }
    }
    let _ = child.start_kill();
    let _ = tokio::time::timeout(REAP_TIMEOUT, child.wait()).await;
}
