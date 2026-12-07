//! `OpenAI`-compatible live endpoint evaluator (`mesh-distill grade`).

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use distill_core::{SchemaError, Split, build_task_messages, load_tasks};
use distill_verify::{EvalReport, grade_task, summarize_results};
use serde_json::{Value, json};
use thiserror::Error;

/// Errors produced while evaluating a live `OpenAI`-compatible HTTP endpoint.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum EvalClientError {
    /// Base URL did not start with `http://` or `https://`.
    #[error("unsupported base URL (expected http:// or https://): {0}")]
    InvalidUrl(String),
    /// Task suite failed to load or parse.
    #[error("failed to load tasks: {0}")]
    Schema(#[from] SchemaError),
    /// Requested split filter matched zero benchmark tasks.
    #[error("no tasks matched requested splits in {0}")]
    NoMatchingTasks(String),
    /// HTTP request or body read failed for a task.
    #[error("HTTP request to {endpoint} failed for task {task_id}: {source}")]
    Http {
        /// Target `/chat/completions` URL.
        endpoint: String,
        /// Benchmark task ID being evaluated.
        task_id: String,
        /// Underlying `ureq` transport or status error.
        #[source]
        source: Box<ureq::Error>,
    },
    /// JSON serialization or response decoding failed.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Writing the evaluation report to disk failed.
    #[error("failed I/O on {path}: {source}")]
    Io {
        /// Destination report path.
        path: String,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
}

/// Options for evaluating an `OpenAI`-compatible `/v1/chat/completions` endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradeEndpointOptions<'a> {
    /// Base `/v1` HTTP(S) URL.
    pub base_url: &'a str,
    /// Model identifier sent in completion requests.
    pub model: &'a str,
    /// Path to benchmark task JSONL suite.
    pub tasks_path: &'a Path,
    /// Splits to include (`&[]` evaluates all splits).
    pub splits: &'a [Split],
    /// Maximum completion tokens per prompt.
    pub max_tokens: u32,
    /// Request timeout in seconds.
    pub timeout_secs: u64,
    /// Optional `Bearer` authorization key.
    pub api_key: Option<&'a str>,
}

fn validate_http_url(url: &str) -> Result<String, EvalClientError> {
    let trimmed = url.trim().trim_end_matches('/');
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return Err(EvalClientError::InvalidUrl(url.to_string()));
    }
    Ok(trimmed.to_string())
}

/// Evaluate all tasks matching `opts.splits` against `opts.base_url` and return an [`EvalReport`].
///
/// # Errors
///
/// Returns [`EvalClientError`] if the URL is invalid, tasks cannot be loaded, or an HTTP call fails.
pub fn evaluate_endpoint(opts: &GradeEndpointOptions<'_>) -> Result<EvalReport, EvalClientError> {
    let base = validate_http_url(opts.base_url)?;
    let endpoint = format!("{base}/chat/completions");
    let tasks = load_tasks(opts.tasks_path, opts.splits)?;
    if tasks.is_empty() {
        return Err(EvalClientError::NoMatchingTasks(
            opts.tasks_path.display().to_string(),
        ));
    }

    let agent_cfg = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(opts.timeout_secs)))
        .build();
    let agent: ureq::Agent = agent_cfg.into();

    let mut results = Vec::with_capacity(tasks.len());
    for task in &tasks {
        let messages = build_task_messages(task);
        let payload = json!({
            "model": opts.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": opts.max_tokens,
        });

        let payload_bytes = serde_json::to_vec(&payload)?;
        let t0 = Instant::now();
        let mut req = agent
            .post(&endpoint)
            .header("Content-Type", "application/json");
        if let Some(key) = opts.api_key {
            req = req.header("Authorization", &format!("Bearer {key}"));
        }
        let mut resp = req
            .send(payload_bytes.as_slice())
            .map_err(|err| EvalClientError::Http {
                endpoint: endpoint.clone(),
                task_id: task.id.clone(),
                source: Box::new(err),
            })?;
        let raw_body = resp
            .body_mut()
            .read_to_string()
            .map_err(|err| EvalClientError::Http {
                endpoint: endpoint.clone(),
                task_id: task.id.clone(),
                source: Box::new(err),
            })?;
        let body: Value = serde_json::from_str(&raw_body)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let content = body
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .and_then(|c0| c0.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .unwrap_or_default();

        let mut graded = grade_task(task, content);
        graded.elapsed_ms = (elapsed_ms * 10.0).round() / 10.0;
        results.push(graded);
    }

    let summary = summarize_results(&results);
    Ok(EvalReport {
        model: opts.model.to_string(),
        base_url: Some(base),
        tasks_file: Some(opts.tasks_path.display().to_string()),
        summary,
        results,
    })
}

/// Write `report` as pretty JSON to `out_path`.
///
/// # Errors
///
/// Returns [`EvalClientError`] if creating parent directories or writing fails.
pub fn write_eval_report(
    report: &EvalReport,
    out_path: impl AsRef<Path>,
) -> Result<(), EvalClientError> {
    let out_path = out_path.as_ref();
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| EvalClientError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    let mut bytes = serde_json::to_vec_pretty(report)?;
    bytes.push(b'\n');
    fs::write(out_path, bytes).map_err(|source| EvalClientError::Io {
        path: out_path.display().to_string(),
        source,
    })
}
