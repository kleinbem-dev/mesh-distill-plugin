//! `SafeTensors` -> GGUF conversion/quantization plans and gate-enforced atomic promotion.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use distill_core::{hash_directory, sha256_file};
use distill_verify::{Decision, GoNoGoVerdict};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors produced during GGUF export, promotion, or Hugging Face staging.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ExportError {
    /// Filesystem read, write, copy, or rename failure.
    #[error("I/O error on {path}: {source}")]
    Io {
        /// Path that failed I/O.
        path: String,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// JSON parse or serialization failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Task schema error while staging benchmark splits.
    #[error("schema error: {0}")]
    Schema(#[from] distill_core::SchemaError),
    /// External conversion or quantization subprocess exited non-zero.
    #[error("export command `{program}` failed with status {status}")]
    CommandFailed {
        /// Executed binary path or name.
        program: String,
        /// Formatted process exit status.
        status: String,
    },
    /// Candidate model failed one or more `#2575` Go/No-Go promotion gates.
    #[error("refusing to promote model: Go/No-Go gate returned NO-GO")]
    GateRejected,
    /// `rollback_promotion` was requested when `previous_gguf` was `None`.
    #[error("no previous promoted model available for rollback in {0}")]
    NoRollbackTarget(String),
    /// Held-out `eval` or `control` prompt appeared inside a staged training split.
    #[error("prompt leakage detected in {path}: eval/control prompt appeared in training split")]
    PromptLeak {
        /// Path of the contaminated JSONL file.
        path: String,
    },
    /// Candidate file did not start with a valid GGUF v2/v3 header or had zero tensors.
    #[error("invalid GGUF header in {path}: {reason}")]
    InvalidGguf {
        /// Path of the invalid GGUF file.
        path: String,
        /// Header validation failure reason.
        reason: String,
    },
}

/// Parsed 24-byte GGUF binary header summary (`"GGUF"` magic + version + counts).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GgufHeaderSummary {
    /// GGUF format version (`2` or `3`).
    pub version: u32,
    /// Number of tensors declared in the GGUF file (`> 0`).
    pub tensor_count: u64,
    /// Number of key-value metadata entries declared in the header.
    pub metadata_kv_count: u64,
}

/// Verify that `path` starts with a well-formed GGUF v2/v3 header and declares at least one tensor.
///
/// # Errors
///
/// Returns [`ExportError::Io`] if the file cannot be opened, or [`ExportError::InvalidGguf`] if
/// the 24-byte header is truncated, has bad magic, uses an unsupported version, or has `0` tensors.
pub fn verify_gguf_header(path: impl AsRef<Path>) -> Result<GgufHeaderSummary, ExportError> {
    let path = path.as_ref();
    let display_path = || path.display().to_string();
    let mut file = File::open(path).map_err(|source| ExportError::Io {
        path: display_path(),
        source,
    })?;
    let mut hdr = [0_u8; 24];
    if let Err(err) = file.read_exact(&mut hdr) {
        return Err(ExportError::InvalidGguf {
            path: display_path(),
            reason: format!("truncated 24-byte header: {err}"),
        });
    }
    if &hdr[0..4] != b"GGUF" {
        return Err(ExportError::InvalidGguf {
            path: display_path(),
            reason: "missing `GGUF` magic bytes".to_string(),
        });
    }
    let version = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if !matches!(version, 2 | 3) {
        return Err(ExportError::InvalidGguf {
            path: display_path(),
            reason: format!("unsupported GGUF version {version} (expected 2 or 3)"),
        });
    }
    let tensor_count = u64::from_le_bytes([
        hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
    ]);
    if tensor_count == 0 {
        return Err(ExportError::InvalidGguf {
            path: display_path(),
            reason: "GGUF declares 0 tensors".to_string(),
        });
    }
    let metadata_kv_count = u64::from_le_bytes([
        hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
    ]);
    Ok(GgufHeaderSummary {
        version,
        tensor_count,
        metadata_kv_count,
    })
}

/// Converter/quantizer toolchain used to turn fused BF16 `SafeTensors` into quantized GGUF.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportBackend {
    /// Native Rust `skippy-quantize` (`Mesh-LLM/skippy`).
    SkippyQuantize {
        /// Path or binary name for `skippy-quantize`.
        bin: PathBuf,
    },
    /// Upstream `llama.cpp` `convert_hf_to_gguf.py` + `llama-quantize`.
    LlamaCpp {
        /// Python interpreter executing `convert_script`.
        python_bin: PathBuf,
        /// Path to `convert_hf_to_gguf.py`.
        convert_script: PathBuf,
        /// Path to `llama-quantize`.
        quantize_bin: PathBuf,
    },
}

impl Default for ExportBackend {
    fn default() -> Self {
        Self::SkippyQuantize {
            bin: PathBuf::from("skippy-quantize"),
        }
    }
}

/// Deterministic command & path plan for `SafeTensors` -> BF16 GGUF -> quantized GGUF.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportPlan {
    /// Base Hugging Face model ID.
    pub base_model: String,
    /// Optional upstream revision hash.
    pub model_revision: Option<String>,
    /// Input PEFT `LoRA` adapter directory.
    pub adapter_dir: PathBuf,
    /// Intermediate directory holding fused BF16 `SafeTensors`.
    pub fused_safetensors_dir: PathBuf,
    /// Intermediate unquantized BF16 GGUF path.
    pub bf16_gguf: PathBuf,
    /// Final quantized GGUF output path.
    pub quant_gguf: PathBuf,
    /// Quantization scheme (e.g., `"Q4_K_M"`).
    pub quant_type: String,
    /// Command argv converting `fused_safetensors_dir` -> `bf16_gguf`.
    pub convert_cmd: Vec<String>,
    /// Command argv quantizing `bf16_gguf` -> `quant_gguf`.
    pub quantize_cmd: Vec<String>,
    /// Reference `mesh-llm serve --local-model-only` verification argv.
    pub serve_verify_cmd: Vec<String>,
}

/// Hashed artifact manifest (`artifact-manifest.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactManifest {
    /// Executed [`ExportPlan`].
    pub plan: ExportPlan,
    /// Relative path -> SHA-256 map for input adapter files.
    pub adapter_hashes: BTreeMap<String, String>,
    /// Relative path -> SHA-256 map for fused BF16 `SafeTensors` files.
    pub fused_safetensors_hashes: BTreeMap<String, String>,
    /// Whole-file SHA-256 of `bf16_gguf` if present.
    pub bf16_gguf_sha256: Option<String>,
    /// Whole-file SHA-256 of `quant_gguf` if present.
    pub quant_gguf_sha256: Option<String>,
}

/// Construct a deterministic [`ExportPlan`] without executing external commands.
#[must_use]
pub fn build_export_plan(
    base_model: &str,
    model_revision: Option<String>,
    adapter_dir: &Path,
    work_dir: &Path,
    quant_type: &str,
    model_slug: Option<&str>,
    backend: &ExportBackend,
) -> ExportPlan {
    let slug = model_slug.unwrap_or_else(|| base_model.rsplit('/').next().unwrap_or("model"));
    let fused_dir = work_dir.join("fused-safetensors");
    let gguf_dir = work_dir.join("gguf");
    let bf16_gguf = gguf_dir.join(format!("{slug}-MoA-Distill-BF16.gguf"));
    let quant_gguf = gguf_dir.join(format!("{slug}-MoA-Distill-{quant_type}.gguf"));

    let (convert_cmd, quantize_cmd) = match backend {
        ExportBackend::SkippyQuantize { bin } => {
            let b = bin.display().to_string();
            (
                vec![
                    b.clone(),
                    "convert".to_string(),
                    "--output-type".to_string(),
                    "bf16".to_string(),
                    fused_dir.display().to_string(),
                    bf16_gguf.display().to_string(),
                ],
                vec![
                    b,
                    "quantize".to_string(),
                    "--backend".to_string(),
                    "skippy-abi".to_string(),
                    bf16_gguf.display().to_string(),
                    quant_gguf.display().to_string(),
                    quant_type.to_string(),
                ],
            )
        }
        ExportBackend::LlamaCpp {
            python_bin,
            convert_script,
            quantize_bin,
        } => (
            vec![
                python_bin.display().to_string(),
                convert_script.display().to_string(),
                fused_dir.display().to_string(),
                "--outfile".to_string(),
                bf16_gguf.display().to_string(),
                "--outtype".to_string(),
                "bf16".to_string(),
            ],
            vec![
                quantize_bin.display().to_string(),
                bf16_gguf.display().to_string(),
                quant_gguf.display().to_string(),
                quant_type.to_string(),
            ],
        ),
    };

    let serve_verify_cmd = vec![
        "mesh-llm".to_string(),
        "serve".to_string(),
        "--local-model-only".to_string(),
        "--model".to_string(),
        quant_gguf.display().to_string(),
        "--ctx-size".to_string(),
        "4096".to_string(),
        "--parallel".to_string(),
        "1".to_string(),
        "--port".to_string(),
        "9338".to_string(),
    ];

    ExportPlan {
        base_model: base_model.to_string(),
        model_revision,
        adapter_dir: adapter_dir.to_path_buf(),
        fused_safetensors_dir: fused_dir,
        bf16_gguf,
        quant_gguf,
        quant_type: quant_type.to_string(),
        convert_cmd,
        quantize_cmd,
        serve_verify_cmd,
    }
}

fn run_argv(argv: &[String]) -> Result<(), ExportError> {
    let Some((program, cmd_args)) = argv.split_first() else {
        return Ok(());
    };
    let status = Command::new(program)
        .args(cmd_args)
        .status()
        .map_err(|source| ExportError::Io {
            path: program.clone(),
            source,
        })?;
    if !status.success() {
        return Err(ExportError::CommandFailed {
            program: program.clone(),
            status: status.to_string(),
        });
    }
    Ok(())
}

/// Run the BF16 conversion + quantization steps in `plan` (assuming `fused_safetensors_dir` exists)
/// and write `artifact-manifest.json`.
///
/// # Errors
///
/// Returns [`ExportError`] if conversion/quantization fails or manifest writing fails.
pub fn execute_quantize_plan(plan: &ExportPlan) -> Result<ArtifactManifest, ExportError> {
    if let Some(parent) = plan.bf16_gguf.parent() {
        fs::create_dir_all(parent).map_err(|source| ExportError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    run_argv(&plan.convert_cmd)?;
    run_argv(&plan.quantize_cmd)?;

    let adapter_hashes = hash_directory(&plan.adapter_dir).map_err(|source| ExportError::Io {
        path: plan.adapter_dir.display().to_string(),
        source,
    })?;
    let fused_safetensors_hashes =
        hash_directory(&plan.fused_safetensors_dir).map_err(|source| ExportError::Io {
            path: plan.fused_safetensors_dir.display().to_string(),
            source,
        })?;
    let bf16_gguf_sha256 = plan
        .bf16_gguf
        .is_file()
        .then(|| sha256_file(&plan.bf16_gguf))
        .transpose()
        .map_err(|source| ExportError::Io {
            path: plan.bf16_gguf.display().to_string(),
            source,
        })?;
    let quant_gguf_sha256 = plan
        .quant_gguf
        .is_file()
        .then(|| sha256_file(&plan.quant_gguf))
        .transpose()
        .map_err(|source| ExportError::Io {
            path: plan.quant_gguf.display().to_string(),
            source,
        })?;

    let manifest = ArtifactManifest {
        plan: plan.clone(),
        adapter_hashes,
        fused_safetensors_hashes,
        bf16_gguf_sha256,
        quant_gguf_sha256,
    };
    if let Some(work_dir) = plan.fused_safetensors_dir.parent() {
        let manifest_path = work_dir.join("artifact-manifest.json");
        let mut bytes = serde_json::to_vec_pretty(&manifest)?;
        bytes.push(b'\n');
        fs::write(&manifest_path, bytes).map_err(|source| ExportError::Io {
            path: manifest_path.display().to_string(),
            source,
        })?;
    }
    Ok(manifest)
}

/// Active and rollback pointer metadata written during atomic GGUF promotion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromotedSlot {
    /// Currently promoted verified GGUF path.
    pub active_gguf: PathBuf,
    /// Whole-file SHA-256 of `active_gguf`.
    pub active_sha256: String,
    /// Previously active GGUF retained for one-step atomic rollback.
    pub previous_gguf: Option<PathBuf>,
}

/// Promote `candidate_gguf` into `slot_dir/active.json` ONLY when `verdict.decision == Decision::Go`.
///
/// # Errors
///
/// Returns [`ExportError::GateRejected`] if `verdict` is `NO-GO`, or [`ExportError::Io`] on filesystem failure.
pub fn promote_if_go(
    candidate_gguf: impl AsRef<Path>,
    verdict: &GoNoGoVerdict,
    slot_dir: impl AsRef<Path>,
) -> Result<PromotedSlot, ExportError> {
    let candidate_gguf = candidate_gguf.as_ref();
    let slot_dir = slot_dir.as_ref();
    if verdict.decision != Decision::Go {
        return Err(ExportError::GateRejected);
    }
    let _header = verify_gguf_header(candidate_gguf)?;
    fs::create_dir_all(slot_dir).map_err(|source| ExportError::Io {
        path: slot_dir.display().to_string(),
        source,
    })?;

    let active_json_path = slot_dir.join("active.json");
    let previous = if active_json_path.is_file() {
        let raw = fs::read_to_string(&active_json_path).map_err(|source| ExportError::Io {
            path: active_json_path.display().to_string(),
            source,
        })?;
        let old: PromotedSlot = serde_json::from_str(&raw)?;
        Some(old.active_gguf)
    } else {
        None
    };

    let active_sha256 = sha256_file(candidate_gguf).map_err(|source| ExportError::Io {
        path: candidate_gguf.display().to_string(),
        source,
    })?;
    let slot = PromotedSlot {
        active_gguf: candidate_gguf.to_path_buf(),
        active_sha256,
        previous_gguf: previous,
    };

    let tmp_path = slot_dir.join(".active.json.tmp");
    let mut payload = serde_json::to_vec_pretty(&slot)?;
    payload.push(b'\n');
    fs::write(&tmp_path, payload).map_err(|source| ExportError::Io {
        path: tmp_path.display().to_string(),
        source,
    })?;
    fs::rename(&tmp_path, &active_json_path).map_err(|source| ExportError::Io {
        path: active_json_path.display().to_string(),
        source,
    })?;

    Ok(slot)
}

/// Atomically roll `slot_dir/active.json` back to `previous_gguf`.
///
/// # Errors
///
/// Returns [`ExportError::NoRollbackTarget`] if there is no previous model recorded.
pub fn rollback_promotion(slot_dir: impl AsRef<Path>) -> Result<PromotedSlot, ExportError> {
    let slot_dir = slot_dir.as_ref();
    let active_json_path = slot_dir.join("active.json");
    let raw = fs::read_to_string(&active_json_path).map_err(|source| ExportError::Io {
        path: active_json_path.display().to_string(),
        source,
    })?;
    let current: PromotedSlot = serde_json::from_str(&raw)?;
    let Some(prev) = current.previous_gguf else {
        return Err(ExportError::NoRollbackTarget(
            slot_dir.display().to_string(),
        ));
    };
    let active_sha256 = sha256_file(&prev).map_err(|source| ExportError::Io {
        path: prev.display().to_string(),
        source,
    })?;
    let restored = PromotedSlot {
        active_gguf: prev,
        active_sha256,
        previous_gguf: None,
    };
    let tmp_path = slot_dir.join(".active.json.tmp");
    let mut payload = serde_json::to_vec_pretty(&restored)?;
    payload.push(b'\n');
    fs::write(&tmp_path, payload).map_err(|source| ExportError::Io {
        path: tmp_path.display().to_string(),
        source,
    })?;
    fs::rename(&tmp_path, &active_json_path).map_err(|source| ExportError::Io {
        path: active_json_path.display().to_string(),
        source,
    })?;
    Ok(restored)
}
