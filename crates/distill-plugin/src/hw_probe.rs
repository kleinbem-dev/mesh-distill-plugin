//! Hardware, memory, power-rail, and toolchain preflight (`mesh-distill check`).

use std::fs;
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};

/// Detected GPU device summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    /// Device model name reported by `nvidia-smi`.
    pub name: String,
    /// Total VRAM (or unified memory on Tegra) in MiB.
    pub vram_total_mib: Option<u64>,
    /// Free VRAM in MiB when reported by `nvidia-smi`.
    pub vram_free_mib: Option<u64>,
    /// Whether GPU and CPU share unified system RAM (`nvidia,tegra`).
    pub unified_memory: bool,
}

/// Complete host preflight report emitted by `mesh-distill check`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightReport {
    /// Operating system identifier (`"linux"`, `"macos"`, etc.).
    pub os: String,
    /// CPU architecture (`"x86_64"`, `"aarch64"`, etc.).
    pub arch: String,
    /// Total host RAM in MiB (`MemTotal`).
    pub mem_total_mib: Option<u64>,
    /// Available host RAM in MiB (`MemAvailable`).
    pub mem_available_mib: Option<u64>,
    /// Free swap capacity in MiB (`SwapFree`).
    pub swap_free_mib: Option<u64>,
    /// Whether the host is an NVIDIA Jetson / Tegra board.
    pub jetson_tegra: bool,
    /// Instantaneous Jetson INA3221 board power draw in milliwatts.
    pub board_power_mw: Option<u64>,
    /// Probed NVIDIA GPU devices.
    pub gpus: Vec<GpuDeviceInfo>,
    /// Detected `mesh-llm --version` banner.
    pub mesh_llm_version: Option<String>,
    /// Detected `jq --version` banner.
    pub jq_version: Option<String>,
    /// Whether `skippy-quantize` was found on `PATH`.
    pub skippy_quantize_found: bool,
    /// Whether `llama-quantize` was found on `PATH`.
    pub llama_quantize_found: bool,
    /// Detected Python interpreter version for isolated GPU worker runs.
    pub worker_python_version: Option<String>,
}

fn parse_meminfo_kb(contents: &str, key: &str) -> Option<u64> {
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            return rest
                .split_whitespace()
                .next()
                .and_then(|n| n.parse::<u64>().ok());
        }
    }
    None
}

fn cmd_first_line(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .next()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn cmd_exists(program: &str, arg: &str) -> bool {
    Command::new(program)
        .arg(arg)
        .output()
        .is_ok_and(|o| o.status.success())
}

fn probe_jetson_ina3221_mw() -> Option<u64> {
    let base = Path::new("/sys/bus/i2c/drivers/ina3221");
    let entries = fs::read_dir(base).ok()?;
    for entry in entries.flatten() {
        let hwmon_root = entry.path().join("hwmon");
        let Ok(hwmons) = fs::read_dir(hwmon_root) else {
            continue;
        };
        for hm in hwmons.flatten() {
            let dir = hm.path();
            let mv = fs::read_to_string(dir.join("in1_input"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok());
            let ma = fs::read_to_string(dir.join("curr1_input"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok());
            if let (Some(v), Some(i)) = (mv, ma) {
                return Some((v * i) / 1_000);
            }
        }
    }
    None
}

fn probe_nvidia_gpus(jetson_tegra: bool, mem_total_mib: Option<u64>) -> Vec<GpuDeviceInfo> {
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut gpus = Vec::new();
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.is_empty() || parts[0].is_empty() {
            continue;
        }
        let total = parts
            .get(1)
            .and_then(|s| s.parse::<u64>().ok())
            .or(if jetson_tegra { mem_total_mib } else { None });
        let free = parts.get(2).and_then(|s| s.parse::<u64>().ok());
        gpus.push(GpuDeviceInfo {
            name: parts[0].to_string(),
            vram_total_mib: total,
            vram_free_mib: free,
            unified_memory: jetson_tegra,
        });
    }
    gpus
}

/// Probe host RAM, swap, GPU/Jetson topology, INA3221 power telemetry, and required CLI tools.
#[must_use]
pub fn run_preflight(mesh_llm_bin: &str, worker_python: &str) -> PreflightReport {
    let meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let mem_total_mib = parse_meminfo_kb(&meminfo, "MemTotal:").map(|k| k / 1024);
    let mem_available_mib = parse_meminfo_kb(&meminfo, "MemAvailable:").map(|k| k / 1024);
    let swap_free_mib = parse_meminfo_kb(&meminfo, "SwapFree:").map(|k| k / 1024);

    let jetson_tegra = Path::new("/etc/nv_tegra_release").is_file()
        || fs::read_to_string("/proc/device-tree/compatible")
            .is_ok_and(|c| c.contains("nvidia,tegra"));
    let board_power_mw = if jetson_tegra {
        probe_jetson_ina3221_mw()
    } else {
        None
    };

    PreflightReport {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        mem_total_mib,
        mem_available_mib,
        swap_free_mib,
        jetson_tegra,
        board_power_mw,
        gpus: probe_nvidia_gpus(jetson_tegra, mem_total_mib),
        mesh_llm_version: cmd_first_line(mesh_llm_bin, &["--version"]),
        jq_version: cmd_first_line("jq", &["--version"]),
        skippy_quantize_found: cmd_exists("skippy-quantize", "--help"),
        llama_quantize_found: cmd_exists("llama-quantize", "--help"),
        worker_python_version: cmd_first_line(worker_python, &["--version"]),
    }
}
