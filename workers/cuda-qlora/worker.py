#!/usr/bin/env python3
"""Process-isolated GPU QLoRA SFT + #3298 DPO + SafeTensors fusion worker.

Spawned on demand by `mesh-distill`'s Rust `TrainerSupervisor` in its own Unix process
group (`process_group(0)`). When local Mesh-LLM inference begins, the Rust supervisor
sends SIGKILL to the process group and reaps it synchronously so 100% of VRAM and CUDA
driver context are reclaimed immediately (`0 MB` idle GPU memory).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _repo_gate0_src() -> Path:
    return Path(__file__).resolve().parents[2] / "benchmarks" / "gate0" / "src"


def _select_preset() -> str:
    if Path("/etc/nv_tegra_release").is_file():
        return "orin-nano-8gb"
    try:
        import torch  # pyright: ignore[reportMissingImports]

        if torch.cuda.is_available():
            total_bytes = torch.cuda.get_device_properties(0).total_memory
            if total_bytes < 16 * 1024 * 1024 * 1024:
                return "orin-nano-8gb"
    except (ImportError, RuntimeError, AttributeError):
        return "cloud-24gb"
    return "cloud-24gb"


def run_worker_job(envelope: dict[str, Any]) -> None:
    gate0_src = _repo_gate0_src()
    if gate0_src.is_dir():
        sys.path.insert(0, str(gate0_src))

    from mesh_moa_distill import fuse_and_export, train_dpo, train_lora  # type: ignore[import-not-found]

    spec = envelope["spec"]
    base_model = str(spec["base_model"])
    sft_path = Path(spec["train_sft_path"])
    dpo_path_raw = spec.get("train_dpo_path")
    out_dir = Path(spec["output_dir"])
    sft_dir = out_dir / "sft"
    sft_adapter = sft_dir / "adapter"

    if not (sft_adapter / "adapter_model.safetensors").is_file():
        sft_rc = train_lora.main(
            [
                "--model",
                base_model,
                "--preset",
                _select_preset(),
                "--max-seq-len",
                str(spec["max_seq_len"]),
                "--lora-r",
                str(spec["lora_r"]),
                "--lora-alpha",
                str(spec["lora_alpha"]),
                "--lr",
                str(spec["learning_rate"]),
                "--epochs",
                str(spec["sft_epochs"]),
                "--train-file",
                str(sft_path),
                "--output-dir",
                str(sft_dir),
            ]
        )
        if sft_rc != 0:
            raise RuntimeError(f"train_lora exited with {sft_rc}")

    final_adapter = sft_adapter
    if dpo_path_raw:
        dpo_path = Path(dpo_path_raw)
        if dpo_path.is_file() and dpo_path.stat().st_size > 0:
            dpo_dir = out_dir / "dpo"
            dpo_adapter = dpo_dir / "adapter"
            if not (dpo_adapter / "adapter_model.safetensors").is_file():
                dpo_rc = train_dpo.main(
                    [
                        "--base-model",
                        base_model,
                        "--sft-adapter-dir",
                        str(final_adapter),
                        "--dpo-file",
                        str(dpo_path),
                        "--output-dir",
                        str(dpo_dir),
                        "--max-seq-len",
                        str(spec["max_seq_len"]),
                        "--beta",
                        str(spec["dpo_beta"]),
                        "--lr",
                        str(spec["dpo_learning_rate"]),
                        "--epochs",
                        str(spec["dpo_epochs"]),
                    ]
                )
                if dpo_rc != 0:
                    raise RuntimeError(f"train_dpo exited with {dpo_rc}")
            final_adapter = dpo_adapter

    fuse_rc = fuse_and_export.main(
        [
            "--base-model",
            base_model,
            "--adapter-dir",
            str(final_adapter),
            "--work-dir",
            str(out_dir / "export"),
            "--skip-quantize",
        ]
    )
    if fuse_rc != 0:
        raise RuntimeError(f"fuse_and_export exited with {fuse_rc}")


def main() -> int:
    line = sys.stdin.readline()
    if not line.strip():
        print("missing worker job envelope on stdin", file=sys.stderr)
        return 2
    envelope = json.loads(line)
    run_worker_job(envelope)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
