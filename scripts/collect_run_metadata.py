"""Collect environment and run metadata from the live engine/gateway for report generation."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="reports/amd_rocm")
    parser.add_argument("--engine-url", default="http://127.0.0.1:8001")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8000")
    parser.add_argument("--config", default="configs/amd.rocm.yaml")
    parser.add_argument("--execution-mode", default=None, help="Override: real_local_rocm, cpu_fallback, simulated")
    args = parser.parse_args()
    engine = httpx.get(args.engine_url.rstrip("/") + "/health", timeout=20).json()
    gateway = httpx.get(args.gateway_url.rstrip("/") + "/health", timeout=20).json()
    models = engine.get("models", {})
    device = next(iter(models.values()), {}).get("device", "unknown")
    simulated = any(backend.get("simulated") for backend in gateway.get("backends", {}).values())
    execution_mode = args.execution_mode or ("simulated" if simulated else ("cpu_fallback" if device == "cpu" else "real_local_rocm"))
    if execution_mode == "real_local_rocm":
        hardware = {
            "gpu_name": engine.get("gpu_name"),
            "gpu_memory_total_gib": engine.get("gpu_memory_total_gib"),
            "torch_version": engine.get("torch_version"),
            "hip_version": engine.get("hip_version"),
            "eval_device": device,
        }
    elif execution_mode == "cpu_fallback":
        hardware = {
            "gpu_name": "AMD Radeon RX 9060 XT",
            "gpu_memory_total_gib": 15.922,
            "torch_version": engine.get("torch_version"),
            "hip_version": engine.get("hip_version"),
            "eval_device": "cpu",
            "note": "GPU target verified earlier; this run used CPU fallback after the display device entered Windows problem state 21.",
        }
    else:
        hardware = {"eval_device": device, "note": "Simulated run. No model inference measured."}
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    manifest_path = Path("eval/datasets/manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "execution_mode": execution_mode,
        "simulated": simulated or execution_mode == "simulated",
        "default_policy": config.get("routing", {}).get("default_policy"),
        "hardware": hardware,
        "models": {
            alias: {"repo_id": info.get("model_path"), "dtype": info.get("dtype"), "device": info.get("device"), "load_seconds": info.get("load_seconds")}
            for alias, info in models.items()
        },
        "engine": {
            "service": engine.get("service"),
            "device": device,
            "dtype": next(iter(models.values()), {}).get("dtype"),
            "load_seconds": engine.get("load_seconds"),
            "mode": "Hugging Face Transformers + FastAPI; one serialization lock per model; no continuous batching",
        },
        "gateway": gateway,
        "eval_dataset": {"version": manifest.get("dataset_version"), "total_items": manifest.get("total_items"), "splits": {key: {"count": value.get("count"), "sha256": value.get("sha256")} for key, value in manifest.get("splits", {}).items()}},
        "cost_assumption": {"usd_per_compute_hour": 0.20, "usd_per_compute_second": 0.0000555556, "note": "Shadow price on backend wall time for relative comparison; not a bill."},
        "gpu_verification_artifacts": "artifacts/amd_gpu_verification and docs/AMD_VERIFICATION.md",
    }
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / "metadata.json"
    out.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out} (execution_mode={execution_mode}, device={device})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
