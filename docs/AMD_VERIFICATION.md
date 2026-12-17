# AMD Radeon RX 9060 XT verification notes

## Verified live on the actual GPU

The host exposes the Radeon through PyTorch ROCm's cuda-compatible API:

- torch 2.13.0+rocm10.0.0, HIP 7.15.26333
- torch.cuda.is_available() True; device name "AMD Radeon RX 9060 XT"; gfx1200; bfloat16 supported
- visible VRAM 15.92 GiB, about 15.78 GiB free at first probe

With the bundled ROCm engine (configs/amd.engine.yaml, device: cuda, dtype: bfloat16):

- Both models loaded concurrently on the GPU in 33.0 s total (qwen-small 5.3 s, qwen-strong 18.0 s, plus startup).
- GPU health after load reported about 8.82 GiB free of 15.92 GiB, consistent with roughly 7 GiB of bf16 weights plus runtime/KV overhead.
- Direct engine smoke test: 17 + 25 answered "42" by both models. Strong answered in 0.5 s warm; small first call took 9.4 s (warm-up/compile effects), later calls were fast.
- Streaming smoke test for qwen-small 0.5B produced SSE chunks '1 ', '2 ', '3 ', '4 ', '5' joined to "1 2 3 4 5", final usage and finish_reason stop.
- Through the gateway, small and strong both answered 17, and an auto request routed by rule to small returned a JSON extraction. Real latency at warm cache from that interactive test was roughly 0.1 s for a short answer; these are anecdotes, not benchmark percentiles.

## What interrupted full GPU measurement

A first real dev evaluation of always-small with Qwen2.5-0.5B-Instruct completed 100/100 requests on the GPU with 0 errors in 51.1 s wall time. That early pilot used the initial dataset and stricter first-pass grader; its preserved summary is at artifacts/amd_gpu_verification/dev_small_initial_summary.json and is not directly comparable to the final grader/dataset. It was used to find grader issues (correct short answers phrased in sentences were being under-counted) and too-small output budgets; both were fixed on dev before freezing the final dataset.

During preparation of the next run, the long-running ROCm engine background process ended and the Radeon display device entered Windows problem state 21 (CM_PROB_WILL_BE_REMOVED). A fresh PyTorch process then reported torch.cuda.is_available() False and device count 0. pnputil /restart-device and /scan-devices were denied because the session lacks administrator privilege. Recovery requires an elevated device restart or a machine reboot, neither of which this agent should do unattended. The exact native fault is not established beyond the device state and traceback tail; a background job lifetime limit may also have contributed. The gateway and backend code were not implicated by unit tests or by the successfully completed GPU pilot.

To keep the evaluation honest and moving, the complete dev/test policy comparison was executed with the same engine code and the same real Qwen weights on CPU fallback (configs/cpu.fallback.engine.yaml). The CPU engine loaded both models in about 27 s first time and served all dev/test requests without errors. Those are real model outputs, not mock data, but CPU latency and cost proxy numbers must not be presented as Radeon GPU performance. The final measured report is therefore labelled as a CPU fallback evaluation.

## Rerun on GPU after reboot

1. Confirm the GPU is visible: python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))" → True AMD Radeon RX 9060 XT.
2. Start a fresh engine in its own terminal: $env:HF_HOME=<project>/.models/hf; python -m llm_gateway.engine --config configs/amd.engine.yaml. Wait for /health ready true. Do not run an engine more than about 20 minutes in this harness if background jobs have a lifetime limit; restart between phases to be safe.
3. Start a fresh gateway with configs/amd.rocm.yaml (learned artifact is committed).
4. Use a fresh output directory, e.g. reports/amd_rocm_gpu, with the exact commands in README sections 5 and 6. Run baselines, training (optional; already reproducible), held-out policies, load tests, metadata collection, report generation.
5. Ensure metadata.execution_mode is real_local_rocm and the report header says GPU/ROCm, not CPU fallback, before quoting GPU latency numbers or adding them to a resume. The verified CPU fallback report remains separate evidence of model quality and system correctness.

## What can honestly go on a resume now

- Built and tested the gateway and native ROCm engine; verified real AMD RX 9060 XT execution, including serving both Qwen models, streaming, and a 100-prompt real dev run.
- The full held-out quality/cost/router evaluation reported in reports/cpu_fallback used real models on CPU fallback after the driver fault. Phrase those numbers as CPU-fallback measurements, not GPU benchmark results.
- After reboot and a fresh GPU run, regenerate the report and then update resume bullets with GPU latency/throughput numbers. Do not invent or transplant CPU figures.


## Post-reboot retry (observed after the report was written)

After rebooting, a fresh PyTorch probe again saw torch.cuda.is_available() == True and the AMD Radeon RX 9060 XT. The engine was restarted with offline environment flags. It printed the first model's weight-loading progress, then produced no further output. The process was gone and port 8001 was not listening. Windows Application Event Log showed three Application Error 1000 events: python.exe faulting in amdhip64_7.dll with exception code 0xc0000005, at 05:05:09 (first attempt), 05:07:53 (second attempt), and 05:09:36 (a minimal torch.ones(..., device="cuda") probe). pnputil listed the Radeon as Status Started/Disconnected after the crash, but a simple GPU allocation still failed/crashed. This is a native ROCm/driver fault, not a gateway hang. Do not keep relaunching the GPU engine until the AMD driver and matching ROCm PyTorch installation are repaired. Use the CPU fallback commands below meanwhile.

### Run the product now on CPU fallback

Terminal 1 (PowerShell, from the project folder):

    $env:HF_HOME = (Join-Path (Get-Location) ".models\hf")
    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
    .\.venv\Scripts\python.exe -m llm_gateway.engine --config configs\cpu.fallback.engine.yaml

Wait for Engine ready and Uvicorn running on http://127.0.0.1:8001 (about 30-55 s). Keep it open. Terminal 2:

    .\.venv\Scripts\python.exe -m llm_gateway --config configs\amd.rocm.yaml

Wait for Uvicorn running on http://127.0.0.1:8000, then open http://127.0.0.1:8000/docs. The gateway backend name "rocm" is only a label; it points to the local URL on port 8001 where the CPU engine is listening. Responses from this setup are real model outputs but CPU-slow, consistent with the labelled CPU-fallback report.


## RESOLVED — native ROCm is working again (2026-12-17)

The crash was caused by AMD COMGR being unable to create its compiler temporary directory. With AMD_LOG_LEVEL=4 the real error was visible before the access violation:

    comgr-compiler: failed to create temporary directory 'comgr-<pid>-<n>': permission denied
    Error: Creating the executable from ISA assembly text failed.
    Couldn't create blit kernels!
    Could not create BlitManager!
    Couldn't create device transfer manager!

The engine and PyTorch were therefore not failing because of a dead GPU. After creating a known writable project directory artifacts/rocm_tmp, setting TEMP/TMP/TMPDIR/ROCM_COMGR_TEMP_DIR to it, and upgrading the project .venv to AMD's current ROCm 10.2 wheels (torch 2.15.0+rocm10.2.0, torchvision 0.29.2+rocm10.2.0, matching gfx1200 device wheels, rocm-sdk 10.2.0), native GPU inference works:

- torch.cuda.is_available() True; AMD Radeon RX 9060 XT; 15.78 GiB free of 15.92 GiB before load; tensor allocation and 1024x1024 matmul succeeded.
- Native engine loaded qwen-small and qwen-strong in bfloat16 on cuda, ready in about 28–32 s total; GPU health reported 8.824 GiB free after both models loaded.
- Gateway + ROCm engine real requests: structured JSON extraction, classification, strong math (42), cache hit, and SSE streaming all succeeded HTTP 200. Warm short strong responses took about 0.08–0.12 s; first small warm-up took about 2.7 s.
- A separate Vulkan llama.cpp path also runs both quantized Q4_K_M models on the same GPU and is faster (optimized quantized kernels, two parallel slots) while remaining available as fallback.

Use scripts/start_rocm_product.ps1 for native ROCm or scripts/start_vulkan_product.ps1 for Vulkan. Full details and measurements are in docs/ROCM_GPU_FIX.md, reports/rocm_gpu_fixed/README.md and reports/vulkan_gpu/README.md. The CPU-fallback evaluation report remains a historical record of the period when ROCm was broken; it is not evidence that the GPU is still unusable.
