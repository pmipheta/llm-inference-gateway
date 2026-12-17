# ROCm / HIP Repair — Root Cause and Verified Fix

## Symptom

PyTorch reported torch.cuda.is_available() == True and named the AMD Radeon RX 9060 XT, but the first allocation or real generation died with Windows exception 0xC0000005 inside amdhip64_7.dll. The engine stopped after printing the first weight-loading progress. Windows Event Log recorded Application Error 1000 for python.exe in amdhip64_7.dll.

It was easy to misdiagnose this as a driver or hardware fault. Restarting the device, rolling back the driver, reinstalling AMD 26.12.1, rebooting, and even upgrading PyTorch did not fix it by themselves.

## Actual root cause

Running with AMD logging enabled showed the underlying error before the access violation:

    AMD_LOG_LEVEL=4
    comgr-compiler: failed to create temporary directory 'comgr-<pid>-<n>': permission denied
    Error: Creating the executable from ISA assembly text failed.
    Error: Failed to compile source (from CL or HIP source to LLVM IR).
    Couldn't create blit kernels!
    Could not create BlitManager!
    Couldn't create the device transfer manager!
    Windows fatal exception: access violation

AMD's COMGR compiler runtime needs a writable temporary directory to assemble its internal transfer kernels. The default temp location was not usable for this process, so ROCm could not create its BlitManager and later crashed in the HIP runtime. The GPU, Vulkan, and the model files were fine all along. Vulkan worked because it does not use this COMGR temporary-directory path.

## Fix applied

1. Created a known writable temp directory inside the project: artifacts/rocm_tmp.
2. Upgraded the project virtual environment only (.venv, leaving system Python untouched) to the current AMD wheels for Windows gfx1200:
   - torch 2.15.0+rocm10.2.0 (HIP 7.17.26434)
   - torchvision 0.29.2+rocm10.2.0
   - amd-torch-device-gfx1200 / amd-torch-device-gfx12-0 2.15.0+rocm10.2.0
   - amd-torchvision-device-gfx1200 0.29.2+rocm10.2.0
   - rocm-sdk-core / rocm-sdk-libraries / rocm-sdk-device-gfx1200 10.2.0 and rocm 10.2.0
   Wheels came from AMD's official stable repositories:
   - https://stable.repo.amd.com/rocm/pytorch/whl-next/
   - https://stable.repo.amd.com/rocm/core/whl-next/
3. Set these process environment variables before starting the engine:
   - TEMP=<project>/artifacts/rocm_tmp
   - TMP=<same>
   - TMPDIR=<same>
   - ROCM_COMGR_TEMP_DIR=<same>
4. Restarted the native engine and gateway.

The upgrade was needed partly because the old October ROCm 10.0 runtime was paired with system torchvision from the same old build. Installing newer torch alone made torchvision incompatible, so the matching torchvision and its gfx1200 device kernels were installed too. The project .venv now contains the complete matching stack.

## Verification after the fix

- torch 2.15.0+rocm10.2.0, HIP 7.17.26434, torchvision 0.29.2+rocm10.2.0, transformers 5.8.0.
- torch.cuda.is_available() True, device AMD Radeon RX 9060 XT, free 15.78 GiB of 15.92 GiB before model load.
- torch.ones(4, device='cuda') succeeded; a 1024 x 1024 FP32 matmul on GPU succeeded and synchronized.
- Native engine logs: qwen-small Qwen2.5-0.5B-Instruct loaded on cuda bfloat16 in 4.9 s; qwen-strong Qwen2.5-3B-Instruct loaded on cuda bfloat16 in 16.8–20.1 s; both ready in about 28–32 s total; 8.824 GiB VRAM free after both loaded.
- GET http://127.0.0.1:8001/health returned ready=true, gpu_name=AMD Radeon RX 9060 XT, torch_version=2.15.0+rocm10.2.0.
- Through the gateway: auto extraction routed to small and returned valid JSON; auto classification routed to strong and returned 'billing' or 'technical'; strong math answered 42; cache repeat was a hit with zero estimated cost; SSE stream returned '1 2 3 4 5' with final usage. All responses HTTP 200.

## How to start native ROCm from now on

From the project root in PowerShell:

    powershell -ExecutionPolicy Bypass -File scripts\start_rocm_product.ps1

Wait for READY. It starts the engine on port 8001 and gateway on port 8000, with the temp-directory environment set automatically. Open http://127.0.0.1:8000/docs.

To stop:

    powershell -ExecutionPolicy Bypass -File scripts\stop_rocm_product.ps1

Do not run the ROCm stack and Vulkan stack at the same time: both use ports 8000/8001. Stop one before starting the other. The Vulkan path remains available as a faster quantized alternative and as a fallback if a future driver update breaks HIP again.
