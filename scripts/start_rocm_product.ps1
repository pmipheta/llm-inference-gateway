# One-command start for the native ROCm / PyTorch GPU path on this PC.
# Starts the Transformers engine (both bf16 models on GPU, port 8001) and the gateway (port 8000).
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root '.venv\Scripts\python.exe'
$logDir = Join-Path $root 'artifacts\logs'
$runDir = Join-Path $root 'artifacts\runtime'
$tmp = Join-Path $root 'artifacts\rocm_tmp'
New-Item -ItemType Directory -Force -Path $logDir,$runDir,$tmp | Out-Null
if (-not (Test-Path $py)) { throw 'Project Python environment is missing. See README.' }
# Critical fix: AMD COMGR must create temp files in a writable directory.
$env:TEMP = $tmp
$env:TMP = $tmp
$env:TMPDIR = $tmp
$env:ROCM_COMGR_TEMP_DIR = $tmp
$env:HF_HOME = Join-Path $root '.models\hf'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$engineOut = Join-Path $logDir 'rocm_engine.out.log'
$engineErr = Join-Path $logDir 'rocm_engine.err.log'
$gatewayOut = Join-Path $logDir 'rocm_gateway.out.log'
$gatewayErr = Join-Path $logDir 'rocm_gateway.err.log'
$engine = Start-Process -FilePath $py -ArgumentList @('-m','llm_gateway.engine','--config','configs\amd.engine.yaml') -WorkingDirectory $root -RedirectStandardOutput $engineOut -RedirectStandardError $engineErr -WindowStyle Hidden -PassThru
$gateway = Start-Process -FilePath $py -ArgumentList @('-m','llm_gateway','--config','configs\amd.rocm.yaml') -WorkingDirectory $root -RedirectStandardOutput $gatewayOut -RedirectStandardError $gatewayErr -WindowStyle Hidden -PassThru
@(
  @{ name = 'rocm-engine'; pid = $engine.Id; port = 8001 },
  @{ name = 'gateway'; pid = $gateway.Id; port = 8000 }
) | ConvertTo-Json -Depth 4 | Set-Content -Path (Join-Path $runDir 'rocm_pids.json') -Encoding UTF8
Write-Host 'Starting the native ROCm PyTorch GPU engine (bfloat16 models) and gateway...'
$ready = $false
for ($i = 0; $i -lt 100; $i++) {
  Start-Sleep -Seconds 1
  try {
    $engineHealth = Invoke-RestMethod 'http://127.0.0.1:8001/health' -TimeoutSec 2
    $gatewayHealth = Invoke-RestMethod 'http://127.0.0.1:8000/health' -TimeoutSec 2
    if ($engineHealth.ready -eq $true -and $gatewayHealth.status -eq 'ok') { $ready = $true; break }
  } catch { }
}
if ($ready) {
  Write-Host ('READY - native ROCm GPU is active on ' + $engineHealth.gpu_name + '.')
  Write-Host ('Models: ' + (($engineHealth.models.PSObject.Properties | ForEach-Object { $_.Name + ' on ' + $_.Value.device + ' ' + $_.Value.dtype }) -join ', '))
  Write-Host 'Open in your browser: http://127.0.0.1:8000/docs'
  Write-Host 'Stop later with: powershell -ExecutionPolicy Bypass -File scripts\stop_rocm_product.ps1'
} else {
  Write-Host 'Still starting or startup failed. Check artifacts\logs\rocm_engine.err.log and rocm_gateway.err.log.'
}
