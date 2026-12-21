# Start a strong-only quality-first stack: one 14B server with larger context + gateway.
# Stops the previous three-tier Vulkan product first (if running).
param([int]$Slots = 4, [int]$Context = 24576, [string]$GatewayConfig = 'configs\vulkan-strong-only.yaml', [string]$ModelPath = '')
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$exe = Join-Path $root '.tools\llama.cpp\llama-server.exe'
$py = Join-Path $root '.venv\Scripts\python.exe'
$logDir = Join-Path $root 'artifacts\logs'
$runDir = Join-Path $root 'artifacts\runtime'
New-Item -ItemType Directory -Force -Path $logDir,$runDir | Out-Null
if (-not (Test-Path $exe)) { throw 'llama.cpp Vulkan binaries are missing.' }
$stop = Join-Path $PSScriptRoot 'stop_vulkan_product.ps1'
if (Test-Path $stop) { & $stop | Out-Null }
Start-Sleep -Seconds 2
Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'llm_gateway.*--config' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Milliseconds 500
if ($ModelPath) { $model = $ModelPath } else { $model = Join-Path (Join-Path $root '.models\gguf') 'qwen2.5-14b-instruct-q5_k_m-00001-of-00003.gguf' }
if (-not (Test-Path $model)) { throw ('Strong model missing: ' + $model) }
$out = Join-Path $logDir 'vulkan_strong_only.out.log'
$err = Join-Path $logDir 'vulkan_strong_only.err.log'
$args = @('-m', ('"' + $model + '"'), '-ngl', '99', '-c', "$Context", '--host', '127.0.0.1', '--port', '8003', '--alias', 'qwen-strong', '-np', "$Slots")
$strong = Start-Process -FilePath $exe -WorkingDirectory (Split-Path $exe -Parent) -ArgumentList $args -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden -PassThru
$gwOut = Join-Path $logDir 'gateway_strong_only.out.log'
$gwErr = Join-Path $logDir 'gateway_strong_only.err.log'
$gw = Start-Process -FilePath $py -ArgumentList @('-m','llm_gateway','--config',$GatewayConfig) -WorkingDirectory $root -RedirectStandardOutput $gwOut -RedirectStandardError $gwErr -WindowStyle Hidden -PassThru
@{ started_at = (Get-Date).ToString('o'); mode = 'strong-only-quality'; context = $Context; slots = $Slots; processes = @(@{name='qwen-strong';pid=$strong.Id;port=8003},@{name='gateway';pid=$gw.Id;port=8000}) } | ConvertTo-Json -Depth 5 | Set-Content -Path (Join-Path $runDir 'strong_only_pids.json') -Encoding UTF8
Write-Host 'Starting strong-only quality stack (context $Context, $Slots slots)...'
$ready = $false
for ($i = 0; $i -lt 90; $i++) {
  Start-Sleep -Seconds 1
  try {
    $m = Invoke-RestMethod 'http://127.0.0.1:8003/v1/models' -TimeoutSec 2
    $g = Invoke-RestMethod 'http://127.0.0.1:8000/health' -TimeoutSec 2
    if ($g.status -eq 'ok' -and $g.default_policy -eq 'always_strong' -and $g.tiers.Count -eq 1) { $ready = $true; break }
  } catch { }
}
if ($ready) {
  Write-Host 'READY - strong-only quality mode on AMD Radeon Vulkan (14B, context $Context, $Slots slots).'
  Write-Host 'Open http://127.0.0.1:8000/docs. Stop with scripts\stop_strong_only_product.ps1.'
} else {
  Write-Host 'Strong-only stack still starting or failed. Check artifacts\logs\gateway_strong_only.err.log and vulkan_strong_only.err.log.'
}
