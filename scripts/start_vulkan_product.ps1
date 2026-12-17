# One-command start for the working AMD GPU (Vulkan llama.cpp) setup on this PC.
# Starts Qwen2.5-0.5B (port 8001), Qwen2.5-3B (port 8002), and the FastAPI gateway (port 8000).
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$exe = Join-Path $root '.tools\llama.cpp\llama-server.exe'
$py = Join-Path $root '.venv\Scripts\python.exe'
$logDir = Join-Path $root 'artifacts\logs'
$runDir = Join-Path $root 'artifacts\runtime'
New-Item -ItemType Directory -Force -Path $logDir,$runDir | Out-Null
if (-not (Test-Path $exe)) { throw 'llama.cpp Vulkan binaries are missing. Download llama-b13385-bin-win-vulkan-x64.zip and extract to .tools\llama.cpp.' }
$servers = @(
  @{ Name='small';  Model='qwen2.5-0.5b-instruct-q4_k_m.gguf'; Port=8001; Alias='qwen-small';  Ctx='4096' },
  @{ Name='strong'; Model='qwen2.5-3b-instruct-q4_k_m.gguf';   Port=8002; Alias='qwen-strong'; Ctx='8192' }
)
$started = @()
foreach ($s in $servers) {
  $model = Join-Path (Join-Path $root '.models\gguf') $s.Model
  if (-not (Test-Path $model)) { throw ('Model file missing: ' + $model + '. Run python scripts\download_gguf_models.py') }
  $out = Join-Path $logDir ('vulkan_' + $s.Name + '.out.log')
  $err = Join-Path $logDir ('vulkan_' + $s.Name + '.err.log')
  $args = @('-m', ('"' + $model + '"'), '-ngl', '99', '-c', $s.Ctx, '--host', '127.0.0.1', '--port', [string]$s.Port, '--alias', $s.Alias, '-np', '2')
  $p = Start-Process -FilePath $exe -WorkingDirectory (Split-Path $exe -Parent) -ArgumentList $args -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden -PassThru
  $started += @{ name = $s.Alias; pid = $p.Id }
}
$gwOut = Join-Path $logDir 'gateway_vulkan.out.log'
$gwErr = Join-Path $logDir 'gateway_vulkan.err.log'
$gw = Start-Process -FilePath $py -ArgumentList @('-m','llm_gateway','--config','configs\vulkan.yaml') -WorkingDirectory $root -RedirectStandardOutput $gwOut -RedirectStandardError $gwErr -WindowStyle Hidden -PassThru
$started += @{ name = 'gateway'; pid = $gw.Id }
@{ started_at = (Get-Date).ToString('o'); processes = $started } | ConvertTo-Json -Depth 4 | Set-Content -Path (Join-Path $runDir 'vulkan_pids.json') -Encoding UTF8
Write-Host 'Starting the AMD Vulkan GPU model servers and gateway...'
$ready = $false
for ($i = 0; $i -lt 60; $i++) {
  Start-Sleep -Seconds 1
  try {
    $null = Invoke-RestMethod 'http://127.0.0.1:8001/v1/models' -TimeoutSec 2
    $null = Invoke-RestMethod 'http://127.0.0.1:8002/v1/models' -TimeoutSec 2
    $g = Invoke-RestMethod 'http://127.0.0.1:8000/health' -TimeoutSec 2
    if ($g.status -eq 'ok') { $ready = $true; break }
  } catch { }
}
if ($ready) {
  Write-Host 'READY - the product is using the AMD Radeon GPU through Vulkan.'
  Write-Host 'Open in your browser: http://127.0.0.1:8000/docs'
  Write-Host 'Stop later with: powershell -ExecutionPolicy Bypass -File scripts\stop_vulkan_product.ps1'
} else {
  Write-Host 'Servers are still starting or something failed. Check logs in artifacts\logs and try opening http://127.0.0.1:8000/docs in a few seconds.'
}
