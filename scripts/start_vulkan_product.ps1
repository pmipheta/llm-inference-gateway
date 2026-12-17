# One-command start for the Option B three-tier AMD GPU (Vulkan llama.cpp) setup on this PC.
#   small  = Qwen2.5-0.5B-Instruct Q4_K_M on port 8001 (fast extraction/formatting)
#   medium = Qwen2.5-3B-Instruct   Q4_K_M on port 8002 (classification/simple QA)
#   strong = Qwen2.5-14B-Instruct  Q5_K_M on port 8003 (hard reasoning/math/code)
# The FastAPI gateway runs on port 8000 with configs/vulkan.yaml.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$exe = Join-Path $root '.tools\llama.cpp\llama-server.exe'
$py = Join-Path $root '.venv\Scripts\python.exe'
$logDir = Join-Path $root 'artifacts\logs'
$runDir = Join-Path $root 'artifacts\runtime'
New-Item -ItemType Directory -Force -Path $logDir,$runDir | Out-Null
if (-not (Test-Path $exe)) { throw 'llama.cpp Vulkan binaries are missing. Download llama-b13385-bin-win-vulkan-x64.zip and extract to .tools\llama.cpp.' }
$servers = @(
  @{ Name='small';  Model='qwen2.5-0.5b-instruct-q4_k_m.gguf';                  Port=8001; Alias='qwen-small';  Ctx='2048'; Np='2'; Extra=@() },
  @{ Name='medium'; Model='qwen2.5-3b-instruct-q4_k_m.gguf';                    Port=8002; Alias='qwen-medium'; Ctx='4096'; Np='4'; Extra=@() },
  @{ Name='strong'; Model='qwen2.5-14b-instruct-q5_k_m-00001-of-00003.gguf';    Port=8003; Alias='qwen-strong'; Ctx='4096'; Np='2'; Extra=@() }
)
$started = @()
foreach ($s in $servers) {
  $model = Join-Path (Join-Path $root '.models\gguf') $s.Model
  if (-not (Test-Path $model)) { throw ('Model file missing: ' + $model + '. Run python scripts\download_gguf_models.py') }
  $out = Join-Path $logDir ('vulkan_' + $s.Name + '.out.log')
  $err = Join-Path $logDir ('vulkan_' + $s.Name + '.err.log')
  $args = @('-m', ('"' + $model + '"'), '-ngl', '99', '-c', $s.Ctx, '--host', '127.0.0.1', '--port', [string]$s.Port, '--alias', $s.Alias, '-np', $s.Np) + $s.Extra
  $p = Start-Process -FilePath $exe -WorkingDirectory (Split-Path $exe -Parent) -ArgumentList $args -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden -PassThru
  $started += @{ name = $s.Alias; pid = $p.Id; port = $s.Port }
}
$gwOut = Join-Path $logDir 'gateway_vulkan.out.log'
$gwErr = Join-Path $logDir 'gateway_vulkan.err.log'
$gw = Start-Process -FilePath $py -ArgumentList @('-m','llm_gateway','--config','configs\vulkan.yaml') -WorkingDirectory $root -RedirectStandardOutput $gwOut -RedirectStandardError $gwErr -WindowStyle Hidden -PassThru
$started += @{ name = 'gateway'; pid = $gw.Id; port = 8000 }
@{ started_at = (Get-Date).ToString('o'); mode = 'option-b-3-tier'; processes = $started } | ConvertTo-Json -Depth 4 | Set-Content -Path (Join-Path $runDir 'vulkan_pids.json') -Encoding UTF8
Write-Host 'Starting three AMD Vulkan GPU model servers (0.5B, 3B, 14B Q5_K_M) and the gateway...'
Write-Host 'Loading the 14B model may take a while on first start.'
$ready = $false
for ($i = 0; $i -lt 150; $i++) {
  Start-Sleep -Seconds 1
  try {
    $m1 = Invoke-RestMethod 'http://127.0.0.1:8001/v1/models' -TimeoutSec 2
    $m2 = Invoke-RestMethod 'http://127.0.0.1:8002/v1/models' -TimeoutSec 2
    $m3 = Invoke-RestMethod 'http://127.0.0.1:8003/v1/models' -TimeoutSec 2
    $g = Invoke-RestMethod 'http://127.0.0.1:8000/health' -TimeoutSec 2
    if ($g.status -eq 'ok' -and $g.tiers -contains 'medium' -and $g.tiers -contains 'strong') { $ready = $true; break }
  } catch { }
}
if ($ready) {
  Write-Host 'READY - Option B is running on the AMD Radeon GPU through Vulkan.'
  Write-Host 'Tiers: small (0.5B fast) | medium (3B balanced) | strong (14B Q5_K_M)'
  Write-Host 'Open in your browser: http://127.0.0.1:8000/docs'
  Write-Host 'Stop later with: powershell -ExecutionPolicy Bypass -File scripts\stop_vulkan_product.ps1'
} else {
  Write-Host 'Servers are still starting or something failed. Check artifacts\logs\vulkan_*.err.log and gateway_vulkan.err.log.'
}
