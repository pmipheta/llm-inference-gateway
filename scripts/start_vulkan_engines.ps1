# Launch both llama.cpp Vulkan model servers on the Radeon GPU (Windows).
# Usage: powershell -ExecutionPolicy Bypass -File scripts\start_vulkan_engines.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$exe = Join-Path $root '.tools\llama.cpp\llama-server.exe'
$logDir = Join-Path $root 'artifacts\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
if (-not (Test-Path $exe)) { throw 'llama.cpp Vulkan binaries are missing. Download llama-b13385-bin-win-vulkan-x64.zip and extract to .tools\llama.cpp (see README).' }
$servers = @(
  @{ Name='small';  Model='qwen2.5-0.5b-instruct-q4_k_m.gguf'; Port=8001; Alias='qwen-small';  Ctx='4096' },
  @{ Name='strong'; Model='qwen2.5-3b-instruct-q4_k_m.gguf';   Port=8002; Alias='qwen-strong'; Ctx='8192' }
)
foreach ($s in $servers) {
  $model = Join-Path (Join-Path $root '.models\gguf') $s.Model
  if (-not (Test-Path $model)) { throw ('Model file missing: ' + $model + '. Run python scripts\download_gguf_models.py') }
  $args = @('-m', $model, '-ngl', '99', '-c', $s.Ctx, '--host', '127.0.0.1', '--port', [string]$s.Port, '--alias', $s.Alias, '-np', '2')
  $out = Join-Path $logDir ('vulkan_' + $s.Name + '.out.log')
  $err = Join-Path $logDir ('vulkan_' + $s.Name + '.err.log')
  $p = Start-Process -FilePath $exe -WorkingDirectory (Split-Path $exe -Parent) -ArgumentList $args -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden -PassThru
  Write-Host ('Started ' + $s.Alias + ' on port ' + $s.Port + ' (PID ' + $p.Id + ')')
}
Write-Host 'Both Vulkan model servers are starting on the Radeon GPU. First load can take 10-30 seconds.'
Write-Host 'Check: http://127.0.0.1:8001/health and http://127.0.0.1:8002/health'
Write-Host 'Then in another terminal start the gateway: .\.venv\Scripts\python.exe -m llm_gateway --config configs\vulkan.yaml'
