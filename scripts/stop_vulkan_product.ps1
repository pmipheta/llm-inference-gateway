# Stop the Vulkan model servers and gateway started by start_vulkan_product.ps1.
$root = Split-Path $PSScriptRoot -Parent
$pidFile = Join-Path $root 'artifacts\runtime\vulkan_pids.json'
if (Test-Path $pidFile) {
  try {
    $state = Get-Content -Raw -LiteralPath $pidFile | ConvertFrom-Json
    foreach ($entry in $state.processes) {
      $proc = Get-Process -Id $entry.pid -ErrorAction SilentlyContinue
      if ($proc) { Write-Host ('Stopping ' + $entry.name + ' PID ' + $entry.pid); Stop-Process -Id $entry.pid -Force -ErrorAction SilentlyContinue }
    }
  } catch { Write-Host ('Could not read PID file: ' + $_.Exception.Message) }
  Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue
}
Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue | ForEach-Object { Write-Host ('Stopping leftover llama-server PID ' + $_.Id); Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }
Write-Host 'Vulkan product stopped.'
