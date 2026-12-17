# Stop the native ROCm engine and gateway started by start_rocm_product.ps1.
$root = Split-Path $PSScriptRoot -Parent
$pidFile = Join-Path $root 'artifacts\runtime\rocm_pids.json'
$targets = @()
if (Test-Path $pidFile) {
  try { $targets += (Get-Content -Raw -LiteralPath $pidFile | ConvertFrom-Json) | ForEach-Object { $_ } } catch { }
}
foreach ($entry in $targets) {
  $proc = Get-Process -Id $entry.pid -ErrorAction SilentlyContinue
  if ($proc) { Write-Host ('Stopping ' + $entry.name + ' launcher PID ' + $entry.pid); Stop-Process -Id $entry.pid -Force -ErrorAction SilentlyContinue }
}
# Venv python.exe launches a child interpreter; find the actual server processes by command line.
$servers = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'llm_gateway\.engine\s+--config\s+configs\\amd\.engine\.yaml' -or $_.CommandLine -match 'llm_gateway\s+--config\s+configs\\amd\.rocm\.yaml' }
foreach ($s in $servers) { Write-Host ('Stopping ROCm process PID ' + $s.ProcessId); Stop-Process -Id $s.ProcessId -Force -ErrorAction SilentlyContinue }
Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue
Write-Host 'Native ROCm product stopped.'
