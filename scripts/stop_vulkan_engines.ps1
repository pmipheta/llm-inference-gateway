# Stop the two llama.cpp Vulkan model servers started by start_vulkan_engines.ps1.
Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue | ForEach-Object { Write-Host ('Stopping llama-server PID ' + $_.Id); Stop-Process -Id $_.Id -Force }
Write-Host 'Vulkan model servers stopped.'
