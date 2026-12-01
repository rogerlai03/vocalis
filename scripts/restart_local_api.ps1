$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"

$listener = Get-NetTCPConnection -LocalAddress "127.0.0.1" -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue |
    Select-Object -First 1

if ($listener) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)"
    if ($process.CommandLine -notmatch "app\.local_api") {
        throw "Port 8000 is being used by another application. Close it before starting Vocalis."
    }
    Stop-Process -Id $listener.OwningProcess -Force
    Start-Sleep -Milliseconds 350
}

Start-Process -FilePath $python -ArgumentList "-m", "app.local_api" -WorkingDirectory $projectRoot -WindowStyle Hidden

for ($attempt = 0; $attempt -lt 20; $attempt++) {
    Start-Sleep -Milliseconds 150
    try {
        $response = Invoke-RestMethod -Uri "http://127.0.0.1:8000/projects" -TimeoutSec 1
        if ($null -ne $response.projects) {
            exit 0
        }
    } catch {
        # The process may still be importing its dependencies.
    }
}

throw "The Vocalis analysis service did not become ready."
