param(
    [int]$ApiPort = 8000,
    [int]$WebPort = 3000
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

$ConfigPath = Join-Path $Root "api\config.json"
$ModelDir = "models\artifacts"
if (Test-Path $ConfigPath) {
    $Cfg = Get-Content $ConfigPath -Raw | ConvertFrom-Json
    if ($Cfg.model_dir) { $ModelDir = $Cfg.model_dir }
}
if (-not (Test-Path (Join-Path $Root "$ModelDir\metrics.json"))) {
    Write-Warning "Chua tim thay $ModelDir\metrics.json. Hay chay 'python -m src.train --out $ModelDir' truoc."
}

$ApiProc = Start-Process -FilePath "python" `
    -ArgumentList @("-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "$ApiPort") `
    -WorkingDirectory $Root `
    -PassThru

$UiDir = Join-Path $Root "ui"
if (-not (Test-Path (Join-Path $UiDir "node_modules"))) {
    Push-Location $UiDir
    npm.cmd install
    Pop-Location
}

$WebScript = if (Test-Path (Join-Path $UiDir ".next\BUILD_ID")) { "start" } else { "dev" }
$WebProc = Start-Process -FilePath "npm.cmd" `
    -ArgumentList @("run", "$WebScript", "--", "-p", "$WebPort") `
    -WorkingDirectory $UiDir `
    -PassThru

Write-Host "API dang chay tai: http://127.0.0.1:$ApiPort/docs (PID $($ApiProc.Id))"
Write-Host "Web dang chay tai: http://localhost:$WebPort (PID $($WebProc.Id))"
Write-Host "Nhan Ctrl+C de dung ca hai dich vu."

try {
    while (-not $ApiProc.HasExited -and -not $WebProc.HasExited) {
        Start-Sleep -Seconds 1
    }
} finally {
    if (-not $ApiProc.HasExited) { Stop-Process -Id $ApiProc.Id -Force -ErrorAction SilentlyContinue }
    if (-not $WebProc.HasExited) { Stop-Process -Id $WebProc.Id -Force -ErrorAction SilentlyContinue }
}
