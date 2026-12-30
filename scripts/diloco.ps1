# Keeps a DiLoCo worker running: if it crashes, waits and starts again from the last round.
#   powershell -ExecutionPolicy Bypass -File scripts\diloco.ps1 --config configs\language-001-125m.yaml --share hf://ORG/mesh-rodadas --run e007 --worker 0 --steps 25 --half
# Everything is passed to python -m mesh.diloco. The log goes to runs\diloco.log.
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONPATH = $Root
$env:PYTHONUNBUFFERED = "1"
New-Item -ItemType Directory -Force -Path runs | Out-Null
for ($try = 1; $try -le 20; $try++) {
    Write-Host "== DiLoCo, tentativa $try ($(Get-Date -Format 'dd/MM HH:mm')) =="
    cmd /c "python -m mesh.diloco $($args -join ' ') 2>&1" | Tee-Object -FilePath runs\diloco.log -Append
    if ($LASTEXITCODE -eq 0) { exit 0 }
    Write-Host "Parou com erro. Tentando de novo em 60 s. Ctrl+C para desistir."
    Start-Sleep -Seconds 60
}
Write-Host "Falhou 20 vezes. Veja runs\diloco.log."
exit 1
