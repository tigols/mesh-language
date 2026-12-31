# Deixa o computador base treinando sozinho (rodadas por tempo). Prepara os dados se faltar,
# e se o programa cair, espera e continua da última rodada.
#   powershell -ExecutionPolicy Bypass -File scripts\viagem.ps1
param(
    [string]$Share = "hf://mesh-network/mesh-rodadas",
    [string]$Config = "configs\language-001-125m.yaml",
    [string]$Run = "viagem"
)
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONPATH = $Root
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
if (Test-Path ".venv\Scripts\Activate.ps1") { . .\.venv\Scripts\Activate.ps1 }
New-Item -ItemType Directory -Force -Path runs | Out-Null
for ($try = 1; $try -le 500; $try++) {
    Write-Host "== MESH, tentativa $try ($(Get-Date -Format 'dd/MM HH:mm')) =="
    cmd /c "python -m mesh.data --config $Config 2>&1" | Tee-Object -FilePath runs\viagem.log -Append
    if ($LASTEXITCODE -eq 0) {
        cmd /c "python -m mesh.rodadas --config $Config --share $Share --run $Run --base 2>&1" | Tee-Object -FilePath runs\viagem.log -Append
        if ($LASTEXITCODE -eq 0) { exit 0 }
    }
    Write-Host "Parou com erro. Tentando de novo em 2 minutos. Ctrl+C para desistir."
    Start-Sleep -Seconds 120
}
