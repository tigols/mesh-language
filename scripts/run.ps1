# Reproduce a run end to end on Windows PowerShell: prepare data, train, evaluate.
#   powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -Config configs\piloto-20m.yaml
# Safe to run again: finished steps are skipped and training resumes.
# Everything printed also goes to <out_dir>\run.log.
param(
    [Parameter(Mandatory = $true)][string]$Config,
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONPATH = $Root

$OutDir = & $Python -c "import sys; from mesh.config import load_config; print(load_config(sys.argv[1]).out_dir)" $Config
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Start-Transcript -Path (Join-Path $OutDir "run.log") -Append | Out-Null
$start = Get-Date
$script:ExitCode = 0

function Step([string]$Name, [string[]]$Arguments) {
    Write-Host ""
    Write-Host "== $Name ($(Get-Date -Format 'HH:mm')) =="
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        $script:ExitCode = $LASTEXITCODE
        throw "Falhou em: $Name (código $LASTEXITCODE). O erro está nas linhas acima. Rode o mesmo comando de novo para continuar."
    }
}

try {
    Step "Hardware" @("-m", "mesh.hardware")
    Step "Amostra de texto" @("-m", "mesh.data", "--config", $Config, "--stage", "sample")
    Step "Tokenizer" @("-m", "mesh.tokenizer", "--config", $Config)
    Step "Tokenização" @("-m", "mesh.data", "--config", $Config, "--stage", "tokenize")
    Step "Treino" @("-m", "mesh.train", "--config", $Config, "--resume", "auto")
    if (Test-Path (Join-Path $OutDir "INCOMPLETE")) {
        Write-Host "Treino incompleto (limite de tempo). Rode este comando de novo para continuar."
    } else {
        Step "Avaliação" @("-m", "mesh.evaluate", "--config", $Config)
    }
    Write-Host ""
    Write-Host "Tudo pronto em $([int]((Get-Date) - $start).TotalMinutes) min. Log completo: $OutDir\run.log"
} catch {
    Write-Host ""
    Write-Host $_.Exception.Message
    if ($script:ExitCode -eq 0) { $script:ExitCode = 1 }
} finally {
    try { Stop-Transcript | Out-Null } catch { }
}
exit $script:ExitCode
