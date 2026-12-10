param(
    [switch]$SkipTraining,
    [ValidateRange(1, 20000)]
    [int]$Requests = 200
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$composeFile = Join-Path $root 'compose.extra.yaml'
$outputDir = Join-Path $root 'outputs/extra'

function Invoke-Compose {
    & docker compose -f $composeFile @args
    if ($LASTEXITCODE -ne 0) {
        throw "Docker Compose failed (exit $LASTEXITCODE): $($args -join ' ')"
    }
}

$engine = & docker info --format '{{.OSType}}'
if ($LASTEXITCODE -ne 0 -or $engine -ne 'linux') {
    throw 'Start Docker Desktop with the Linux container engine.'
}
$composeVersion = Invoke-Compose version --short
$null = New-Item -ItemType Directory -Force -Path $outputDir

Invoke-Compose config --quiet
Invoke-Compose up -d --wait --wait-timeout 120 mlflow
Invoke-Compose build trainer
if (-not $SkipTraining) {
    Invoke-Compose run --rm -T trainer
}

Invoke-Compose run --rm -T trainer python src/check_persistence.py before
$before = Invoke-Compose ps -q mlflow
Invoke-Compose up -d --wait --wait-timeout 120 --force-recreate mlflow
$after = Invoke-Compose ps -q mlflow
if (-not $before -or -not $after -or $before -eq $after) {
    throw 'Expected a new MLflow container after recreation.'
}
Invoke-Compose run --rm -T trainer python src/check_persistence.py after
[ordered]@{
    host_os = [Environment]::OSVersion.VersionString
    compose_version = $composeVersion
    mlflow_container_before = $before
    mlflow_container_after = $after
} | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $outputDir 'compose_check.json')

Invoke-Compose run --rm -T trainer python src/export_model.py
Invoke-Compose run --rm -T trainer python src/evaluate.py
Invoke-Compose up -d --build --wait --wait-timeout 120 --force-recreate api

try {
    Invoke-Compose run --rm -T trainer python src/check_api.py --save
    Invoke-Compose run --rm -T trainer python src/drift_report.py
    Invoke-Compose run --rm -T trainer python src/load_test.py --requests $Requests
}
finally {
    Invoke-Compose logs --no-color --no-log-prefix api |
        Set-Content -Encoding UTF8 (Join-Path $outputDir 'api_audit.log')
    Invoke-Compose ps | Tee-Object -FilePath (Join-Path $outputDir 'compose-status.txt')
}

Invoke-Compose run --rm -T trainer python src/extra_report.py
Write-Host "Results: $outputDir"
