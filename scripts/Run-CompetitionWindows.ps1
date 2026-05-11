#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Configuration = "Release",
    [string]$BuildDir,
    [string]$ModelPath,
    [switch]$NoBuild
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $BuildDir) {
    $BuildDir = Join-Path $RepoRoot "build-vs"
}

$exeCandidates = @(
    (Join-Path $BuildDir "bin\$Configuration\HexTitan.exe"),
    (Join-Path $BuildDir "bin\HexTitan.exe")
)

$exePath = $exeCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $exePath -and -not $NoBuild) {
    & (Join-Path $PSScriptRoot "Setup-CompetitionWindows.ps1") -Configuration $Configuration -BuildDir $BuildDir
    if ($LASTEXITCODE -ne 0) {
        throw "Setup failed with exit code $LASTEXITCODE"
    }
    $exePath = $exeCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
}

if (-not $exePath) {
    throw "HexTitan.exe not found. Run scripts\Setup-CompetitionWindows.ps1 first."
}

if (-not $ModelPath) {
    $defaultModel = Join-Path $RepoRoot "Models\hextitan_v2_rl.onnx"
    if (Test-Path -LiteralPath $defaultModel -PathType Leaf) {
        $ModelPath = $defaultModel
    }
}

$args = @()
if ($ModelPath) {
    $args += @("--model", $ModelPath)
}

Push-Location $RepoRoot
try {
    & $exePath @args
} finally {
    Pop-Location
}
