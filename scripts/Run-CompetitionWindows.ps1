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

function Get-DllOnPath {
    param([string]$DllName)

    foreach ($entry in ($env:PATH -split [System.IO.Path]::PathSeparator)) {
        if (-not $entry) {
            continue
        }
        $candidate = Join-Path $entry $DllName
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }
    return $null
}

function Assert-GpuRuntimeDlls {
    $requiredDlls = @(
        "cudart64_12.dll",
        "cublas64_12.dll",
        "cublasLt64_12.dll",
        "cufft64_11.dll",
        "cudnn64_9.dll"
    )

    $missing = @()
    foreach ($dll in $requiredDlls) {
        if (-not (Get-DllOnPath $dll)) {
            $missing += $dll
        }
    }

    if ($missing.Count -gt 0) {
        throw "Missing CUDA/cuDNN DLLs on PATH: $($missing -join ', '). This competition build requires CUDA Toolkit 12.6 + cuDNN 9.18.1 and will not silently fall back to CPU."
    }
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

Assert-GpuRuntimeDlls

Push-Location $RepoRoot
try {
    & $exePath @args
} finally {
    Pop-Location
}
