#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Configuration = "Release",
    [string]$BuildDir,
    [string]$CMakePath,
    [string]$Generator,
    [string]$Platform = "x64",
    [string]$OrtVersion = "1.23.2",
    [switch]$SkipBuild
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $BuildDir) {
    $BuildDir = Join-Path $RepoRoot "build-vs"
}

function Resolve-CMakeExe {
    param([string]$RequestedPath)

    if ($RequestedPath) {
        if (-not (Test-Path -LiteralPath $RequestedPath -PathType Leaf)) {
            throw "CMakePath does not exist: $RequestedPath"
        }
        return (Resolve-Path -LiteralPath $RequestedPath).Path
    }

    $fromPath = Get-Command cmake.exe -ErrorAction SilentlyContinue
    if ($fromPath) {
        return $fromPath.Source
    }

    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
        $installations = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        foreach ($install in $installations) {
            $candidate = Join-Path $install "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                return $candidate
            }
        }
    }

    throw "Could not find cmake.exe. Install Visual Studio Build Tools with C++ CMake tools, or pass -CMakePath."
}

function Resolve-CMakeGenerator {
    param(
        [string]$CMakeExe,
        [string]$RequestedGenerator
    )

    if ($RequestedGenerator) {
        return $RequestedGenerator
    }

    $help = (& $CMakeExe --help) -join "`n"
    foreach ($candidate in @("Visual Studio 18 2026", "Visual Studio 17 2022")) {
        if ($help -match [regex]::Escape($candidate)) {
            return $candidate
        }
    }

    throw "Could not find a supported Visual Studio generator in cmake --help. Install VS 2022/2026 C++ tools, or pass -Generator."
}

function Assert-CompetitionModel {
    $modelPath = Join-Path $RepoRoot "Models\hextitan_v2_rl.onnx"
    if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
        throw "Missing competition model: $modelPath"
    }
    return $modelPath
}

function Test-CommandAvailable {
    param([string]$CommandName)
    return [bool](Get-Command $CommandName -ErrorAction SilentlyContinue)
}

function Test-DllOnPath {
    param([string]$DllName)

    foreach ($entry in ($env:PATH -split [System.IO.Path]::PathSeparator)) {
        if (-not $entry) {
            continue
        }
        if (Test-Path -LiteralPath (Join-Path $entry $DllName) -PathType Leaf) {
            return $true
        }
    }
    return $false
}

function Write-GpuRuntimeWarning {
    if (-not (Test-CommandAvailable "nvidia-smi.exe")) {
        Write-Warning "nvidia-smi.exe was not found. Install/update the NVIDIA driver before expecting GPU inference."
        return
    }

    $requiredDlls = @(
        "cudart64_12.dll",
        "cublas64_12.dll",
        "cublasLt64_12.dll",
        "cudnn64_9.dll"
    )

    $missing = @()
    foreach ($dll in $requiredDlls) {
        if (-not (Test-DllOnPath $dll)) {
            $missing += $dll
        }
    }

    if ($missing.Count -gt 0) {
        Write-Warning ("CUDA/cuDNN DLLs not found on PATH: {0}. GPU provider may fail; install CUDA 12.x + cuDNN 9.x or add their bin directories to PATH." -f ($missing -join ", "))
    }
}

function Ensure-OnnxRuntime {
    param([string]$Version)

    $ortRoot = Join-Path $RepoRoot "Engine\libs\onnxruntime"
    $requiredFiles = @(
        (Join-Path $ortRoot "include\onnxruntime_cxx_api.h"),
        (Join-Path $ortRoot "lib\onnxruntime.lib"),
        (Join-Path $ortRoot "lib\onnxruntime.dll"),
        (Join-Path $ortRoot "lib\onnxruntime_providers_cuda.lib"),
        (Join-Path $ortRoot "lib\onnxruntime_providers_cuda.dll"),
        (Join-Path $ortRoot "lib\onnxruntime_providers_shared.dll")
    )

    $missing = @($requiredFiles | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) })
    if ($missing.Count -eq 0) {
        Write-Host "ONNX Runtime already present: $ortRoot"
        return
    }

    $libsRoot = Join-Path $RepoRoot "Engine\libs"
    New-Item -ItemType Directory -Force -Path $libsRoot | Out-Null

    $packageName = "onnxruntime-win-x64-gpu-$Version"
    $url = "https://github.com/microsoft/onnxruntime/releases/download/v$Version/$packageName.zip"
    $downloadRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("hextitan-ort-" + [System.Guid]::NewGuid().ToString("N"))
    $zipPath = Join-Path $downloadRoot "$packageName.zip"
    New-Item -ItemType Directory -Force -Path $downloadRoot | Out-Null

    Write-Host "Downloading ONNX Runtime GPU $Version..."
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $url -OutFile $zipPath
    } catch {
        throw "Failed to download ONNX Runtime from $url. Download it manually, extract it to Engine\libs\onnxruntime, then rerun this script. Original error: $($_.Exception.Message)"
    }

    Write-Host "Extracting ONNX Runtime..."
    Expand-Archive -LiteralPath $zipPath -DestinationPath $downloadRoot -Force
    $extracted = Join-Path $downloadRoot $packageName
    if (-not (Test-Path -LiteralPath $extracted -PathType Container)) {
        throw "Downloaded archive did not contain expected folder: $packageName"
    }

    if (Test-Path -LiteralPath $ortRoot) {
        $resolvedOrt = (Resolve-Path -LiteralPath $ortRoot).Path
        $resolvedLibs = (Resolve-Path -LiteralPath $libsRoot).Path
        if (-not $resolvedOrt.StartsWith($resolvedLibs, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to remove unexpected ONNX Runtime path: $resolvedOrt"
        }
        Remove-Item -LiteralPath $ortRoot -Recurse -Force
    }

    Copy-Item -LiteralPath $extracted -Destination $ortRoot -Recurse
    Write-Host "ONNX Runtime installed: $ortRoot"
}

$modelPath = Assert-CompetitionModel
$cmakeExe = Resolve-CMakeExe -RequestedPath $CMakePath
$resolvedGenerator = Resolve-CMakeGenerator -CMakeExe $cmakeExe -RequestedGenerator $Generator

Write-Host "Repository: $RepoRoot"
Write-Host "Model: $modelPath"
Write-Host "CMake: $cmakeExe"
Write-Host "Generator: $resolvedGenerator"
Write-Host "Build dir: $BuildDir"

Ensure-OnnxRuntime -Version $OrtVersion
Write-GpuRuntimeWarning

if (-not $SkipBuild) {
    & $cmakeExe -S (Join-Path $RepoRoot "Engine") -B $BuildDir -G $resolvedGenerator -A $Platform -DHEXTITAN_BUILD_EXTRA_TOOLS=OFF
    if ($LASTEXITCODE -ne 0) {
        throw "CMake configure failed with exit code $LASTEXITCODE"
    }

    & $cmakeExe --build $BuildDir --config $Configuration --target HexTitan
    if ($LASTEXITCODE -ne 0) {
        throw "CMake build failed with exit code $LASTEXITCODE"
    }
}

$exeCandidates = @(
    (Join-Path $BuildDir "bin\$Configuration\HexTitan.exe"),
    (Join-Path $BuildDir "bin\HexTitan.exe")
)

$exePath = $exeCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if ($exePath) {
    Write-Host "Ready: $exePath"
    Write-Host "Run: pwsh -ExecutionPolicy Bypass -File scripts\Run-CompetitionWindows.ps1"
} else {
    Write-Warning "Build step skipped or executable not found yet."
}
