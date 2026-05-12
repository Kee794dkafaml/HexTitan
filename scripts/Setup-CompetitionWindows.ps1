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

$ExpectedCudaMajor = 12
$ExpectedCudaToolkitVersion = "12.6"
$ExpectedCudnnMajor = 9
$ExpectedOrtVersion = "1.23.2"
$ExpectedOrtPackage = "onnxruntime-win-x64-gpu-$ExpectedOrtVersion"

if ($OrtVersion -ne $ExpectedOrtVersion) {
    throw "Competition build is pinned to ONNX Runtime GPU $ExpectedOrtVersion because the verified runtime stack is CUDA Toolkit $ExpectedCudaToolkitVersion + cuDNN $ExpectedCudnnMajor. Requested: $OrtVersion"
}

function Resolve-VsWhere {
    $candidate = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path -LiteralPath $candidate -PathType Leaf) {
        return $candidate
    }

    $fromPath = Get-Command vswhere.exe -ErrorAction SilentlyContinue
    if ($fromPath) {
        return $fromPath.Source
    }

    return $null
}

function Get-VisualStudioInstallations {
    $vswhere = Resolve-VsWhere
    if (-not $vswhere) {
        return @()
    }

    $json = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -format json
    if ($LASTEXITCODE -ne 0 -or -not $json) {
        return @()
    }

    return @($json | ConvertFrom-Json)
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

    foreach ($install in (Get-VisualStudioInstallations)) {
        $candidate = Join-Path $install.installationPath "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return $candidate
        }
    }

    throw "Could not find cmake.exe. Install Visual Studio Build Tools with C++ CMake tools, or pass -CMakePath."
}

function Test-CMakeSupportsGenerator {
    param(
        [string]$CMakeExe,
        [string]$Candidate
    )

    $help = (& $CMakeExe --help) -join "`n"
    return ($help -match [regex]::Escape($Candidate))
}

function Test-VsInstallMatchesGenerator {
    param(
        [object[]]$Installations,
        [string]$Candidate
    )

    foreach ($install in $Installations) {
        $major = $null
        if ($install.installationVersion -match "^(\d+)\.") {
            $major = [int]$Matches[1]
        }

        $line = $null
        if ($install.catalog -and $install.catalog.productLineVersion) {
            $line = [string]$install.catalog.productLineVersion
        }

        if ($Candidate -eq "Visual Studio 18 2026" -and ($major -ge 18 -or $line -eq "2026")) {
            return $true
        }

        if ($Candidate -eq "Visual Studio 17 2022" -and ($major -eq 17 -or $line -eq "2022")) {
            return $true
        }
    }

    return $false
}

function Resolve-CMakeGenerator {
    param(
        [string]$CMakeExe,
        [string]$RequestedGenerator
    )

    if ($RequestedGenerator) {
        if (-not (Test-CMakeSupportsGenerator -CMakeExe $CMakeExe -Candidate $RequestedGenerator)) {
            throw "Requested CMake generator is not supported by this cmake.exe: $RequestedGenerator"
        }
        if ($RequestedGenerator -in @("Visual Studio 17 2022", "Visual Studio 18 2026")) {
            $installations = Get-VisualStudioInstallations
            if (-not (Test-VsInstallMatchesGenerator -Installations $installations -Candidate $RequestedGenerator)) {
                throw "Requested CMake generator is supported by cmake but the matching Visual Studio installation was not found: $RequestedGenerator"
            }
        }
        return $RequestedGenerator
    }

    $installations = Get-VisualStudioInstallations
    foreach ($candidate in @("Visual Studio 17 2022", "Visual Studio 18 2026")) {
        if ((Test-VsInstallMatchesGenerator -Installations $installations -Candidate $candidate) -and
            (Test-CMakeSupportsGenerator -CMakeExe $CMakeExe -Candidate $candidate)) {
            return $candidate
        }
    }

    throw "Could not find an installed Visual Studio C++ generator. Install VS 2022 C++ tools, or pass -Generator explicitly."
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

function Get-NvidiaDriverVersion {
    if (-not (Test-CommandAvailable "nvidia-smi.exe")) {
        return $null
    }

    $driver = (& nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>$null | Select-Object -First 1)
    if ($driver) {
        return $driver.Trim()
    }

    return $null
}

function Get-CudaToolkitVersion {
    if (-not (Test-CommandAvailable "nvcc.exe")) {
        return $null
    }

    $text = (& nvcc --version 2>$null) -join "`n"
    if ($text -match "release\s+([0-9]+(\.[0-9]+)?)") {
        return $Matches[1]
    }

    return $null
}

function Resolve-Dumpbin {
    $fromPath = Get-Command dumpbin.exe -ErrorAction SilentlyContinue
    if ($fromPath) {
        return $fromPath.Source
    }

    foreach ($install in (Get-VisualStudioInstallations)) {
        $vcTools = Join-Path $install.installationPath "VC\Tools\MSVC"
        if (-not (Test-Path -LiteralPath $vcTools -PathType Container)) {
            continue
        }

        $candidate = Get-ChildItem -LiteralPath $vcTools -Recurse -Filter dumpbin.exe -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match "\\bin\\Hostx64\\x64\\dumpbin\.exe$" } |
            Sort-Object FullName -Descending |
            Select-Object -First 1
        if ($candidate) {
            return $candidate.FullName
        }
    }

    return $null
}

function Get-OrtCudaProviderDependents {
    param([string]$ProviderDll)

    $dumpbin = Resolve-Dumpbin
    if ($dumpbin) {
        return @(& $dumpbin /DEPENDENTS $ProviderDll 2>$null)
    }

    $bytes = [System.IO.File]::ReadAllBytes($ProviderDll)
    $text = [System.Text.Encoding]::ASCII.GetString($bytes)
    return @([regex]::Matches($text, "[A-Za-z0-9_]+64_[0-9]+\.dll|cudnn64_[0-9]+\.dll") | ForEach-Object { $_.Value } | Sort-Object -Unique)
}

function Get-CublasLtMajorFromProvider {
    param([string]$ProviderDll)

    $dependents = Get-OrtCudaProviderDependents -ProviderDll $ProviderDll
    $matchLine = $dependents | Where-Object { $_ -match "cublasLt64_(\d+)\.dll" } | Select-Object -First 1
    if ($matchLine -and $matchLine -match "cublasLt64_(\d+)\.dll") {
        return [pscustomobject]@{
            Major = [int]$Matches[1]
            Dll = "cublasLt64_$($Matches[1]).dll"
            Dependents = $dependents
        }
    }

    throw "Could not determine cublasLt dependency from $ProviderDll. Install Visual Studio dumpbin or verify the ONNX Runtime package manually."
}

function Assert-GpuRuntime {
    param(
        [string]$OrtRoot,
        [string]$PackageName,
        [string]$PackageVersion
    )

    if (-not (Test-CommandAvailable "nvidia-smi.exe")) {
        throw "nvidia-smi.exe was not found. Install/update the NVIDIA driver before running the competition build."
    }

    $nvcc = Get-Command nvcc.exe -ErrorAction SilentlyContinue
    if (-not $nvcc) {
        throw "nvcc.exe was not found. Install CUDA Toolkit $ExpectedCudaToolkitVersion and make sure its bin directory is on PATH."
    }

    $cudaVersion = Get-CudaToolkitVersion
    if (-not $cudaVersion -or $cudaVersion -ne $ExpectedCudaToolkitVersion) {
        throw "CUDA Toolkit version mismatch. Expected CUDA Toolkit $ExpectedCudaToolkitVersion, detected '$cudaVersion'."
    }

    $requiredDlls = @(
        "cudart64_${ExpectedCudaMajor}.dll",
        "cublas64_${ExpectedCudaMajor}.dll",
        "cublasLt64_${ExpectedCudaMajor}.dll",
        "cufft64_11.dll",
        "cudnn64_${ExpectedCudnnMajor}.dll"
    )

    $found = @{}
    $missing = @()
    foreach ($dll in $requiredDlls) {
        $path = Get-DllOnPath $dll
        if (-not $path) {
            $missing += $dll
        } else {
            $found[$dll] = $path
        }
    }

    if ($missing.Count -gt 0) {
        throw "CUDA/cuDNN DLLs not found on PATH: $($missing -join ', '). Install CUDA Toolkit $ExpectedCudaToolkitVersion + cuDNN $ExpectedCudnnMajor.x, or add their bin directories to PATH."
    }

    $providerDll = Join-Path $OrtRoot "lib\onnxruntime_providers_cuda.dll"
    $providerDependency = Get-CublasLtMajorFromProvider -ProviderDll $providerDll
    if ($providerDependency.Major -ne $ExpectedCudaMajor) {
        throw "ONNX Runtime CUDA Provider requires CUDA $($providerDependency.Major), but installed CUDA runtime is CUDA $ExpectedCudaMajor."
    }

    $ortVersionFile = Join-Path $OrtRoot "VERSION_NUMBER"
    $actualOrtVersion = if (Test-Path -LiteralPath $ortVersionFile -PathType Leaf) {
        (Get-Content -LiteralPath $ortVersionFile -Raw).Trim()
    } else {
        $PackageVersion
    }

    Write-Host "NVIDIA driver version: $(Get-NvidiaDriverVersion)"
    Write-Host "CUDA Toolkit version: $cudaVersion"
    Write-Host "nvcc path: $($nvcc.Source)"
    Write-Host "cuDNN DLL path: $($found["cudnn64_${ExpectedCudnnMajor}.dll"])"
    Write-Host "ONNX Runtime package/version: $PackageName / $actualOrtVersion"
    Write-Host "onnxruntime_providers_cuda.dll cublasLt dependency: $($providerDependency.Dll)"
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
        return $ortRoot
    }

    $libsRoot = Join-Path $RepoRoot "Engine\libs"
    New-Item -ItemType Directory -Force -Path $libsRoot | Out-Null

    $packageName = $ExpectedOrtPackage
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
    return $ortRoot
}

$modelPath = Assert-CompetitionModel
$cmakeExe = Resolve-CMakeExe -RequestedPath $CMakePath
$resolvedGenerator = Resolve-CMakeGenerator -CMakeExe $cmakeExe -RequestedGenerator $Generator

Write-Host "Repository: $RepoRoot"
Write-Host "Model: $modelPath"
Write-Host "CMake: $cmakeExe"
Write-Host "Generator: $resolvedGenerator"
Write-Host "Build dir: $BuildDir"

$ortRoot = Ensure-OnnxRuntime -Version $OrtVersion
Assert-GpuRuntime -OrtRoot $ortRoot -PackageName $ExpectedOrtPackage -PackageVersion $ExpectedOrtVersion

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
