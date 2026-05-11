#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$OutputPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $OutputPath) {
    $OutputPath = Join-Path $RepoRoot "dist\HexTitan-competition-windows.zip"
}

function Assert-InsideRepo {
    param(
        [string]$Path,
        [string]$Root
    )

    $fullPath = [System.IO.Path]::GetFullPath($Path)
    $fullRoot = [System.IO.Path]::GetFullPath($Root)
    if (-not $fullPath.StartsWith($fullRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to operate outside repository: $fullPath"
    }
    return $fullPath
}

function Copy-RequiredItem {
    param(
        [string]$Source,
        [string]$Destination
    )

    if (-not (Test-Path -LiteralPath $Source)) {
        throw "Required package input missing: $Source"
    }
    $parent = Split-Path -Parent $Destination
    if ($parent) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    Copy-Item -LiteralPath $Source -Destination $Destination -Recurse -Force
}

function Copy-FilteredTree {
    param(
        [string]$Source,
        [string]$Destination,
        [string[]]$ExcludeRelativePaths = @()
    )

    if (-not (Test-Path -LiteralPath $Source -PathType Container)) {
        throw "Required package directory missing: $Source"
    }

    $sourceFull = [System.IO.Path]::GetFullPath($Source).TrimEnd('\')
    $excludeSet = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($path in $ExcludeRelativePaths) {
        [void]$excludeSet.Add(($path -replace '/', '\').Trim('\'))
    }

    Get-ChildItem -LiteralPath $Source -Recurse -Force | ForEach-Object {
        $relative = $_.FullName.Substring($sourceFull.Length).TrimStart('\')
        foreach ($excluded in $excludeSet) {
            if ($relative.Equals($excluded, [System.StringComparison]::OrdinalIgnoreCase) -or
                $relative.StartsWith($excluded + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
                return
            }
        }

        $target = Join-Path $Destination $relative
        if ($_.PSIsContainer) {
            New-Item -ItemType Directory -Force -Path $target | Out-Null
        } else {
            $parent = Split-Path -Parent $target
            if ($parent) {
                New-Item -ItemType Directory -Force -Path $parent | Out-Null
            }
            Copy-Item -LiteralPath $_.FullName -Destination $target -Force
        }
    }
}

$modelPath = Join-Path $RepoRoot "Models\hextitan_v2_rl.onnx"
if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
    throw "Missing competition model: $modelPath"
}

$stageRoot = Join-Path $RepoRoot ".codex_tmp\competition-zip-stage"
$distDir = Split-Path -Parent $OutputPath
$stageRoot = Assert-InsideRepo -Path $stageRoot -Root $RepoRoot
$distDir = Assert-InsideRepo -Path $distDir -Root $RepoRoot
$OutputPath = Assert-InsideRepo -Path $OutputPath -Root $RepoRoot

if (Test-Path -LiteralPath $stageRoot) {
    Remove-Item -LiteralPath $stageRoot -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $stageRoot | Out-Null
New-Item -ItemType Directory -Force -Path $distDir | Out-Null

Copy-RequiredItem -Source (Join-Path $RepoRoot "README.md") -Destination (Join-Path $stageRoot "README.md")
Copy-RequiredItem -Source (Join-Path $RepoRoot "COMPETITION_WINDOWS.md") -Destination (Join-Path $stageRoot "COMPETITION_WINDOWS.md")
Copy-RequiredItem -Source (Join-Path $RepoRoot "CMakeLists.txt") -Destination (Join-Path $stageRoot "CMakeLists.txt")
Copy-RequiredItem -Source $modelPath -Destination (Join-Path $stageRoot "Models\hextitan_v2_rl.onnx")
Copy-RequiredItem -Source (Join-Path $RepoRoot "scripts\Setup-CompetitionWindows.ps1") -Destination (Join-Path $stageRoot "scripts\Setup-CompetitionWindows.ps1")
Copy-RequiredItem -Source (Join-Path $RepoRoot "scripts\Run-CompetitionWindows.ps1") -Destination (Join-Path $stageRoot "scripts\Run-CompetitionWindows.ps1")

Copy-FilteredTree `
    -Source (Join-Path $RepoRoot "Engine") `
    -Destination (Join-Path $stageRoot "Engine") `
    -ExcludeRelativePaths @(
        "libs\onnxruntime",
        "tests",
        "src\main_selfplay.cpp",
        "src\main_arena.cpp"
    )

Copy-FilteredTree `
    -Source (Join-Path $RepoRoot "external") `
    -Destination (Join-Path $stageRoot "external") `
    -ExcludeRelativePaths @(
        "glfw\.github",
        "glfw\docs",
        "glfw\examples",
        "glfw\tests",
        "imgui\docs",
        "imgui\examples",
        "imgui\.github"
    )

$forbidden = @(
    "Training",
    "build-vs",
    ".git",
    ".pytest_cache"
)

foreach ($name in $forbidden) {
    if (Test-Path -LiteralPath (Join-Path $stageRoot $name)) {
        throw "Forbidden path was staged: $name"
    }
}

$forbiddenFiles = Get-ChildItem -LiteralPath $stageRoot -Recurse -File -Force |
    Where-Object {
        $_.Name -match '\.(pth|jsonl|sgf|pdb|obj|ilk|exp)$' -or
        $_.FullName -match '\\__pycache__\\'
    }

if ($forbiddenFiles) {
    $list = ($forbiddenFiles | Select-Object -First 20 -ExpandProperty FullName) -join "`n"
    throw "Forbidden files were staged:`n$list"
}

if (Test-Path -LiteralPath $OutputPath) {
    Remove-Item -LiteralPath $OutputPath -Force
}

Compress-Archive -Path (Join-Path $stageRoot "*") -DestinationPath $OutputPath -Force

$zip = Get-Item -LiteralPath $OutputPath
Write-Host "Created competition package: $($zip.FullName)"
Write-Host "Size: $($zip.Length) bytes"
