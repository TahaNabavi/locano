#requires -Version 5.1
<#
.SYNOPSIS
    Builds and validates Locano AI Studio Windows packages.

.DESCRIPTION
    Thin PowerShell wrapper around the Python build tooling used by CI:
      scripts\build\build_windows.py
      scripts\build\validate_artifacts.py

    By default it runs the test suite, builds the PyInstaller onedir bundle,
    smoke-tests the packaged executable, creates the portable ZIP and validates
    the result. Artifacts are written to release\.

    Use -Variant installer to build the Inno Setup installer instead (requires
    Inno Setup 6 / ISCC.exe), or -Variant both to build and validate both.

.PARAMETER SkipTests
    Skip running pytest before building.

.PARAMETER SkipSmoke
    Skip launching packaged executables in smoke-test mode.

.PARAMETER Variant
    portable (default), installer, or both.

.PARAMETER Version
    Optional plain version (for example 1.1.0). Must match the version declared
    in pyproject.toml, local_ai_studio\__init__.py and packaging\version_info.txt.
    Defaults to the source version.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File packaging\build.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -SkipTests

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -Variant both
#>
param(
    [switch]$SkipTests,
    [switch]$SkipSmoke,
    [ValidateSet("portable", "installer", "both")]
    [string]$Variant = "portable",
    [string]$Version = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $cmd) {
        throw "Python was not found. Create .venv and install requirements-dev.txt first."
    }
    $python = $cmd.Source
}

$buildScript = Join-Path $root "scripts\build\build_windows.py"
$validateScript = Join-Path $root "scripts\build\validate_artifacts.py"
$outputDir = Join-Path $root "release"

Write-Host "== Locano AI Studio build =="
Write-Host "Project: $root"
Write-Host "Python:  $python"

$buildArgs = @($buildScript, "--variant", $Variant)
if ($Version) { $buildArgs += @("--version", $Version) }
if ($SkipTests) { $buildArgs += "--skip-tests" }
if ($SkipSmoke) { $buildArgs += "--skip-smoke" }

& $python @buildArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($Version) {
    $resolvedVersion = $Version
} else {
    $versionCode = "import sys; sys.path.insert(0, 'scripts/build'); from _common import validate_source_versions; print(validate_source_versions()['version'])"
    $resolvedVersion = (& $python -c $versionCode).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $resolvedVersion) {
        throw "Could not read the application version after the build."
    }
}

$variants = if ($Variant -eq "both") { @("portable", "installer") } else { @($Variant) }
foreach ($v in $variants) {
    if ($v -eq "portable") {
        $artifact = Join-Path $outputDir "Locano-$resolvedVersion-Windows-x64-Portable.zip"
    } else {
        $artifact = Join-Path $outputDir "Locano-$resolvedVersion-Windows-x64-Installer.exe"
    }
    $validateArgs = @($validateScript, "--variant", $v, "--artifact", $artifact, "--version", $resolvedVersion)
    if (-not $SkipSmoke) { $validateArgs += "--run-smoke" }
    & $python @validateArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "Build and validation complete."
exit 0
