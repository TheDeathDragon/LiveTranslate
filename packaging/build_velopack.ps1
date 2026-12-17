# Build the PyInstaller onedir and pack it with Velopack.
# Everything (venv, caches, tools, output) stays under <repo>/.tmp.

param(
    [Parameter(Mandatory = $true)][string]$Version,
    [string]$DeltaVersion = "",
    [string]$Channel = "stable",
    [string]$Shortcuts = "",
    [switch]$PackOnly,
    [switch]$BuildOnly
)

$ErrorActionPreference = "Stop"
$PackagingDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Split-Path -Parent $PackagingDir
Set-Location $Root

$Tmp = Join-Path $Root ".tmp"
$Venv = Join-Path $Tmp "build-venv"
$Dist = Join-Path $Tmp "dist"
$Releases = Join-Path $Tmp "releases"
$Tools = Join-Path $Tmp "tools"
$IconDir = Join-Path $Tmp "icon"
$Notes = Join-Path $Tmp "release-notes.md"
foreach ($dir in @($Tmp, $Dist, $Releases, $Tools)) {
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
}

$env:TEMP = Join-Path $Tmp "temp"
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$env:UV_CACHE_DIR = Join-Path $Root ".uv-cache"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Tmp "python"
$env:UV_LINK_MODE = "copy"
$env:NUGET_PACKAGES = Join-Path $Tmp "nuget"
$env:DOTNET_CLI_HOME = Join-Path $Tmp "dotnet"
$env:DOTNET_CLI_TELEMETRY_OPTOUT = "1"
$env:DOTNET_NOLOGO = "1"
$env:PYINSTALLER_CONFIG_DIR = Join-Path $Tmp "pyinstaller"
$env:PYTHONNOUSERSITE = "1"
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue

function Write-Step { param($msg) Write-Host "`n[build] $msg" -ForegroundColor Cyan }
function Invoke-Checked {
    param([string]$What, [scriptblock]$Run)
    & $Run
    if ($LASTEXITCODE -ne 0) { throw "$What failed" }
}

$Py = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Step "Build venv (Python 3.12)"
    Invoke-Checked "uv venv" { uv venv $Venv --python 3.12 }
    Invoke-Checked "requirements-min" { uv pip install --python $Py -r requirements-min.txt }
    Invoke-Checked "requirements-ui" { uv pip install --python $Py --no-deps -r requirements-ui.txt }
    Invoke-Checked "requirements-build" { uv pip install --python $Py -r packaging\requirements-build.txt }
}

Write-Step "Icon, splash and release notes"
Invoke-Checked "make_icon" { & $Py packaging\make_icon.py $IconDir }
Invoke-Checked "release notes" {
    & $Py -c "import sys, changelog; open(sys.argv[1], 'w', encoding='utf-8').write(changelog.release_notes())" $Notes
}

$Onedir = Join-Path $Dist "LiveTranslate"
if (-not $PackOnly) {
    Write-Step "PyInstaller"
    if (Test-Path $Onedir) { Remove-Item -Recurse -Force $Onedir }
    $env:LIVETRANS_BUILD_VERSION = $Version
    Invoke-Checked "PyInstaller" {
        & $Py -m PyInstaller --noconfirm --clean --distpath $Dist --workpath (Join-Path $Tmp "pyi-work") packaging\livetranslate.spec
    }
}
if (-not (Test-Path $Onedir)) { throw "onedir missing: $Onedir" }
if ($BuildOnly) { return }

$Vpk = Join-Path $Tools "vpk.exe"
if (-not (Test-Path $Vpk)) {
    Write-Step "Install vpk"
    Invoke-Checked "dotnet tool install vpk" { dotnet tool install vpk --tool-path $Tools --version 1.2.161 }
}

function Invoke-Pack {
    param([string]$PackVersion)
    Write-Step "vpk pack $PackVersion"
    Set-Content -LiteralPath (Join-Path $Onedir "release-id.txt") -Value $PackVersion -Encoding ascii
    $packArgs = @(
        "pack", "--yes", "--skip-updates",
        "--packId", "LiveTranslate",
        "--packTitle", "LiveTranslate",
        "--packAuthors", "TheDeathDragon",
        "--packVersion", $PackVersion,
        "--packDir", $Onedir,
        "--mainExe", "LiveTranslate.exe",
        "--channel", $Channel,
        "--runtime", "win-x64",
        "--outputDir", $Releases,
        "--delta", "BestSpeed",
        "--icon", (Join-Path $IconDir "app.ico"),
        "--splashImage", (Join-Path $IconDir "splash.png"),
        "--releaseNotes", $Notes
    )
    if ($Shortcuts) { $packArgs += @("--shortcuts", $Shortcuts) }
    Invoke-Checked "vpk pack $PackVersion" { & $Vpk @packArgs }
}

Invoke-Pack $Version
if ($DeltaVersion) { Invoke-Pack $DeltaVersion }

Write-Step "Output in $Releases"
Get-ChildItem -LiteralPath $Releases -File | Sort-Object Name |
    ForEach-Object { "{0,-48} {1,8:N1} MB" -f $_.Name, ($_.Length / 1MB) }
