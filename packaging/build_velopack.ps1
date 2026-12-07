# Build a PyInstaller onedir and pack it with Velopack.
# All scratch output stays under <repo>/.tmp. Does not install the app.

param(
    [string]$Version = "0.1.0",
    [string]$DeltaVersion = "",
    [string]$Channel = "stable",
    [string]$Shortcuts = "",
    [switch]$Launch
)

$ErrorActionPreference = "Stop"
$PackagingDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Split-Path -Parent $PackagingDir
Set-Location $Root

$Py = "C:\Users\Shiro\Desktop\Dev\LiveTrans\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "Project python not found: $Py" }

$Tmp = Join-Path $Root ".tmp"
$TempDir = Join-Path $Tmp "temp"
$PyDeps = Join-Path $Tmp "pydeps"
$Dist = Join-Path $Tmp "dist"
$Work = Join-Path $Tmp "pyi-work"
$Releases = Join-Path $Tmp "releases"
$Tools = Join-Path $Tmp "tools"
$Summary = Join-Path $Tmp "size-summary.txt"

foreach ($dir in @($Tmp, $TempDir, $PyDeps, $Dist, $Work, $Releases, $Tools)) {
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
}

$env:TEMP = $TempDir
$env:TMP = $TempDir
$env:PIP_CACHE_DIR = Join-Path $Root ".pip-cache"
$env:UV_CACHE_DIR = Join-Path $Root ".uv-cache"
$env:NUGET_PACKAGES = Join-Path $Tmp "nuget"
$env:DOTNET_CLI_HOME = Join-Path $Tmp "dotnet"
$env:DOTNET_CLI_TELEMETRY_OPTOUT = "1"
$env:DOTNET_SKIP_FIRST_TIME_EXPERIENCE = "1"
$env:DOTNET_NOLOGO = "1"
$env:PYINSTALLER_CONFIG_DIR = Join-Path $Tmp "pyinstaller"
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONPATH = $PyDeps

function Write-Step { param($msg) Write-Host "`n[VELOPACK] $msg" -ForegroundColor Cyan }

function Get-DirSize {
    param([string]$Path)
    if (-not (Test-Path $Path)) { return 0 }
    $sum = (Get-ChildItem -LiteralPath $Path -Recurse -File -ErrorAction SilentlyContinue |
        Measure-Object -Property Length -Sum).Sum
    if (-not $sum) { return 0 }
    return [int64]$sum
}

function Format-Bytes {
    param([int64]$Size)
    if ($Size -ge 1GB) { return "{0:N2} GB" -f ($Size / 1GB) }
    if ($Size -ge 1MB) { return "{0:N1} MB" -f ($Size / 1MB) }
    return "$Size B"
}

Write-Step "Installing PyInstaller and velopack into .tmp/pydeps"
& $Py -m pip install --disable-pip-version-check --target $PyDeps -r (Join-Path $PackagingDir "requirements-build.txt")
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

Write-Step "PyInstaller onedir"
if (Test-Path (Join-Path $Dist "LiveTranslate")) {
    Remove-Item -Recurse -Force (Join-Path $Dist "LiveTranslate")
}
$sw = [Diagnostics.Stopwatch]::StartNew()
& $Py -m PyInstaller --noconfirm --clean `
    --distpath $Dist `
    --workpath $Work `
    (Join-Path $PackagingDir "livetranslate.spec")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
$sw.Stop()
$pyiSeconds = [int]$sw.Elapsed.TotalSeconds
$onedir = Join-Path $Dist "LiveTranslate"
$onedirSize = Get-DirSize $onedir
Write-Host ("onedir {0} in {1}s" -f (Format-Bytes $onedirSize), $pyiSeconds)

Write-Step "dotnet tool install vpk 1.2.161"
$vpk = Join-Path $Tools "vpk.exe"
if (-not (Test-Path $vpk)) {
    & dotnet tool install vpk --tool-path $Tools --version 1.2.161
    if ($LASTEXITCODE -ne 0) { throw "dotnet tool install vpk failed" }
}

function Invoke-Pack {
    param([string]$PackVersion, [string]$PackDir)
    Write-Step "vpk pack $PackVersion"
    $packSw = [Diagnostics.Stopwatch]::StartNew()
    $packArgs = @(
        "pack", "--yes", "--skip-updates",
        "--packId", "LiveTranslate",
        "--packTitle", "LiveTranslate",
        "--packAuthors", "TheDeathDragon",
        "--packVersion", $PackVersion,
        "--packDir", $PackDir,
        "--mainExe", "LiveTranslate.exe",
        "--channel", $Channel,
        "--runtime", "win-x64",
        "--outputDir", $Releases,
        "--delta", "BestSpeed"
    )
    if ($Shortcuts) { $packArgs += @("--shortcuts", $Shortcuts) }
    & $vpk @packArgs *>&1 | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "vpk pack $PackVersion failed" }
    $packSw.Stop()
    return [int]$packSw.Elapsed.TotalSeconds
}

$packSeconds = Invoke-Pack $Version $onedir
$deltaSeconds = 0
if ($DeltaVersion) {
    $marker = Join-Path $onedir "_internal\delta-marker.txt"
    if (-not (Test-Path (Split-Path $marker))) {
        $marker = Join-Path $onedir "delta-marker.txt"
    }
    Set-Content -LiteralPath $marker -Value "delta probe" -Encoding ascii
    $deltaSeconds = Invoke-Pack $DeltaVersion $onedir
}

$lines = @()
$lines += "channel=$Channel"
$lines += "version=$Version"
$lines += "delta_version=$DeltaVersion"
$lines += ("onedir_bytes={0}" -f $onedirSize)
$lines += ("onedir_human={0}" -f (Format-Bytes $onedirSize))
$lines += "pyinstaller_seconds=$pyiSeconds"
$lines += "vpk_pack_seconds=$packSeconds"
$lines += "vpk_delta_seconds=$deltaSeconds"
$lines += "releases:"
Get-ChildItem -LiteralPath $Releases -File | Sort-Object Name | ForEach-Object {
    $lines += ("  {0}`t{1}`t{2}" -f $_.Name, $_.Length, (Format-Bytes $_.Length))
}
$lines | Set-Content -LiteralPath $Summary -Encoding utf8
Write-Host ($lines -join "`n")

if ($Launch) {
    Write-Step "Launching onedir exe for 20s"
    $exe = Join-Path $onedir "LiveTranslate.exe"
    $logDir = Join-Path $Tmp "smoke"
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $stdout = Join-Path $logDir "stdout.txt"
    $stderr = Join-Path $logDir "stderr.txt"
    foreach ($log in @($stdout, $stderr)) {
        if (Test-Path $log) { Remove-Item -Force $log }
    }
    $proc = Start-Process -FilePath $exe -WorkingDirectory $onedir -PassThru `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $deadline = (Get-Date).AddSeconds(20)
    while ((Get-Date) -lt $deadline) {
        if ($proc.HasExited) { break }
        Start-Sleep -Seconds 1
    }
    $alive = -not $proc.HasExited
    if ($alive) {
        & taskkill.exe /PID $proc.Id /T /F | Out-Null
        Start-Sleep -Seconds 1
    }
    $code = ""
    if (-not $alive) { $code = "$($proc.ExitCode)" }
    $launchLine = "launch_alive_20s=$alive exit=$code"
    Add-Content -LiteralPath $Summary -Value $launchLine -Encoding utf8
    Write-Host $launchLine
}

Write-Host "Summary: $Summary"
