#Requires -Version 7.2
# Run after cargo build --workspace --release --locked, with no SkyStrike session.
# This native Windows smoke test starts a GUI. All settings are temporary.
# Capture CLI output through the pipeline. An inherited write handle in the
# desktop process would cause the caller to wait for the host to close.
[CmdletBinding()]
param([string]$BinDir = "$PSScriptRoot\..\target\release")

$ErrorActionPreference = 'Stop'
if (!$IsWindows) { throw 'The GUI lifecycle test requires Windows' }
$loc = (Resolve-Path -LiteralPath $BinDir).Path
$binary = Join-Path $loc 'skystrike.exe'
$tool = Join-Path $loc 'skystrike-cli.exe'
foreach ($file in @($binary, $tool)) {
    if (!(Test-Path -LiteralPath $file -PathType Leaf) -or (Get-Item -LiteralPath $file).LinkType) {
        throw 'Expected an ordinary release binary'
    }
}
if (Get-Process -Name 'skystrike*' -ErrorAction SilentlyContinue) {
    throw 'SkyStrike is already running. No test started.'
}
$work = [IO.Path]::GetTempPath()
$keys = @('SKYSTRIKE_LIVE_REGION','APPDATA', 'LOCALAPPDATA', 'SKYSTRIKE_NO_AUTO_SETUP', 'SKYSTRIKE_IPC_ENDPOINT', 'SKYSTRIKE_IPC_INSTANCE')
$original = @{}
foreach ($key in $keys) { $original[$key] = [Environment]::GetEnvironmentVariable($key) }
try {
    $env:SKYSTRIKE_LIVE_REGION='1'
    $env:SKYSTRIKE_NO_AUTO_SETUP = '1'
    $env:APPDATA = Join-Path $work ("skystrike-guide-" + [guid]::NewGuid().ToString('N'))
    $env:LOCALAPPDATA = Join-Path $env:APPDATA 'Local'
    $profileDir = Join-Path $env:APPDATA 'PWDS\SkyStrike'
    New-Item -ItemType Directory -Path $profileDir, $env:LOCALAPPDATA -Force | Out-Null
    @{
        mode = 'guide'
        permission = 'request_review'
        text_only = $true
        ptt_mode = $false
        tts_muted = $true
        brain_chosen = $true
        onboarding_completed = $true
        voice_downloads_approved = $false
        live_stream_enabled = $false
    } | ConvertTo-Json | Set-Content -LiteralPath "$profileDir\settings.json" -Encoding utf8NoBOM
    $env:SKYSTRIKE_IPC_ENDPOINT = '\\.\pipe\skystrike-attach'
    $env:SKYSTRIKE_IPC_INSTANCE = 'fixture-guarded'
    $init = '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"SkyStrike-fixture","version":"1"}}}'
    $ready = '{"jsonrpc":"2.0","method":"notifications/initialized","params":{}}'
    $clear = '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"overlay_annotate","arguments":{"shapes":[]}}}'

    $pre = & $tool services status --json | ConvertFrom-Json
    if ($pre.health -ne 'unavailable') { throw 'Another host is attached' }
    $owned = $null
    try {
        foreach ($verb in 'start', 'restart') {
            $prior = $owned
            if ($prior) {
                $previous = & $tool services status --json | ConvertFrom-Json
                if ($prior.HasExited -or $previous.pid -ne $prior.Id -or
                    $previous.mode -ne 'Guide' -or $previous.recent_turns -ne 0) {
                    throw 'Unexpected host before restart'
                }
            }
            $created = & $tool services $verb --json | ConvertFrom-Json
            if ($LASTEXITCODE -or !$created.running -or !$created.pid) { throw "No $verb receipt" }
            $owned = Get-Process -Id $created.pid -ErrorAction Stop
            $status = & $tool services status --json | ConvertFrom-Json
            if ($owned.Path -ne $binary -or $owned.Id -ne $status.pid -or $status.mode -ne 'Guide') {
                throw 'Different host'
            }
            if ($prior -and (!$prior.HasExited -or $prior.Id -eq $owned.Id)) {
                throw 'Restart did not rotate the host'
            }
            "Verified $verb, Guide host PID $($owned.Id)"
            for ($attempt = 0; $attempt -lt 5; $attempt++) {
                $diagnostics = & $tool doctor --auth --json | ConvertFrom-Json
                $checks = $diagnostics.supervised_actions
                if ($checks.hud_exclusion_readback -is [bool]) { break }
                Start-Sleep -Milliseconds 150
            }
            if ($diagnostics.host.pid -ne $owned.Id -or $checks.ready -ne $false -or $checks.safety_hooks -isnot [bool] -or $checks.hud_exclusion_readback -isnot [bool]) {
                throw 'Missing host readiness or unsafe Guide readiness'
            }
            "Guide remains gated. Hooks $($checks.safety_hooks), exclusion $($checks.hud_exclusion_readback)"
            $hello = @(@($init, $ready, $clear) | & $tool mcp --attach-only --mode guide 2>&1 | ForEach-Object { "$_" })
            if ($LASTEXITCODE -ne 0 -or !($hello -match "pid=$($owned.Id) ") -or
                !($hello -match 'cleared') -or ($hello -match '"isError":true')) {
                throw 'Clear overlay request failed'
            }
            'MCP clear accepted by the attached Guide host'
        }
    } finally {
        if ($owned -and !$owned.HasExited -and $owned.Path -eq $binary) {
            $status = & $tool services status --json | ConvertFrom-Json
            if ($status.pid -eq $owned.Id -and $status.mode -eq 'Guide' -and $status.recent_turns -eq 0) {
                & $tool services stop --json
                if (!$owned.WaitForExit(7000)) { throw 'Owned host did not close' }
            }
        }
    }
    $final = & $tool services status --json | ConvertFrom-Json
    if ($final.health -ne 'unavailable') { throw 'The service failed to shut down' }
    'Clean shutdown'
} finally {
    foreach ($key in $keys) {
        [Environment]::SetEnvironmentVariable($key, $original[$key], 'Process')
    }
}
