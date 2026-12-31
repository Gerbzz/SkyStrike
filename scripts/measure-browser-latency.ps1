#Requires -Version 5.1
# Run after cargo build --locked --release -p skystrike-ui --example skystrike_aim
# Two local routes only. A lost hit invalidates the entire comparison.
[CmdletBinding()]
param(
    [ValidateRange(1,20)][int]$Trials = 5,
    [ValidateRange(0,100)][double]$MinimumSpeedup = 0
)
$ErrorActionPreference = 'Stop'
$binary = Join-Path $PSScriptRoot '..\target\release\examples\skystrike_aim.exe'
$originalMode = $env:SKYSTRIKE_BENCH_SNAPSHOT
$binaryHash = (Get-FileHash -LiteralPath $binary).Hash
$rows = @()
try {
    foreach ($trial in 1..$Trials) {
        $modes = if ($trial % 2) { 'snapshot','stream' } else { 'stream','snapshot' }
        foreach ($route in 'detector','loopback') {
            foreach ($mode in $modes) {
                $env:SKYSTRIKE_BENCH_SNAPSHOT = if ($mode -eq 'snapshot') { '1' } else { $null }
                $params = @()
                if ($route -eq 'loopback') { $params = @('--loopback') }
                $lines = & $binary @params
                $result = $lines -join [Environment]::NewLine
                if ($LASTEXITCODE -ne 0 -or $result -notmatch 'mode=(local GPU|local CPU|loopback mock) hits=30 misses=0 first=([0-9.]+) total=([0-9.]+)') {
                    throw "Trial $trial $route $mode failed. $result"
                }
                $device = $Matches[1]
                $first = [double]$Matches[2]
                $elapsed = [double]$Matches[3]
                if ($result -notmatch 'Fresh compositor frames (\d+)/30') { throw 'Missing capture receipt' }
                $streamed = [int]$Matches[1]
                if ($mode -eq 'snapshot' -and $streamed) { throw 'Unexpected stream in baseline' }
                if ($result -notmatch 'p50=([0-9.]+) p95=([0-9.]+)') { throw 'Missing distribution' }
                $rows += [pscustomobject]@{
                    Trial=$trial; Route=$route; Device=$device; Capture=$mode; Hits=30; Misses=0
                    MeanMs=$elapsed/30; FirstMs=$first; P50Ms=[double]$Matches[1]; P95Ms=[double]$Matches[2]; Streamed=$streamed
                }
            }
        }
    }
} finally {
    $env:SKYSTRIKE_BENCH_SNAPSHOT = $originalMode
}
if ((Get-FileHash -LiteralPath $binary).Hash -ne $binaryHash) { throw 'Binary changed during run' }
foreach ($route in 'detector','loopback') {
    $samples = @($rows | Where-Object Route -eq $route)
    if (@($samples.Device | Sort-Object -Unique).Count -ne 1) { throw 'Device changed within route' }
    $baseline = ($samples | Where-Object Capture -eq 'snapshot' | Measure-Object MeanMs -Average).Average
    $stream = ($samples | Where-Object Capture -eq 'stream' | Measure-Object MeanMs -Average).Average
    $ratio = $baseline / $stream
    Write-Host ("{0} {1:F2} ms snapshot, {2:F2} ms stream, {3:F2}x" -f $route,$baseline,$stream,$ratio)
    if ($ratio -lt $MinimumSpeedup) { throw "Speed requirement missed on $route" }
}
$rows
