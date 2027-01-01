[CmdletBinding()]
param([switch]$Resume,[switch]$WaitFirst)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$area = Join-Path $root 'artifacts\exploratory_v1'
$state = Join-Path $area 'progress.json'
$python = Join-Path $root '.venv\Scripts\python.exe'
function Get-ExploratoryQueueState {
    if (Test-Path -LiteralPath $state) {
        return (Get-Content -LiteralPath $state -Encoding UTF8 -Raw | ConvertFrom-Json)
    }
}
function Test-ExploratoryProcess($current) {
    if ($null -eq $current) {return $false}
    $running = Get-CimInstance -ClassName Win32_Process -Filter ("ProcessId = {0}" -f $current.pid)
    return ($null -ne $running -and $running.CommandLine -match 'queue_local\.py')
}
$current = Get-ExploratoryQueueState
if ($Resume) {
    if (Test-ExploratoryProcess $current) {throw 'Queue already running.'}
    $env:PYTHONDONTWRITEBYTECODE='1'
    $env:PYTHONUTF8='1'
    $env:PYTHONIOENCODING='utf-8'
    $env:PYTHONHASHSEED='20261222'
    $env:ROOTCELL_DENSE_STREAM='1'
    $env:TEMP = $env:TMP = Join-Path $area 'tmp'
    $token = [Guid]::NewGuid().ToString('N')
    $env:EXPLORATORY_READY = "Local\RootCellExploratory_$token"
    $ready = [Threading.EventWaitHandle]::new($false,[Threading.EventResetMode]::ManualReset,$env:EXPLORATORY_READY)
    try {
        $argsQueue = @('-B',('"{0}"' -f (Join-Path $PSScriptRoot 'queue_local.py')))
        $process = Start-Process -FilePath $python -ArgumentList $argsQueue -WorkingDirectory $root -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $area "logs\run_$token.log") -RedirectStandardError (Join-Path $area "logs\run_$token.err.log")
        if (-not $WaitFirst) {Write-Output ("Started hidden queue pid={0}" -f $process.Id);return}
        if (-not $ready.WaitOne(900000)) {throw 'No first commit signal within 15 minutes. See progress.json and logs.'}
        $current = Get-ExploratoryQueueState
        if ($current.phase -eq 'fatal' -or $current.committed -lt 1) {throw 'Queue failed. See logs/fatal.log.'}
    } finally {
        $ready.Dispose()
    }
}
if ($null -eq $current) {Write-Output 'No queue state yet.';return}
$alive = Test-ExploratoryProcess $current
$verified = $false
$verify = Join-Path $area 'replay_delivery\verification.json'
if (Test-Path -LiteralPath $verify) {
    $delivery = Get-Content -LiteralPath $verify -Raw -Encoding UTF8 | ConvertFrom-Json
    $verified = $delivery.verified
}
Write-Output ("{0} | phase={1} | pid={2} alive={3} | committed={4}/{5} failed={6} | {7} {8} | snapshot_verified={9} | updated={10}" -f $current.analysis,$current.phase,$current.pid,$alive,$current.committed,$current.expected,$current.failed,$current.tool,$current.split,$verified,$current.updated)
