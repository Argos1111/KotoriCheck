param(
    [switch]$Foreground
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = Join-Path $Root '.venv\Scripts\python.exe'
$EnvFile = Join-Path $Root '.env'
$EnvExample = Join-Path $Root '.env.example'

if (-not (Test-Path $EnvFile) -and (Test-Path $EnvExample)) {
    Copy-Item $EnvExample $EnvFile
}

# Stop existing listener on port 8005 if any
$conns = Get-NetTCPConnection -LocalPort 8005 -State Listen -ErrorAction SilentlyContinue
if ($conns) {
    $pids = $conns | Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($p in $pids) {
        if ($p -gt 0) {
            Stop-Process -Id $p -Force -ErrorAction SilentlyContinue
        }
    }
    Start-Sleep -Seconds 1
}

if ($Foreground) {
    Set-Location $Root
    & $Py server.py
    exit $LASTEXITCODE
}

$CmdLine = "cmd.exe /c `"cd /d `"$Root`" && `"$Py`" -u server.py > `"$Root\server.log`" 2>&1`""
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $CmdLine }
if ($res.ReturnValue -ne 0) {
    throw "Failed to launch whisperx-server (Win32_Process Create ReturnValue=$($res.ReturnValue))"
}
Write-Output "LAUNCHED_PID=$($res.ProcessId)"
