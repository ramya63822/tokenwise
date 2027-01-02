# Runs a benchmark replay, or the router labelling, on the bench profile until it is complete, resuming as
# Groq's quota refills (1 request per 14.4 min per model). Keep this window open; closing it or the laptop
# sleeping pauses the run, and starting this script again resumes it. Nothing is ever started over: replays
# never get --fresh, and labelling skips prompts already in data/router_oracle.csv and reuses saved answers.
#
#   powershell -ExecutionPolicy Bypass -File bench\run_until_done.ps1                  # baseline
#   powershell -ExecutionPolicy Bypass -File bench\run_until_done.ps1 -Mode labels     # router labels (150 prompts)
#   powershell -ExecutionPolicy Bypass -File bench\run_until_done.ps1 -Mode gateway    # gateway run (later)
param(
    [ValidateSet("baseline", "labels", "gateway")] [string]$Mode = "baseline",
    [string]$Key = "tw_dev_key",
    [int]$Port = 8010,
    [int]$WaitMinutes = 30
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:TOKENWISE_PROFILE = "bench"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"  # so the log shows progress as it happens
$python = ".venv\Scripts\python.exe"
$url = "http://127.0.0.1:$Port"
$log = "bench\results\$Mode.log"

if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw "Port $Port is already in use. Stop that server first: it may be running other models."
}
$server = Start-Process $python -ArgumentList "-m", "uvicorn", "app.main:app", "--port", $Port, "--log-level", "warning" `
    -NoNewWindow -PassThru -RedirectStandardError "bench\results\server.log"
try {
    $health = $null
    for ($i = 0; $i -lt 60 -and -not $health; $i++) {
        Start-Sleep 1
        try { $health = Invoke-RestMethod "$url/health" -TimeoutSec 2 } catch {}
    }
    if (-not $health) { throw "Server did not start, see bench\results\server.log" }
    $models = "$($health.models.small) / $($health.models.large)"
    if ($health.profile -ne "bench" -or $health.failover -or $models -notmatch "gpt-oss") {
        throw "Wrong server settings: profile=$($health.profile) failover=$($health.failover) models=$models"
    }
    # The gateway run lasts days and its cache must survive a server restart: in-memory stores would
    # lose every entry on restart and quietly lower the hit rates. (labels/baseline bypass the cache.)
    if ($Mode -eq "gateway" -and ($health.kv_backend -ne "redis" -or -not $health.kv_ok -or $health.vector_backend -ne "qdrant")) {
        throw "Gateway run needs Redis + Qdrant: kv=$($health.kv_backend) kv_ok=$($health.kv_ok) vector=$($health.vector_backend). Check REDIS_URL / QDRANT_URL in .env (and that no stale env var overrides them)."
    }
    if ($Mode -eq "gateway" -and $health.router_mode -ne "trained") {
        throw "Gateway run needs the trained router: router_mode=$($health.router_mode). Check models/router.joblib and ROUTER_MODEL_PATH in .env.bench."
    }
    Write-Host "Server OK: $models, failover off, router=$($health.router_mode)@$($health.router_threshold), kv=$($health.kv_backend), vector=$($health.vector_backend). Log: $log"

    if ($Mode -eq "labels") {
        # Known-answer prompts are labelled by checking the small model's answer; the rest by a judge that
        # sees both answers in random order. The audit (judge on known-answer prompts) is on by default.
        $job = @("-m", "scripts.label_with_oracle", "--prompts", "data/router_prompts.jsonl",
                 "--out", "data/router_oracle.csv", "--gateway", $url, "--key", $Key, "--rpm", "8")
    } else {
        $job = @("-m", "bench.replay", "--mode", $Mode, "--url", $url, "--key", $Key, "--rpm", "8")
        if ($Mode -eq "baseline") { $job += "--unique" }
    }
    while ($true) {
        # In Windows PowerShell a line on stderr becomes an error, and "Stop" would end the loop on a warning.
        $ErrorActionPreference = "Continue"
        & $python @job 2>&1 | Tee-Object -FilePath $log -Append
        $code = $LASTEXITCODE
        $ErrorActionPreference = "Stop"
        if ($code -eq 0) { Write-Host "$Mode COMPLETE"; break }
        if ($server.HasExited) { throw "The server stopped, see bench\results\server.log" }
        Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm') quota used up or errors; next try in $WaitMinutes min (Ctrl+C to stop)"
        Start-Sleep -Seconds (60 * $WaitMinutes)
    }
} finally {
    Stop-Process -Id $server.Id -ErrorAction SilentlyContinue
}
