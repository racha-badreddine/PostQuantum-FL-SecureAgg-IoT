$ErrorActionPreference = "Stop"

$configs = @(
    ".\configs\app_config_initial.json",
    ".\configs\app_config_fedprox.json",
    ".\configs\app_config_fedmedian.json",
    ".\configs\app_config_scaffold.json",
    ".\configs\app_config_secagg.json",
    ".\configs\app_config_flower_secagg.json"
)

$python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Python environment not found at $python"
}

$runResults = @()
$matrixStart = Get-Date
$totalConfigs = $configs.Count
$configIndex = 0

foreach ($config in $configs) {
    $configIndex += 1
    $configStart = Get-Date
    Write-Host ""
    Write-Host ("=== [{0}/{1}] Running {2} ===" -f $configIndex, $totalConfigs, $config) -ForegroundColor Cyan

    try {
        & $python .\run_app.py --config $config
        $exitCode = $LASTEXITCODE
        if ($exitCode -ne 0) {
            throw "run_app.py exited with code $exitCode"
        }

        $elapsed = (Get-Date) - $configStart
        Write-Host ("=== Completed {0} in {1:hh\:mm\:ss} ===" -f $config, $elapsed) -ForegroundColor Green
        $runResults += [PSCustomObject]@{
            config        = $config
            status        = "success"
            duration_s    = [math]::Round($elapsed.TotalSeconds, 1)
            error_message = $null
        }
    }
    catch {
        $elapsed = (Get-Date) - $configStart
        $message = $_.Exception.Message
        Write-Warning ("Run failed for {0} after {1:hh\:mm\:ss}: {2}" -f $config, $elapsed, $message)
        $runResults += [PSCustomObject]@{
            config        = $config
            status        = "failed"
            duration_s    = [math]::Round($elapsed.TotalSeconds, 1)
            error_message = $message
        }
    }
}

Write-Host ""
Write-Host "=== Run Status Summary ===" -ForegroundColor Green
$runResults | Format-Table -AutoSize

$failedRuns = @($runResults | Where-Object { $_.status -eq "failed" })
$successfulRuns = @($runResults | Where-Object { $_.status -eq "success" })
$matrixElapsed = (Get-Date) - $matrixStart

Write-Host ""
Write-Host ("Matrix finished in {0:hh\:mm\:ss} | successful={1} failed={2}" -f $matrixElapsed, $successfulRuns.Count, $failedRuns.Count) -ForegroundColor Yellow

Write-Host ""
Write-Host "=== Comparison Summary ===" -ForegroundColor Green

$rows = foreach ($config in $successfulRuns.config) {
    $cfg = Get-Content -Path $config -Raw | ConvertFrom-Json
    $logPath = $cfg.run_log_path
    if (-not (Test-Path $logPath)) {
        Write-Warning "Missing run log: $logPath"
        continue
    }

    $log = Get-Content -Path $logPath -Raw | ConvertFrom-Json
    $summary = $log.comparison_summary
    [PSCustomObject]@{
        method                  = $summary.aggregation_method
        model                   = $summary.model_type
        logical_rounds          = $summary.logical_rounds_completed
        accuracy                = $summary.final_accuracy
        balanced_accuracy       = $summary.final_balanced_accuracy
        f1_macro                = $summary.final_f1_macro
        loss                    = $summary.final_loss
        train_time_s            = $summary.total_training_time_s
        total_comm_bytes        = $summary.total_communication_bytes
        model_comm_bytes        = $summary.model_communication_bytes
        secagg_control_bytes    = $summary.secagg_control_bytes
        secagg_state_sync_bytes = $summary.secagg_state_sync_bytes
        avg_agg_ms              = $summary.avg_aggregation_ms
        max_agg_ms              = $summary.max_aggregation_ms
        convergence_round       = $summary.convergence_round
    }
}

$rows | Format-Table -AutoSize

if ($failedRuns.Count -gt 0) {
    Write-Host ""
    Write-Host "=== Failed Config Details ===" -ForegroundColor Red
    $failedRuns | Format-Table -AutoSize
    exit 1
}
