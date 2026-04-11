$ErrorActionPreference = "Stop"

$configs = @(
    ".\configs\app_config_initial.json",
    ".\configs\app_config_fedprox.json",
    ".\configs\app_config_fedmedian.json",
    ".\configs\app_config_scaffold.json",
    ".\configs\app_config_secagg.json"
)

$python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Python environment not found at $python"
}

foreach ($config in $configs) {
    Write-Host ""
    Write-Host "=== Running $config ===" -ForegroundColor Cyan
    & $python .\run_app.py --config $config
}

Write-Host ""
Write-Host "=== Comparison Summary ===" -ForegroundColor Green

$rows = foreach ($config in $configs) {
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
