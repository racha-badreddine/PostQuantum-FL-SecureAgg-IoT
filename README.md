# PostQuantum-FL-SecureAgg-IoT

Federated learning experiments for IoT intrusion-detection style tabular data using Flower, with multiple aggregation baselines and a post-quantum secure aggregation workflow (`pqsecagg`).

This repository is intended to be the shareable GitHub codebase for the project. Local-only folders such as virtual environments, temporary artifacts, and private datasets are not part of the published workflow.

## What This Repository Contains

- Flower-based FL runtime with one canonical entrypoint: `run_app.py`
- Aggregation baselines:
  - `fedavg`
  - `fedprox`
  - `fedmedian`
  - `scaffold`
  - `pqsecagg`
- PyTorch-based models for tabular sequence/classification experiments
- Experiment configs for baseline and secure aggregation comparisons
- Tests for aggregation logic, workflow correctness, and dataset utilities

## Repository Layout

- `run_app.py`: main runner for simulation experiments
- `run_experiment_matrix.ps1`: convenience script to run the comparison matrix
- `configs/`: experiment configs
- `src/`: Flower apps, runtime code, aggregators, evaluation/logging
- `utils/`: dataset loading, preprocessing, model helpers
- `models/`: model definitions
- `SecAgg/`: native secure aggregation implementation and Python bindings
- `tests/`: automated tests

## Requirements

- Python 3.11 or newer
- Windows PowerShell for the provided `.ps1` batch script
- A local dataset prepared in CSV form
- Build tooling if you want to rebuild the native `SecAgg` library

Python dependencies are listed in `requirements.txt`.

## Installation

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Dataset Setup

The configs expect CSV data under a dataset directory such as:

```text
./data/MERGED_CSV
```

Important:

- The dataset itself is not included in this repository.
- Update each config's `dataset_dir` field to match your local dataset location.
- Check `label_column`, `label_mode`, and any preprocessing-related config fields before running experiments.

## Main Entry Points

Run a single experiment:

```powershell
.\.venv\Scripts\python.exe .\run_app.py --config .\configs\app_config_initial.json
```

Run the comparison matrix:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_experiment_matrix.ps1
```

## Main Configs

Aligned comparison configs:

- `configs/app_config_initial.json`
- `configs/app_config_fedprox.json`
- `configs/app_config_fedmedian.json`
- `configs/app_config_scaffold.json`
- `configs/app_config_secagg.json`

These are intended to keep the training/data setup aligned while changing the aggregation method.

Additional smoke or temporary configs may exist for fast debugging, but they are not the primary research comparison configs.

## Output Files

Successful runs write outputs to:

- `artifacts/*.joblib`: saved final model artifacts
- `artifacts/logs/*.json`: detailed run logs

The JSON logs include:

- final model quality metrics
- per-round centralized metrics
- communication overhead
- secure aggregation control/state-sync overhead
- aggregation latency
- client-phase latency
- straggler and energy/resource metrics when enabled

The most important top-level log sections are:

- `comparison_summary`
- `performance_summary`
- `fit_history`
- `centralized_history`

## Reported Metrics

The current codebase already records the main metrics needed for system and model evaluation:

- Accuracy metrics:
  - `accuracy`
  - `balanced_accuracy`
  - `f1_macro`
  - `precision_macro`
  - `recall_macro`
  - `loss`
- Runtime/performance metrics:
  - `total_training_time_s`
  - `convergence_round`
  - `avg_aggregation_ms`
  - `max_aggregation_ms`
  - `avg_client_phase_ms`
  - `max_client_phase_ms`
- Communication/overhead metrics:
  - `total_communication_bytes`
  - `model_communication_bytes`
  - `secagg_control_bytes`
  - `secagg_state_sync_bytes`
- Resource/heterogeneity metrics:
  - `max_straggler_delay_s`
  - `total_energy_mj`

## Reproducing the Main Comparison

1. Install Python dependencies.
2. Prepare the dataset locally and update `dataset_dir` if needed.
3. Ensure the `SecAgg` native library is available if you want to run `pqsecagg`.
4. Run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_experiment_matrix.ps1
```

5. Inspect the generated logs under `artifacts/logs/`.

## Testing

Run the test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Notes on `pqsecagg`

- The config name `secagg` is supported as a compatibility alias, but the canonical method name is `pqsecagg`.
- The secure aggregation workflow is staged internally across setup, share exchange, masked fit, and reveal/recovery phases.
- Native secure aggregation support depends on the `SecAgg` component in this repository.

## What Is Not Intended for Publication

The published GitHub version should not include:

- `.venv/`
- `.vscode/`
- local cache folders
- temporary smoke outputs
- private or licensed datasets

The `.gitignore` is set up to exclude common local/generated clutter, but you should still review tracked files before publishing.

## License

This project is released under the MIT License. See `LICENSE`.
