# PostQuantum-FL-SecureAgg-IoT

Flower ServerApp/ClientApp project for federated learning on CICIoT-style tabular data, prepared for future secure/post-quantum aggregation hooks.

## Current Architecture

This repository now uses **one canonical runtime path**:

- `run_app.py` (primary entrypoint)
- Flower app components from `pyproject.toml`
- `src/server_app.py` + `src/client_app.py`
- shared state/data/config handling in `src/shared.py`

Legacy duplicate runtime flow has been removed. `src/flower_workflow.py` is kept only as a compatibility shim that delegates to `run_app.py`.

## Repository Structure

- `run_app.py`: canonical app runner (`python` mode and `cli` mode)
- `pyproject.toml`: Flower app manifest (`serverapp`, `clientapp`, default config)
- `src/server_app.py`: `ServerApp`, strategy wiring, aggregation hook integration
- `src/client_app.py`: `ClientApp`, client construction
- `src/shared.py`: config loading/normalization, data prep, partitioning, evaluation, artifact/log persistence
- `src/flower_runtime.py`: model build/parameter utilities and Flower client implementation
- `src/strategy_hooks.py`: extension interface for secure/masked aggregation
- `src/flower_workflow.py`: deprecated shim delegating to `run_app.py`
- `utils/dataset.py`: CSV discovery and sampling
- `utils/preprocess.py`: label mapping, cleanup, encoding, scaling helpers
- `utils/model.py`: PyTorch model wrappers and artifact utilities
- `models/lstm.py`: LSTM network definition
- `configs/app_config_initial.json`: active baseline config

## Setup

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run (Canonical)

Default app simulation (recommended):

```powershell
python run_app.py --config ./configs/app_config_initial.json
```

CLI-based execution through Flower app manifest:

```powershell
python run_app.py --mode cli --config ./configs/app_config_initial.json
```

Direct CLI equivalent:

```powershell
flwr run . --run-config "config_path='./configs/app_config_initial.json'" --stream
```

Windows note:

- If local SuperLink fails in CLI mode, `run_app.py` automatically falls back to in-process simulation mode.

## Compatibility Shim

This command still works but is deprecated:

```powershell
python -m src.flower_workflow --config ./configs/app_config_initial.json
```

It now only forwards to `run_app.py`.

## Config (Active)

Primary config file:

- `configs/app_config_initial.json`

Comparison config set:

- `configs/app_config_initial.json` (`fedavg`)
- `configs/app_config_fedprox.json`
- `configs/app_config_fedmedian.json`
- `configs/app_config_scaffold.json`
- `configs/app_config_secagg.json` (`pqsecagg`)

These five configs are aligned on the same baseline training/data settings so
the aggregation method is the main experimental variable.

Important fields:

- FL loop: `num_rounds`, `num_clients`, `local_epochs`
- Data: `dataset_dir`, `sample_size`, `test_size`, `label_mode`, `drop_columns`
- Model/train: `model_type`, `batch_size`, `learning_rate`, `optimizer`, `scheduler`, `dropout`
- Device/resources: `device`, `use_gpu`, `gpu_id`, `num_cpus_per_client`, `num_gpus_per_client`
- Outputs: `artifact_path`, `run_log_path`

### Auto-scaling `sample_size` by RAM

The app supports two `sample_size` modes in config:

- `sample_size_mode: "fixed"` (default): use `sample_size` as-is
- `sample_size_mode: "auto"`: estimate the largest safe value from available system RAM

Auto mode keys:

- `sample_size_auto_ram_fraction` — fraction of currently available RAM budgeted for sampled arrays
- `sample_size_auto_reserve_mb` — RAM reserved for OS/other processes
- `sample_size_auto_overhead_factor` — safety multiplier for in-memory copies during preprocessing
- `sample_size_auto_feature_hint` — estimated numeric feature count for memory modeling
- `sample_size_auto_min` — floor for resolved sample size
- `sample_size_auto_max` — optional hard cap (`null` to disable)

Example:

```json
{
  "sample_size": 50000,
  "sample_size_mode": "auto",
  "sample_size_auto_ram_fraction": 0.6,
  "sample_size_auto_reserve_mb": 1024,
  "sample_size_auto_overhead_factor": 6.0,
  "sample_size_auto_feature_hint": 40,
  "sample_size_auto_min": 10000,
  "sample_size_auto_max": 1200000
}
```

Runtime note:

- The resolved value is written into `config.sample_size_resolved` in the run log.
- This pipeline is RAM-bound for sampling/preprocessing. GPU VRAM mainly affects batch-level training memory, not full sampled dataset residency.

## Outputs

After a successful run:

- Trained federated artifact at `artifact_path`
- JSON run log at `run_log_path`
- Per-round centralized metrics include:
  - `accuracy`
  - `balanced_accuracy`
  - `f1_macro`
  - `test_loss`
  - `test_accuracy_torch`

## Aggregation Extension Point

To integrate secure/post-quantum aggregation behavior:

1. Implement a custom hook subclass in `src/strategy_hooks.py`.
2. Wire it into `AGGREGATION_HOOK` in `src/server_app.py`.

Hook stages:

- `before_aggregate(updates, context)`
- `after_aggregate(aggregated, context)`

## Notes

- The README intentionally reflects the **current app-only runtime structure**.
- Old centralized `src/train.py` / `src/predict.py` flows are no longer part of this codebase.
