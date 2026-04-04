# PostQuantum-FL-SecureAgg-IoT

Centralized baseline pipeline for CICIoT2023 that is ready to evolve into federated learning.

## Project Structure

- data/MERGED_CSV: CICIoT2023 merged CSV files.
- src/dataset.py: file listing and reproducible sampling across all CSV files.
- src/preprocess.py: label mapping, NaN/inf handling, column dropping, encoding, normalization.
- src/model.py: pure PyTorch MLP + 1D CNN (tabular) with explicit train/eval loops and artifact save/load.
- src/models/lstm.py: LSTM network definition for tabular flows as sequence length 1.
- src/train.py: end-to-end centralized training and evaluation.
- src/predict.py: inference from saved artifact.

## Baseline Design

- Simple and stable: pure PyTorch MLP baseline.
- Strong tabular deep baseline: 1D CNN with Conv backbone + dense head for local feature interactions.
- Research-style sequence baseline: 2-layer LSTM on reshaped tabular input `(batch, 1, num_features)`.
- Flower-ready: model state dict and config are saved in the artifact.
- Reproducible: deterministic sampling and split with `--random-state`.
- FL-compatible: same clean tabular preprocessing can be reused in client-side training later.

## Setup

Install dependencies:

python -m pip install -r requirements.txt

## Train

Default flow now loads parameters from a JSON config file:

python -m src.train --config ./configs/train_config.json

You can still override any setting from CLI (CLI values take precedence over config values):

python -m src.train --config ./configs/train_config.json --max-iter 30 --optimizer adamw --scheduler cosine

Example (8-class grouped labels, 300k sampled rows) using only CLI:

python -m src.train --dataset-dir ./data/MERGED_CSV --label-column Label --label-mode 8 --sample-size 300000 --test-size 0.2 --max-iter 30 --batch-size 2048 --learning-rate-init 0.001 --artifact-path ./artifacts/mlp_8cls_torch.joblib

CNN example (recommended starting point for your dataset):

python -m src.train --dataset-dir ./data/MERGED_CSV --label-column Label --label-mode 8 --sample-size 500000 --test-size 0.2 --model-type cnn --cnn-channels 64,128,256 --cnn-kernel-size 5 --cnn-stride 1 --hidden-layer-sizes 256,128 --dropout 0.25 --max-iter 60 --batch-size 1024 --learning-rate-init 0.001 --optimizer adamw --scheduler cosine --weight-decay 0.00001 --label-smoothing 0.03 --grad-clip-norm 1.0 --artifact-path ./artifacts/cnn_8cls_torch_tuned_v1.joblib

Other label modes:

- 34 for original labels
- 8 for grouped classes
- 2 for Attack vs Benign

Recommended sample-size range:

- 200000 to 500000 rows

Optional useful arguments:

- `--drop-columns "col1,col2,col3"` to remove non-useful fields.
- `--hidden-layer-sizes "512,256,128"` to control MLP depth/width.
- `--model-type mlp|cnn` to choose architecture.
- `--cnn-channels "64,128,256"` for Conv1D backbone width (CNN mode).
- `--cnn-kernel-size` and `--cnn-stride` for CNN receptive field.
- `--dropout` for regularization.
- `--max-iter` to control epochs/iterations.
- `--batch-size` and `--learning-rate-init` for optimization control.
- `--optimizer adamw|adam|sgd`.
- `--scheduler none|cosine|plateau`.
- `--weight-decay`, `--label-smoothing`, `--grad-clip-norm`.
- `--log-every N` to print live progress every N epochs.
- `--quiet` to disable epoch-by-epoch live console logs.
- `--no-batch-norm` to disable batch normalization layers.
- `--config` to load all parameters from a JSON file.
- `--run-log-path` to control where training logs are saved.

Recommended for imbalanced 8-class task:

- Keep sample size in 300k to 500k.
- Start with `--max-iter 30` and increase if underfitting.
- Try `--optimizer adamw --scheduler cosine --label-smoothing 0.05` for better generalization.

CNN recommendation for your current setup:

- Start with `--model-type cnn --sample-size 500000`.
- Use `--cnn-channels 64,128,256 --cnn-kernel-size 5 --hidden-layer-sizes 256,128`.
- Keep `--optimizer adamw --scheduler cosine --label-smoothing 0.03 --grad-clip-norm 1.0`.
- Compare by `f1_macro`, `balanced_accuracy`, and per-class recall (not only accuracy).

If you observe collapse to a rare class (for example most DDoS/DoS predicted as BruteForce), use these configs:

- `./configs/train_config_cnn_tuned_v2_softweights.json`:
	softened and clipped class weights (`class_weight_power=0.35`, clip range `0.5..25`).
- `./configs/train_config_cnn_tuned_v2_noweights.json`:
	no class weights baseline (`no_class_weights=true`).

Quick rerun commands:

python -m src.train --config ./configs/train_config_cnn_tuned_v2_softweights.json --log-every 1

python -m src.train --config ./configs/train_config_cnn_tuned_v2_noweights.json --log-every 1

LSTM run command:

python -m src.train --config ./configs/train_config_lstm_v1.json --log-every 1

## Federated Learning (Flower Workflow)

The FL workflow is now structured under `./FL` and uses Flower (`flwr`) with FedAvg.

Run:

python -m FL.flower_workflow --config ./FL/fl_config_flower_initial.json

Current behavior:

- keeps the same centralized preprocessing pipeline,
- partitions train data across clients (`partition=device_group`),
- runs client-local training for `local_epochs`,
- uses Flower FedAvg server-side aggregation,
- evaluates global model centrally each round on the shared test split.

Outputs:

- federated artifact: `./artifacts/fl_flower_lstm_fedavg_initial.joblib`
- federated JSON run log: `./artifacts/logs/fl_flower_lstm_fedavg_initial_log.json`

Starter config (based on your setup):

- `./FL/fl_config_flower_initial.json`

## Federated Learning (Flower ServerApp/ClientApp)

New app-style layout is available under `./FL/flower_app` with clear extension points:

- `server_app.py`: Flower `ServerApp` and strategy wiring.
- `client_app.py`: Flower `ClientApp` and client construction.
- `strategy_hooks.py`: hook interface for masked/PQ aggregation injection.
- `shared.py`: shared config/data prep/evaluation and artifact persistence.
- `app_config_initial.json`: current GPU-ready baseline config.

Run the app-style simulation (non-deprecated API):

python -m FL.flower_app.run_app --config ./FL/flower_app/app_config_initial.json

To avoid the Flower Python API deprecation warning entirely, use CLI mode:

python -m FL.flower_app.run_app --mode cli --config ./FL/flower_app/app_config_initial.json

On Windows, if local SuperLink fails in CLI mode, `run_app.py` now auto-falls back to in-process simulation mode.

Direct CLI equivalent:

flwr run FL/flower_app --run-config "config_path='./FL/flower_app/app_config_initial.json'" --stream

Optional: app manifest for `flwr run` is included at `./FL/flower_app/pyproject.toml`.

LSTM input handling note:

- Preprocessing stays the same (sampling, cleaning, split, scaling).
- Immediately before model forward, each tabular sample is reshaped from `(num_features,)` to `(1, num_features)`.
- Effective tensor shape in training is `(batch_size, 1, num_features)`.

Training output includes:

- rows kept/dropped after label mapping
- number of features and classes
- class distribution in evaluation split
- accuracy
- macro precision
- macro recall
- macro F1
- weighted/micro precision/recall/F1
- balanced accuracy
- Cohen kappa and Matthews correlation coefficient
- top-2 accuracy and log loss
- torch test loss and test accuracy
- best validation epoch/loss from early stopping
- confusion matrix and per-class metrics (in artifact + run log)

Each run also writes a text log with:

- full effective config
- epoch-by-epoch train/validation losses and accuracies
- learning rate per epoch
- global and per-class metrics
- confusion matrix

If `--run-log-path` is not provided, logs are saved under `./artifacts/logs/` with a timestamp.

Real-time visibility while training:

- Console now prints live epoch logs by default.
- For less noisy output, use `--log-every 2` (or larger).
- Every run also writes a live log file (same name as run log with `_live` suffix) that is updated during training.
- To monitor real-time file logs: `Get-Content ./artifacts/logs/<your_log_file>_live.txt -Wait`.

Performance-focused example:

python -m src.train --dataset-dir ./data/MERGED_CSV --label-column Label --label-mode 8 --sample-size 300000 --test-size 0.2 --hidden-layer-sizes 512,256,128 --dropout 0.25 --max-iter 50 --batch-size 2048 --learning-rate-init 0.001 --optimizer adamw --scheduler cosine --weight-decay 0.00001 --label-smoothing 0.05 --grad-clip-norm 1.0 --artifact-path ./artifacts/mlp_8cls_torch_tuned.joblib

## Preprocessing Steps

1. Sample rows from all CSV files (reproducible).
2. Map labels for selected task (`34`, `8`, or `2`).
3. Drop rows with unmapped labels.
4. Drop explicitly provided non-useful columns.
5. Keep numeric features only.
6. Replace `inf/-inf` with `NaN`, then impute with median (fallback `0.0`).
7. Drop constant columns.
8. Split train/test with stratification.
9. Label encode targets and standard-scale features.

Saved artifact contains model, scaler, label encoder, feature columns, settings, metrics, and PyTorch state/config for FL handoff.

## Predict

Run inference on a CSV file:

python -m src.predict --artifact-path ./artifacts/mlp_8cls_torch.joblib --input-csv ./data/MERGED_CSV/Merged11.csv --output-csv ./artifacts/predictions.csv --head 10

## Notes

- Label column default is `Label`.
- Label strings are normalized (trim + uppercase) before mapping.
- This pipeline is centralized by design and intended as a reliable baseline before FedAvg and secure aggregation stages.
