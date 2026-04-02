# PostQuantum-FL-SecureAgg-IoT

Centralized baseline pipeline for CICIoT2023 that is ready to evolve into federated learning.

## Project Structure

- data/MERGED_CSV: CICIoT2023 merged CSV files.
- src/dataset.py: file listing and reproducible sampling across all CSV files.
- src/preprocess.py: label mapping, NaN/inf handling, column dropping, encoding, normalization.
- src/model.py: pure PyTorch MLP with explicit train/eval loops and artifact save/load.
- src/train.py: end-to-end centralized training and evaluation.
- src/predict.py: inference from saved artifact.

## Baseline Design

- Simple and stable: pure PyTorch MLP baseline.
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

Other label modes:

- 34 for original labels
- 8 for grouped classes
- 2 for Attack vs Benign

Recommended sample-size range:

- 200000 to 500000 rows

Optional useful arguments:

- `--drop-columns "col1,col2,col3"` to remove non-useful fields.
- `--hidden-layer-sizes "512,256,128"` to control MLP depth/width.
- `--dropout` for regularization.
- `--max-iter` to control epochs/iterations.
- `--batch-size` and `--learning-rate-init` for optimization control.
- `--optimizer adamw|adam|sgd`.
- `--scheduler none|cosine|plateau`.
- `--weight-decay`, `--label-smoothing`, `--grad-clip-norm`.
- `--no-batch-norm` to disable batch normalization layers.
- `--config` to load all parameters from a JSON file.
- `--run-log-path` to control where training logs are saved.

Recommended for imbalanced 8-class task:

- Keep sample size in 300k to 500k.
- Start with `--max-iter 30` and increase if underfitting.
- Try `--optimizer adamw --scheduler cosine --label-smoothing 0.05` for better generalization.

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
