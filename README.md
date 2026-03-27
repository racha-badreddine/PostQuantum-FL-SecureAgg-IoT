# PostQuantum-FL-SecureAgg-IoT

Structured training and inference pipeline for CICIoT2023 data.

## Project Structure

- data/MERGED_CSV: Input CSV files.
- src/dataset.py: Dataset discovery, loading, and train/test split.
- src/preprocess.py: Feature cleaning, label mapping, scaler fitting.
- src/model.py: Incremental logistic model factory and artifact persistence.
- src/train.py: End-to-end training and evaluation CLI.
- src/predict.py: Inference CLI from saved artifacts.

## Why This Structure

- Keeps notebook experimentation separate from production-style scripts.
- Makes preprocessing, training, and prediction reusable and testable.
- Uses incremental training to avoid single-class shard failures.

## Setup

Install dependencies:

python -m pip install -r requirements.txt

## Train

Example for 8-class task:

python -m src.train --dataset-dir ./data/MERGED_CSV --label-column Label --label-mode 8 --train-ratio 0.8 --model-type sgd_logistic --artifact-path ./artifacts/model_8cls.joblib

Other label modes:

- 34 for original labels
- 8 for grouped classes
- 2 for Attack vs Benign

Model choices:

- sgd_logistic (default)
- sgd_hinge
- passive_aggressive

Important split behavior:

- All CSV files are discovered from the dataset directory.
- Files are shuffled with a fixed random seed before splitting.
- `train-ratio` controls the percentage of files used for training.

Training output includes:

- accuracy
- macro precision
- macro recall
- macro F1

Saved artifact contains model, scaler, feature columns, class list, and metrics.

## Predict

Run inference on a CSV file:

python -m src.predict --artifact-path ./artifacts/model_8cls.joblib --input-csv ./data/MERGED_CSV/Merged11.csv --output-csv ./artifacts/predictions.csv --head 10

## Notes

- Label column default is Label.
- Feature preprocessing handles non-numeric values, inf values, and missing values.
- If a mapped batch has no valid labels, it is skipped safely.
