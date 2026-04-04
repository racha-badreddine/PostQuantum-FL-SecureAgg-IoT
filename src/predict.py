from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..FL.utils.model import load_artifact, load_torch_classifier_from_artifact
from ..FL.utils.preprocess import prepare_inference_features


def predict_from_csv(artifact_path: str, input_csv: str, output_csv: str | None = None) -> pd.DataFrame:
    artifact = load_artifact(artifact_path)
    model = artifact.get("model")
    if model is None and "torch_training" in artifact:
        model = load_torch_classifier_from_artifact(artifact["torch_training"])
    if model is None:
        raise ValueError("Artifact does not contain a valid model payload")

    scaler = artifact["scaler"]
    label_encoder = artifact["label_encoder"]
    feature_columns = artifact["feature_columns"]
    drop_columns = artifact.get("drop_columns", [])

    df = pd.read_csv(input_csv)
    x_prepared = prepare_inference_features(df, feature_columns=feature_columns, drop_columns=drop_columns)
    x_scaled = scaler.transform(x_prepared)
    y_pred_enc = model.predict(x_scaled)
    y_pred = label_encoder.inverse_transform(y_pred_enc)

    result = df.copy()
    result["prediction"] = y_pred

    if output_csv:
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_path, index=False)

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with saved CICIoT artifact")
    parser.add_argument("--artifact-path", required=True, help="Path to saved artifact .joblib")
    parser.add_argument("--input-csv", required=True, help="Path to input CSV")
    parser.add_argument("--output-csv", default=None, help="Optional path to save predictions")
    parser.add_argument("--head", type=int, default=10, help="Number of rows to print")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred_df = predict_from_csv(
        artifact_path=args.artifact_path,
        input_csv=args.input_csv,
        output_csv=args.output_csv,
    )
    print(pred_df[["prediction"]].head(args.head).to_string(index=False))
    if args.output_csv:
        print(f"Predictions saved to: {Path(args.output_csv).resolve()}")


if __name__ == "__main__":
    main()
