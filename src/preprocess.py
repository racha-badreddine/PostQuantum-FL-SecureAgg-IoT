from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import wfdb
from tqdm import tqdm

# AAMI heartbeat grouping used by most MIT-BIH arrhythmia baselines.
LABEL_MAP = {
    "N": "N",
    "L": "N",
    "R": "N",
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",
    "V": "V",
    "E": "V",
    "F": "F",
    "/": "Q",
    "f": "Q",
    "Q": "Q",
}

CLASS_NAMES = ["N", "S", "V", "F", "Q"]
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def read_record_ids(data_dir: Path) -> list[str]:
    records_file = data_dir / "RECORDS"
    if not records_file.exists():
        raise FileNotFoundError(f"Could not find RECORDS file at: {records_file}")

    return [line.strip() for line in records_file.read_text().splitlines() if line.strip()]


def choose_channel_index(sig_name: list[str]) -> int:
    if "MLII" in sig_name:
        return sig_name.index("MLII")
    if "II" in sig_name:
        return sig_name.index("II")
    return 0


def resample_beat(beat: np.ndarray, target_len: int) -> np.ndarray:
    if len(beat) == target_len:
        return beat.astype(np.float32)

    src_x = np.linspace(0.0, 1.0, num=len(beat), dtype=np.float32)
    dst_x = np.linspace(0.0, 1.0, num=target_len, dtype=np.float32)
    return np.interp(dst_x, src_x, beat).astype(np.float32)


def extract_record_beats(
    signal: np.ndarray,
    ann_samples: np.ndarray,
    ann_symbols: list[str],
    fs: float,
    target_len: int,
) -> tuple[list[np.ndarray], list[int]]:
    beats: list[np.ndarray] = []
    labels: list[int] = []

    left = int(0.5 * fs)
    right = int(0.5 * fs)

    for i, symbol in enumerate(ann_symbols):
        aami_class = LABEL_MAP.get(symbol)
        if aami_class is None:
            continue

        start = ann_samples[i] - left
        end = ann_samples[i] + right
        if start < 0 or end > len(signal):
            continue

        beat = signal[start:end]
        beat = resample_beat(beat, target_len=target_len)
        beats.append(beat)
        labels.append(CLASS_TO_INDEX[aami_class])

    return beats, labels


def build_patient_split_indices(
    pids: np.ndarray,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    unique_patients = np.unique(pids)
    if unique_patients.size < 2:
        raise RuntimeError("Need at least 2 unique patients to build a train/test split.")

    rng = np.random.default_rng(seed=random_state)
    shuffled = unique_patients.copy()
    rng.shuffle(shuffled)

    n_test_patients = max(1, int(round(test_size * shuffled.size)))
    n_test_patients = min(n_test_patients, shuffled.size - 1)

    test_patients = set(shuffled[:n_test_patients].tolist())
    test_mask = np.array([pid in test_patients for pid in pids], dtype=bool)

    test_idx = np.flatnonzero(test_mask)
    train_idx = np.flatnonzero(~test_mask)
    return train_idx.astype(np.int64), test_idx.astype(np.int64)


def zscore_per_beat(x: np.ndarray) -> np.ndarray:
    means = x.mean(axis=1, keepdims=True)
    stds = x.std(axis=1, keepdims=True)
    return ((x - means) / (stds + 1e-8)).astype(np.float32)


def build_dataset(
    data_dir: Path,
    output_dir: Path,
    target_len: int,
    test_size: float,
    random_state: int,
) -> None:
    records = read_record_ids(data_dir)
    all_beats: list[np.ndarray] = []
    all_labels: list[int] = []
    all_pid: list[str] = []

    for record in tqdm(records, desc="Processing MIT-BIH records"):
        record_path = data_dir / record
        signal, meta = wfdb.rdsamp(str(record_path))
        ann = wfdb.rdann(str(record_path), "atr")

        channel_idx = choose_channel_index(meta["sig_name"])
        lead_signal = signal[:, channel_idx]

        beats, labels = extract_record_beats(
            signal=lead_signal,
            ann_samples=ann.sample,
            ann_symbols=ann.symbol,
            fs=float(meta["fs"]),
            target_len=target_len,
        )
        all_beats.extend(beats)
        all_labels.extend(labels)
        all_pid.extend([record] * len(beats))

    if not all_beats:
        raise RuntimeError("No valid beats were extracted. Check data path and annotations.")

    x = np.asarray(all_beats, dtype=np.float32)
    y = np.asarray(all_labels, dtype=np.int64)
    pids = np.asarray(all_pid, dtype="<U8")
    x = zscore_per_beat(x)

    train_idx, test_idx = build_patient_split_indices(
        pids=pids,
        test_size=test_size,
        random_state=random_state,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "X.npy", x)
    np.save(output_dir / "y.npy", y)
    np.save(output_dir / "pid.npy", pids)
    np.save(output_dir / "train_idx.npy", train_idx)
    np.save(output_dir / "test_idx.npy", test_idx)
    np.save(output_dir / "class_names.npy", np.array(CLASS_NAMES, dtype="<U1"))

    print(f"Saved beats: {x.shape[0]}")
    print(f"Saved input shape: {x.shape}")
    print(f"Saved labels shape: {y.shape}")
    print(f"Saved pid shape: {pids.shape}")
    print(f"Saved split indices: train={train_idx.shape[0]}, test={test_idx.shape[0]}")

    train_unique = np.unique(pids[train_idx]).shape[0]
    test_unique = np.unique(pids[test_idx]).shape[0]
    print(f"Unique patients in split: train={train_unique}, test={test_unique}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess MIT-BIH ECG records into beat windows")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing MIT-BIH record files")
    parser.add_argument("--output-dir", type=Path, default=Path("data") / "processed", help="Directory where processed arrays are stored")
    parser.add_argument("--target-len", type=int, default=187, help="Output beat length expected by the model")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of patients assigned to the test split")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for patient split")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_dataset(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        target_len=args.target_len,
        test_size=args.test_size,
        random_state=args.random_state,
    )