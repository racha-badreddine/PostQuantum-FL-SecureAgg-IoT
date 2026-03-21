import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler


def load_mitbih(processed_dir: str = "data/processed", test_size: float = 0.2, random_state: int = 42):
    x_path = Path(processed_dir) / "X.npy"
    y_path = Path(processed_dir) / "y.npy"
    train_idx_path = Path(processed_dir) / "train_idx.npy"
    test_idx_path = Path(processed_dir) / "test_idx.npy"
    pid_path = Path(processed_dir) / "pid.npy"

    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            "Processed files not found. Run src/preprocess.py first to create data/processed/X.npy and y.npy."
        )

    x = np.load(x_path)
    y = np.load(y_path)

    if train_idx_path.exists() and test_idx_path.exists():
        train_idx = np.load(train_idx_path)
        test_idx = np.load(test_idx_path)
    else:
        # Fallback for older processed artifacts without explicit split files.
        if not pid_path.exists():
            raise FileNotFoundError(
                "train_idx.npy/test_idx.npy not found and pid.npy missing. Re-run src/preprocess.py to generate split files."
            )
        pids = np.load(pid_path)
        unique_patients = np.unique(pids)
        rng = np.random.default_rng(seed=random_state)
        shuffled = unique_patients.copy()
        rng.shuffle(shuffled)
        n_test_patients = max(1, int(round(test_size * shuffled.size)))
        n_test_patients = min(n_test_patients, shuffled.size - 1)
        test_patients = set(shuffled[:n_test_patients].tolist())
        test_mask = np.array([pid in test_patients for pid in pids], dtype=bool)
        test_idx = np.flatnonzero(test_mask)
        train_idx = np.flatnonzero(~test_mask)

    x_train = x[train_idx]
    x_test = x[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    # Fit scaler on train only to avoid leakage.
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    return x_train, x_test, y_train, y_test