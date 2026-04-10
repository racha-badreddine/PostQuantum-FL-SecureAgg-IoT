"""
tests/test_preprocess.py — Unit tests for utils/preprocess.py.

Run with:  pytest tests/test_preprocess.py -v
"""
import numpy as np
import pandas as pd
import pytest

from utils.preprocess import (
    normalize_label_series,
    map_labels,
    preprocess_sampled_dataframe,
    fit_transform_features,
    encode_labels,
    FEATURE_COLUMNS,
    DICT_7_CLASSES,
)


# ── normalize_label_series ─────────────────────────────────────────────────────

class TestNormalizeLabelSeries:
    def test_uppercases(self):
        s = pd.Series(["benign", "ddos-synflood"])
        result = normalize_label_series(s)
        assert list(result) == ["BENIGN", "DDOS-SYNFLOOD"]

    def test_strips_whitespace(self):
        s = pd.Series(["  BENIGN  ", "\tDDoS-SYN_Flood\n"])
        result = normalize_label_series(s)
        assert list(result) == ["BENIGN", "DDOS-SYN_FLOOD"]

    def test_preserves_already_correct(self):
        s = pd.Series(["BENIGN", "XSS"])
        result = normalize_label_series(s)
        assert list(result) == ["BENIGN", "XSS"]


# ── map_labels ────────────────────────────────────────────────────────────────

class TestMapLabels:
    def test_mode8_maps_ddos_attacks(self):
        s = pd.Series(["DDOS-SYN_FLOOD", "DDOS-ICMP_FLOOD"])
        result = map_labels(s, label_mode=8)
        assert list(result) == ["DDoS", "DDoS"]

    def test_mode8_maps_benign(self):
        s = pd.Series(["BENIGN", "BENIGNTRAFFIC"])
        result = map_labels(s, label_mode=8)
        assert list(result) == ["Benign", "Benign"]

    def test_mode8_maps_mirai(self):
        s = pd.Series(["MIRAI-GREETH_FLOOD", "MIRAI-UDPPLAIN"])
        result = map_labels(s, label_mode=8)
        assert list(result) == ["Mirai", "Mirai"]

    def test_mode8_unknown_becomes_nan(self):
        s = pd.Series(["TOTALLY_UNKNOWN_LABEL"])
        result = map_labels(s, label_mode=8)
        assert pd.isna(result.iloc[0]), "unknown label must map to NaN, not raise"

    def test_mode2_maps_attack(self):
        s = pd.Series(["DDOS-SYN_FLOOD", "XSS", "SQLINJECTION"])
        result = map_labels(s, label_mode=2)
        assert list(result) == ["Attack", "Attack", "Attack"]

    def test_mode2_maps_benign(self):
        s = pd.Series(["BENIGN", "BENIGNTRAFFIC"])
        result = map_labels(s, label_mode=2)
        assert list(result) == ["Benign", "Benign"]

    def test_mode34_returns_normalized_raw(self):
        s = pd.Series(["  xss  ", "BENIGN"])
        result = map_labels(s, label_mode=34)
        assert list(result) == ["XSS", "BENIGN"]

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            map_labels(pd.Series(["BENIGN"]), label_mode=99)

    def test_all_dict7_keys_map_to_something(self):
        keys = pd.Series(list(DICT_7_CLASSES.keys()))
        result = map_labels(keys, label_mode=8)
        assert result.notna().all(), "some DICT_7_CLASSES keys did not map"


# ── preprocess_sampled_dataframe ──────────────────────────────────────────────

def _make_df(n: int = 100) -> pd.DataFrame:
    """Synthetic DataFrame mimicking CICIoT CSV structure."""
    rng = np.random.default_rng(0)
    data = {col: rng.standard_normal(n) for col in FEATURE_COLUMNS}
    labels = ["BENIGN", "DDOS-SYN_FLOOD", "MIRAI-UDPPLAIN", "XSS"] * (n // 4)
    data["Label"] = labels[:n]
    return pd.DataFrame(data)


class TestPreprocessSampledDataframe:
    def test_returns_four_items(self):
        df = _make_df()
        result = preprocess_sampled_dataframe(df, label_column="Label", label_mode=8)
        assert len(result) == 4

    def test_x_and_y_have_same_length(self):
        df = _make_df()
        x, y, _, _ = preprocess_sampled_dataframe(df, label_column="Label", label_mode=8)
        assert len(x) == len(y)

    def test_no_label_column_in_x(self):
        df = _make_df()
        x, _, _, _ = preprocess_sampled_dataframe(df, label_column="Label", label_mode=8)
        assert "Label" not in x.columns

    def test_drops_constant_columns(self):
        df = _make_df()
        df["ConstantCol"] = 42.0   # always same value → should be dropped
        x, _, cols, stats = preprocess_sampled_dataframe(df, label_column="Label", label_mode=8)
        assert "ConstantCol" not in x.columns
        assert stats["dropped_constant_columns"] >= 1

    def test_fills_nan_with_median(self):
        df = _make_df()
        df.iloc[0, 0] = np.nan   # inject NaN into first feature
        x, _, _, _ = preprocess_sampled_dataframe(df, label_column="Label", label_mode=8)
        assert not x.isnull().any().any(), "NaNs remain after preprocess"

    def test_fills_inf_values(self):
        df = _make_df()
        df.iloc[1, 0] = np.inf
        df.iloc[2, 1] = -np.inf
        x, _, _, _ = preprocess_sampled_dataframe(df, label_column="Label", label_mode=8)
        assert not np.isinf(x.values).any(), "Infs remain after preprocess"

    def test_rows_with_unmappable_labels_dropped(self):
        df = _make_df(100)
        df.loc[df.index[:10], "Label"] = "UNKNOWN_GARBAGE"
        x, y, _, stats = preprocess_sampled_dataframe(df, label_column="Label", label_mode=8)
        assert stats["rows_dropped"] == 10
        assert len(x) == len(y) == 90

    def test_stats_row_counts_correct(self):
        df = _make_df(80)
        _, _, _, stats = preprocess_sampled_dataframe(df, label_column="Label", label_mode=8)
        assert stats["rows_total"] == 80
        assert stats["rows_kept"] + stats["rows_dropped"] == stats["rows_total"]

    def test_missing_label_column_raises(self):
        df = _make_df()
        df = df.drop(columns=["Label"])
        with pytest.raises(ValueError, match="Label column"):
            preprocess_sampled_dataframe(df, label_column="Label", label_mode=8)

    def test_drop_columns_removes_named_columns(self):
        df = _make_df()
        x, _, _, _ = preprocess_sampled_dataframe(
            df, label_column="Label", label_mode=8, drop_columns=["Header_Length"]
        )
        assert "Header_Length" not in x.columns


# ── fit_transform_features ────────────────────────────────────────────────────

class TestFitTransformFeatures:
    def _make_split(self, n_train: int = 80, n_test: int = 20, d: int = 5):
        rng = np.random.default_rng(1)
        x_train = pd.DataFrame(rng.standard_normal((n_train, d)))
        x_test = pd.DataFrame(rng.standard_normal((n_test, d)) + 5.0)
        return x_train, x_test

    def test_output_shapes(self):
        x_train, x_test = self._make_split()
        x_tr, x_te, _ = fit_transform_features(x_train, x_test)
        assert x_tr.shape == x_train.shape
        assert x_te.shape == x_test.shape

    def test_train_mean_near_zero(self):
        x_train, x_test = self._make_split(n_train=10000, d=3)
        x_tr, _, _ = fit_transform_features(x_train, x_test)
        np.testing.assert_allclose(x_tr.mean(axis=0), 0.0, atol=0.05)

    def test_train_std_near_one(self):
        x_train, x_test = self._make_split(n_train=10000, d=3)
        x_tr, _, _ = fit_transform_features(x_train, x_test)
        np.testing.assert_allclose(x_tr.std(axis=0), 1.0, atol=0.05)

    def test_scaler_returned(self):
        from sklearn.preprocessing import StandardScaler
        x_train, x_test = self._make_split()
        _, _, scaler = fit_transform_features(x_train, x_test)
        assert isinstance(scaler, StandardScaler)


# ── encode_labels ─────────────────────────────────────────────────────────────

class TestEncodeLabels:
    def test_output_shapes(self):
        y_train = pd.Series(["DDoS", "Benign", "Mirai", "Benign"])
        y_test = pd.Series(["DDoS", "Benign"])
        y_tr, y_te, _ = encode_labels(y_train, y_test)
        assert y_tr.shape == (4,)
        assert y_te.shape == (2,)

    def test_same_label_same_int(self):
        y_train = pd.Series(["DDoS", "Benign", "DDoS"])
        y_test = pd.Series(["Benign"])
        y_tr, y_te, enc = encode_labels(y_train, y_test)
        ddos_idx = list(enc.classes_).index("DDoS")
        benign_idx = list(enc.classes_).index("Benign")
        assert y_tr[0] == ddos_idx
        assert y_tr[1] == benign_idx
        assert y_te[0] == benign_idx

    def test_classes_are_sorted(self):
        y_train = pd.Series(["Mirai", "DDoS", "Benign"])
        y_test = pd.Series(["DDoS"])
        _, _, enc = encode_labels(y_train, y_test)
        assert list(enc.classes_) == sorted(enc.classes_)
