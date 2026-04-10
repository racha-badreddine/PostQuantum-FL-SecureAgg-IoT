from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

FEATURE_COLUMNS = [
	"Header_Length",
	"Protocol Type",
	"Rate",
	"fin_flag_number",
	"syn_flag_number",
	"rst_flag_number",
	"psh_flag_number",
	"ack_flag_number",
	"ece_flag_number",
	"cwr_flag_number",
	"ack_count",
	"syn_count",
	"fin_count",
	"rst_count",
	"HTTP",
	"HTTPS",
	"DNS",
	"Telnet",
	"SMTP",
	"SSH",
	"IRC",
	"TCP",
	"UDP",
	"DHCP",
	"ARP",
	"ICMP",
	"IPv",
	"LLC",
	"Tot sum",
	"Min",
	"Max",
	"AVG",
	"Std",
	"Tot size",
	"IAT",
	"Number",
	"Variance",
]

DICT_7_CLASSES = {
	"DDOS-RSTFINFLOOD": "DDoS",
	"DDOS-PSHACK_FLOOD": "DDoS",
	"DDOS-SYN_FLOOD": "DDoS",
	"DDOS-UDP_FLOOD": "DDoS",
	"DDOS-TCP_FLOOD": "DDoS",
	"DDOS-ICMP_FLOOD": "DDoS",
	"DDOS-SYNONYMOUSIP_FLOOD": "DDoS",
	"DDOS-ACK_FRAGMENTATION": "DDoS",
	"DDOS-UDP_FRAGMENTATION": "DDoS",
	"DDOS-ICMP_FRAGMENTATION": "DDoS",
	"DDOS-SLOWLORIS": "DDoS",
	"DDOS-HTTP_FLOOD": "DDoS",
	"DOS-UDP_FLOOD": "DoS",
	"DOS-SYN_FLOOD": "DoS",
	"DOS-TCP_FLOOD": "DoS",
	"DOS-HTTP_FLOOD": "DoS",
	"MIRAI-GREETH_FLOOD": "Mirai",
	"MIRAI-GREIP_FLOOD": "Mirai",
	"MIRAI-UDPPLAIN": "Mirai",
	"RECON-PINGSWEEP": "Recon",
	"RECON-OSSCAN": "Recon",
	"RECON-PORTSCAN": "Recon",
	"VULNERABILITYSCAN": "Recon",
	"RECON-HOSTDISCOVERY": "Recon",
	"DNS_SPOOFING": "Spoofing",
	"MITM-ARPSPOOFING": "Spoofing",
	"BENIGN": "Benign",
	"BENIGNTRAFFIC": "Benign",
	"BROWSERHIJACKING": "Web",
	"BACKDOOR_MALWARE": "Web",
	"XSS": "Web",
	"UPLOADING_ATTACK": "Web",
	"SQLINJECTION": "Web",
	"COMMANDINJECTION": "Web",
	"DICTIONARYBRUTEFORCE": "BruteForce",
}

DICT_2_CLASSES = {k: "Attack" for k in DICT_7_CLASSES.keys()}
DICT_2_CLASSES["BENIGN"] = "Benign"
DICT_2_CLASSES["BENIGNTRAFFIC"] = "Benign"


def normalize_label_series(y: pd.Series) -> pd.Series:
	return y.astype(str).str.strip().str.upper()


def map_labels(y: pd.Series, label_mode: int) -> pd.Series:
	normalized = normalize_label_series(y)
	if label_mode == 34:
		return normalized
	if label_mode == 8:
		return normalized.map(DICT_7_CLASSES)
	if label_mode == 2:
		return normalized.map(DICT_2_CLASSES)
	raise ValueError("label_mode must be one of: 34, 8, 2")


def preprocess_sampled_dataframe(
	df: pd.DataFrame,
	label_column: str,
	label_mode: int,
	drop_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[str], dict[str, int]]:
	if label_column not in df.columns:
		raise ValueError(f"Label column '{label_column}' not found in sampled data")

	drop_set = {c for c in (drop_columns or []) if c and c != label_column}
	columns_to_drop = [c for c in drop_set if c in df.columns]
	df = df.drop(columns=columns_to_drop)

	y_mapped = map_labels(df[label_column], label_mode=label_mode)
	valid_mask = y_mapped.notna()
	rows_total = len(df)
	rows_kept = int(valid_mask.sum())
	df = df.loc[valid_mask].copy()
	y = y_mapped.loc[valid_mask].copy()

	x_raw = df.drop(columns=[label_column])
	x_numeric = x_raw.apply(pd.to_numeric, errors="coerce")
	x_numeric = x_numeric.select_dtypes(include=[np.number])

	constant_cols = [c for c in x_numeric.columns if x_numeric[c].nunique(dropna=True) <= 1]
	if constant_cols:
		x_numeric = x_numeric.drop(columns=constant_cols)

	x_numeric = x_numeric.replace([np.inf, -np.inf], np.nan)
	x_numeric = x_numeric.fillna(x_numeric.median(numeric_only=True))
	x_numeric = x_numeric.fillna(0.0)
	x_numeric = x_numeric.astype(np.float64)

	if x_numeric.empty:
		raise ValueError("No usable numeric feature columns after preprocessing")

	stats = {
		"rows_total": rows_total,
		"rows_kept": rows_kept,
		"rows_dropped": rows_total - rows_kept,
		"num_features": int(x_numeric.shape[1]),
		"dropped_explicit_columns": len(columns_to_drop),
		"dropped_constant_columns": len(constant_cols),
	}

	return x_numeric, y, list(x_numeric.columns), stats


def prepare_inference_features(
	df: pd.DataFrame,
	feature_columns: Sequence[str],
	drop_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
	drop_set = {c for c in (drop_columns or []) if c}
	columns_to_drop = [c for c in drop_set if c in df.columns and c not in feature_columns]
	x = df.drop(columns=columns_to_drop, errors="ignore")
	x = x.reindex(columns=list(feature_columns), fill_value=0.0)
	x = x.apply(pd.to_numeric, errors="coerce")
	x = x.replace([np.inf, -np.inf], np.nan)
	x = x.fillna(x.median(numeric_only=True))
	x = x.fillna(0.0)
	return x.astype(np.float64)


def fit_transform_features(
	x_train: pd.DataFrame,
	x_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
	scaler = StandardScaler()
	x_train_scaled = scaler.fit_transform(x_train)
	x_test_scaled = scaler.transform(x_test)
	return x_train_scaled, x_test_scaled, scaler


def encode_labels(
	y_train: pd.Series,
	y_test: pd.Series,
) -> tuple[np.ndarray, np.ndarray, LabelEncoder]:
	encoder = LabelEncoder()
	y_train_enc = encoder.fit_transform(y_train)
	y_test_enc = encoder.transform(y_test)
	return y_train_enc, y_test_enc, encoder

