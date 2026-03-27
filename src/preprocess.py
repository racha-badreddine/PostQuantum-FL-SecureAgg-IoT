from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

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
DICT_2_CLASSES["BenignTraffic"] = "Benign"


def prepare_features(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
	x = df[feature_columns].copy()
	x = x.apply(pd.to_numeric, errors="coerce")
	x = x.replace([np.inf, -np.inf], np.nan)
	x = x.fillna(x.median(numeric_only=True))
	x = x.fillna(0.0)
	return x.astype(np.float64)


def map_labels(y: pd.Series, label_mode: int) -> pd.Series:
	normalized = y.astype(str).str.strip().str.upper()
	if label_mode == 34:
		return normalized
	if label_mode == 8:
		return normalized.map(DICT_7_CLASSES)
	if label_mode == 2:
		return normalized.map(DICT_2_CLASSES)
	raise ValueError("label_mode must be one of: 34, 8, 2")


def expected_classes(label_mode: int) -> np.ndarray | None:
	if label_mode == 8:
		return np.array(sorted(set(DICT_7_CLASSES.values())))
	if label_mode == 2:
		return np.array(sorted(set(DICT_2_CLASSES.values())))
	return None


def collect_classes(
	train_files: Iterable[Path],
	label_column: str,
	label_mode: int,
	strict_min_two: bool = True,
) -> np.ndarray:
	classes: set[str] = set()
	for file in train_files:
		y_raw = pd.read_csv(file, usecols=[label_column])[label_column]
		y = map_labels(y_raw, label_mode)
		y = y.dropna()
		classes.update(y.unique().tolist())
	if strict_min_two and len(classes) < 2:
		raise ValueError("Need at least 2 classes in training data after label mapping")
	return np.array(sorted(classes))


def fit_scaler(train_files: Iterable[Path], feature_columns: list[str]) -> StandardScaler:
	scaler = StandardScaler()
	for file in train_files:
		df = pd.read_csv(file)
		x = prepare_features(df, feature_columns)
		scaler.partial_fit(x)
	return scaler


def filter_mapped_batch(x: np.ndarray, y_mapped: pd.Series) -> tuple[np.ndarray, pd.Series]:
	mask = y_mapped.notna().values
	x_valid = x[mask]
	y_valid = y_mapped[mask]
	return x_valid, y_valid

