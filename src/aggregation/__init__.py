"""Aggregation backends for the FL pipeline.

Swap guide — one line in server_app.py (or via config key "aggregation"):
─────────────────────────────────────────────────────────────────────────
    "aggregation": "fedavg"      FedAvgAggregator    — classical baseline
    "aggregation": "fedmedian"   FedMedianAggregator — Byzantine-robust
    "aggregation": "fedprox"     FedProxAggregator   — non-IID optimization
    "aggregation": "scaffold"    ScaffoldAggregator  — variance reduction
    "aggregation": "secagg"      SecAggAggregator    — PQ secure aggregation
                                   ML-KEM-768 + ML-DSA-65 + Shamir + XChaCha20
"""

from src.aggregation.base import Aggregator, AggregationContext
from src.aggregation.fedavg import FedAvgAggregator
from src.aggregation.fedmedian import FedMedianAggregator
from src.aggregation.fedprox import FedProxAggregator
from src.aggregation.scaffold import ScaffoldAggregator
from src.aggregation.secagg_aggregator import SecAggAggregator

__all__ = [
    "Aggregator",
    "AggregationContext",
    "FedAvgAggregator",
    "FedMedianAggregator",
    "FedProxAggregator",
    "ScaffoldAggregator",
    "SecAggAggregator",
]
