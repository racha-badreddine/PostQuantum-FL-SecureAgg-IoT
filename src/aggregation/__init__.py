"""Aggregation backends for the FL pipeline.

Current
-------
FedAvgAggregator    Classical weighted average (McMahan et al., 2017).

Future
------
PQCSecureAggregator Post-quantum masking protocol (C library, pqc/).

Swap guide (server_app.py)
--------------------------
    # Classical (default)
    AGGREGATOR: Aggregator = FedAvgAggregator()

    # Post-quantum — one line change
    AGGREGATOR: Aggregator = PQCSecureAggregator()
"""

from src.aggregation.base import Aggregator, AggregationContext
from src.aggregation.fedavg import FedAvgAggregator
from src.aggregation.pqc_stub import PQCSecureAggregator

__all__ = [
    "Aggregator",
    "AggregationContext",
    "FedAvgAggregator",
    "PQCSecureAggregator",
]
