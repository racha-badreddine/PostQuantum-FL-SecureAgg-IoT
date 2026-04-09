from __future__ import annotations

import numpy as np

from src.aggregation.base import Aggregator, AggregationContext


class PQCSecureAggregator(Aggregator):
    """Post-quantum secure aggregation — C library integration stub.

    Drop-in replacement for FedAvgAggregator.  Once the C implementation
    in ``pqc/`` is built, wrap it here and change the one-liner in
    ``server_app.py``:

        AGGREGATOR: Aggregator = PQCSecureAggregator()

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Protocol: SecAgg with post-quantum key exchange
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    Round setup  (once per FL round, before clients train)
      1. Each client generates a PQC key pair — e.g. ML-KEM (Kyber).
      2. Server collects public keys and distributes them.

    Client-side masking  (inside TorchFlowerClient.fit — future)
      3. Client i derives pairwise seeds via KEM encapsulation:
             seed_ij = KEM_decap(encap_j → i)
      4. Client i computes its mask from all pairwise PRG outputs:
             mask_i = Σ_{j>i} PRG(seed_ij) − Σ_{j<i} PRG(seed_ji)
         (Masks are designed to cancel: Σ_i mask_i = 0)
      5. Client i sends the masked update:
             u_i' = u_i + mask_i

    Server-side aggregation  (this method)
      6. Server receives masked updates {u_i'}.
      7. Because Σ mask_i = 0:
             Σ u_i' = Σ u_i   (true gradient sum, masks cancelled)
      8. Divide by N (or apply per-client weights) to get global model.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    C library integration sketch (fill in once pqc/ is ready)
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        import ctypes, numpy as np

        _lib = ctypes.CDLL("./pqc/build/libsecagg.so")

        # int secagg_aggregate(
        #     const double* updates,   // flat [num_clients × num_params]
        #     const int*    weights,   // sample counts per client
        #     int           num_clients,
        #     int           num_params,
        #     double*       out        // output buffer [num_params]
        # );
        _lib.secagg_aggregate.argtypes = [
            ctypes.POINTER(ctypes.c_double),  # updates (row-major)
            ctypes.POINTER(ctypes.c_int),     # weights
            ctypes.c_int,                      # num_clients
            ctypes.c_int,                      # num_params
            ctypes.POINTER(ctypes.c_double),  # out
        ]
        _lib.secagg_aggregate.restype = ctypes.c_int   # 0 = success

    See: pqc/README.md for build instructions and full API reference.
    """

    def aggregate(
        self,
        updates: list[list[np.ndarray]],
        context: AggregationContext,
    ) -> list[np.ndarray]:
        raise NotImplementedError(
            "PQCSecureAggregator is not yet implemented.\n"
            "Steps:\n"
            "  1. Build the C library:  cd pqc && make\n"
            "  2. Wrap via ctypes (see docstring above)\n"
            "  3. Implement masking in TorchFlowerClient.fit()\n"
            "Reference: pqc/README.md"
        )
