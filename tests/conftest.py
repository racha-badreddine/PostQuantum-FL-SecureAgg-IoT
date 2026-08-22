from __future__ import annotations

import base64

import pytest


@pytest.fixture(autouse=True)
def _secagg_server_auth_env(monkeypatch):
    try:
        from SecAgg.python_bindings.secagg_ctypes import is_available, sign_keygen
    except Exception:
        return
    if not is_available():
        return
    sign_pk, sign_sk = sign_keygen()
    monkeypatch.setenv("SECAGG_SERVER_AUTH_PK_B64", base64.b64encode(sign_pk).decode("ascii"))
    monkeypatch.setenv("SECAGG_SERVER_AUTH_SK_B64", base64.b64encode(sign_sk).decode("ascii"))
