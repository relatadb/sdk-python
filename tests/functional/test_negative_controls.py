"""Negative controls: the suite's value checks reject deliberately wrong server responses (#6894).

These run offline (no server). Each feeds a wrong wire body through the real SDK decode path via
an ``httpx.MockTransport`` and requires the shared ``check_*`` helper to fail, so the live tests
that use those helpers cannot pass vacuously.
"""
from __future__ import annotations

from typing import Any

import httpx
import pytest
from functional_support import check_embedding_flag, check_health, check_replay

from relata import RelataClient
from relata._http import HttpTransport

pytestmark = pytest.mark.offline
BASE = "http://relata.invalid"


def _client(body: dict[str, Any]) -> RelataClient:
    """Same mock-wiring pattern as tests/test_task_receipt_fixtures_5666.py."""
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=body))
    client = RelataClient(BASE, purpose="investigation")
    client._RelataClient__sync_transport = HttpTransport(  # type: ignore[attr-defined]
        BASE, client._bearer_token, client._timeout, transport=transport,
        extra_headers=client._extra_headers,
    )
    return client


def test_check_health_rejects_unhealthy_node() -> None:
    health = _client({"status": "degraded", "profile": "free", "node_id": "n1"}).health()
    with pytest.raises(AssertionError):
        check_health(health)


def test_check_health_accepts_healthy_node() -> None:
    check_health(_client({"status": "ok", "profile": "free", "node_id": "n1"}).health())


def test_check_replay_rejects_a_second_write() -> None:
    first = {"inserted": 2, "updated": 0}
    with pytest.raises(AssertionError):  # no replay flag: the server wrote again
        check_replay(first, {"inserted": 2, "updated": 0})
    with pytest.raises(AssertionError):  # flagged, but a different receipt
        check_replay(first, {"inserted": 1, "updated": 1, "idempotent_replay": True})
    check_replay(first, {"inserted": 2, "updated": 0, "idempotent_replay": True})


def test_check_embedding_flag_rejects_missing_or_wrong_flag() -> None:
    sql = "HYBRID_SEARCH FROM T QUERY 'x' LIMIT 1"
    no_flag = _client({"rows": 1, "data": [{"a": 1}]}).query(sql)
    with pytest.raises(AssertionError):
        check_embedding_flag(no_flag, embedder_configured=False)
    semantic = _client({
        "rows": 1, "data": [{"a": 1}],
        "embedding": {"mode": "semantic", "semantic": True, "model": "m:1", "reason": None},
    }).query(sql)
    with pytest.raises(AssertionError):  # no embedder configured, yet it claims semantic
        check_embedding_flag(semantic, embedder_configured=False)
    fallback = _client({
        "rows": 1, "data": [{"a": 1}],
        "embedding": {
            "mode": "lexical-fallback", "semantic": False, "model": None, "reason": "no endpoint",
        },
    }).query(sql)
    check_embedding_flag(fallback, embedder_configured=False)
