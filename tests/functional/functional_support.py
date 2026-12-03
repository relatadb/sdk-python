"""Shared helpers for the functional suite (#6894).

The ``check_*`` functions hold the value assertions that several live tests rely on. The offline
negative controls in ``test_negative_controls.py`` feed them deliberately wrong server responses
and require an ``AssertionError``, so a check that silently accepts anything is caught.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import httpx

import relata
from relata.models import HealthResponse, QueryResult

PURPOSE = "investigation"

# Receipt members that legitimately differ between an original write and its replay.
_REPLAY_VOLATILE = frozenset(
    {"idempotent_replay", "elapsed_ms", "processing_time_ms", "request_id", "replayed"}
)


def wait_for(
    fn: Callable[[], Any], ok: Callable[[Any], bool] = bool, timeout: float = 30.0,
    every: float = 0.2,
) -> Any:  # noqa: ANN401
    """Poll ``fn`` until ``ok(result)`` or timeout; return the last result for the caller to assert."""
    deadline = time.monotonic() + timeout
    while True:
        last = fn()
        if ok(last) or time.monotonic() > deadline:
            return last
        time.sleep(every)


def rows(client: relata.RelataClient, sql: str, purpose: str = PURPOSE) -> list[dict[str, Any]]:
    return list(client.query(sql, purpose=purpose).rows)


def wait_rows(
    client: relata.RelataClient, sql: str, want: int, purpose: str = PURPOSE, timeout: float = 30.0
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = wait_for(
        lambda: rows(client, sql, purpose), lambda r: len(r) >= want, timeout
    )
    return result


class RecordingTransport(httpx.HTTPTransport):
    """A real network transport that also records every request the SDK sends.

    ``IngestClient`` accepts ``transport=`` publicly; this lets a test assert on the wire headers
    (e.g. ``X-Relata-Durability``) while the request still reaches the live server.
    """

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[httpx.Request] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return super().handle_request(request)

    def ingest_requests(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path.startswith("/v1/ingest")]


# --------------------------------------------------------------------------- value checks


def check_health(health: HealthResponse) -> None:
    assert health.status == "ok", f"node not healthy: {health!r}"
    assert health.is_healthy
    assert health.node_id, "health must name the node"
    assert health.profile, "health must name the deployment profile"


def check_replay(first: dict[str, Any], replay: dict[str, Any]) -> None:
    """An idempotent retry returns the original receipt, flagged as a replay."""
    assert replay.get("idempotent_replay") is True, f"retry was not a replay: {replay}"
    core_first = {k: v for k, v in first.items() if k not in _REPLAY_VOLATILE}
    core_replay = {k: v for k, v in replay.items() if k not in _REPLAY_VOLATILE}
    assert core_first, f"original receipt is empty: {first}"
    assert core_replay == core_first, f"replay receipt differs: {core_first} != {core_replay}"


def check_embedding_flag(result: QueryResult, *, embedder_configured: bool) -> None:
    """A HYBRID_SEARCH result says how its query side was embedded (#5726)."""
    flag = result.embedding
    assert flag is not None, "HYBRID_SEARCH result carries no `embedding` flag"
    assert flag.mode in ("semantic", "lexical-fallback", "caller-vector"), flag
    if embedder_configured:
        assert flag.mode == "semantic" and flag.semantic is True, flag
    else:
        assert flag.mode == "lexical-fallback", flag
        assert flag.semantic is False, flag
        assert flag.reason == "no endpoint", flag
