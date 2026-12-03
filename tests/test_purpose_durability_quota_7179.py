"""#7179: client-correctness fixes, asserted on the request actually sent.

1. ``durability="sync"`` reaches the plain ``POST /v1/ingest`` door, not only
   ``/v1/ingest/bulk``.
2. A quota 429 raises :class:`QuotaError` (a :class:`RateLimitedError`
   subclass); a plain throttle stays :class:`RateLimitedError`.
3. PURPOSE is optional on the server: a query with no purpose is sent without
   one instead of being refused client-side.
4. ``acreate_link`` / ``acreate_links`` / ``aregister_type`` / ``agraph_*``
   exist and send the same requests as their sync counterparts.
5. The memory adapters' ``base_url=`` form forwards an API key.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from relata import AsyncIngestClient, IngestClient, RelataClient
from relata._http import AsyncHttpTransport, HttpTransport
from relata.exceptions import QuotaError, RateLimitedError

BASE = "http://localhost:9090"
_ROWS: list[dict[str, Any]] = [{"_pk": "k1", "qty": 3}]


def _recorder(seen: list[httpx.Request], payload: dict[str, Any]) -> httpx.MockTransport:
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=payload)

    return httpx.MockTransport(handler)


def _client(seen: list[httpx.Request], *, purpose: str | None = None) -> RelataClient:
    mock = _recorder(seen, {"rows": [], "query_id": "q1", "elapsed_ms": 1})
    client = RelataClient(BASE, purpose=purpose)
    client._RelataClient__sync_transport = HttpTransport(  # type: ignore[attr-defined]
        BASE, None, 30.0, transport=mock, extra_headers=None
    )
    client._RelataClient__async_transport = AsyncHttpTransport(  # type: ignore[attr-defined]
        BASE, None, 30.0, transport=mock, extra_headers=None
    )
    return client


# ---------------------------------------------------------------------------
# 1. durability="sync" on the plain ingest door
# ---------------------------------------------------------------------------


def test_plain_bulk_sends_sync_durability_header() -> None:
    seen: list[httpx.Request] = []
    client = IngestClient(BASE, purpose="analytics", transport=_recorder(seen, {"ok": True}))
    client.bulk("OrderEvent", _ROWS, durability="sync")
    assert seen[0].url.path == "/v1/ingest"
    assert seen[0].headers["x-relata-durability"] == "sync"


async def test_plain_bulk_sends_sync_durability_header_async() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"ok": True})

    client = AsyncIngestClient(BASE, purpose="analytics", transport=httpx.MockTransport(handler))
    await client.bulk("OrderEvent", _ROWS, durability="sync", detect_packs="none")
    assert seen[0].url.path == "/v1/ingest"
    assert seen[0].headers["x-relata-durability"] == "sync"
    assert seen[0].headers["x-detect-packs"] == "none"


def test_plain_bulk_without_durability_sends_no_header() -> None:
    seen: list[httpx.Request] = []
    client = IngestClient(BASE, purpose="analytics", transport=_recorder(seen, {"ok": True}))
    client.bulk("OrderEvent", _ROWS)
    assert "x-relata-durability" not in seen[0].headers


def test_envelope_bulk_still_sends_sync_durability_header() -> None:
    seen: list[httpx.Request] = []
    client = IngestClient(BASE, purpose="analytics", transport=_recorder(seen, {"ok": True}))
    client.bulk("OrderEvent", _ROWS, durability="sync", on_conflict="upsert")
    assert seen[0].url.path == "/v1/ingest/bulk"
    assert seen[0].headers["x-relata-durability"] == "sync"


# ---------------------------------------------------------------------------
# 2. 429 quota → QuotaError
# ---------------------------------------------------------------------------


def _raise_429(body: dict[str, Any]) -> Exception:
    transport = HttpTransport(
        "http://relata.invalid",
        None,
        1,
        max_retries=0,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                429, headers={"content-type": "application/problem+json"}, json=body
            )
        ),
    )
    with pytest.raises(RateLimitedError) as caught:
        transport.get("/probe")
    return caught.value


@pytest.mark.parametrize(
    "code", ["quota-exceeded", "upload-quota-exceeded", "rule-quota-exceeded", "REL_QUOTA"]
)
def test_quota_429_raises_quota_error(code: str) -> None:
    err = _raise_429({"type": "about:blank", "status": 429, "code": code, "detail": "quota"})
    assert isinstance(err, QuotaError)
    assert isinstance(err, RateLimitedError)
    assert err.code == code
    assert err.status_code == 429


def test_quota_type_url_without_code_raises_quota_error() -> None:
    err = _raise_429(
        {"type": "https://docs.relata.dev/errors/quota-exceeded", "status": 429, "detail": "q"}
    )
    assert isinstance(err, QuotaError)


def test_plain_rate_limit_stays_rate_limited_error() -> None:
    err = _raise_429({"type": "about:blank", "status": 429, "code": "rate-limited", "detail": "x"})
    assert type(err) is RateLimitedError


# ---------------------------------------------------------------------------
# 3. no client-side purpose refusal
# ---------------------------------------------------------------------------


def test_query_without_purpose_is_sent_without_one() -> None:
    seen: list[httpx.Request] = []
    _client(seen).query("SELECT 1")
    body = json.loads(seen[0].content)
    assert body == {"sql": "SELECT 1"}


def test_query_params_without_purpose_is_sent_without_one() -> None:
    seen: list[httpx.Request] = []
    _client(seen).query_params("SELECT * FROM T WHERE id = ?", [1])
    body = json.loads(seen[0].content)
    assert "purpose" not in body
    assert body["params"] == [1]


async def test_aquery_without_purpose_is_sent_without_one() -> None:
    seen: list[httpx.Request] = []
    await _client(seen).aquery("SELECT 1")
    assert "purpose" not in json.loads(seen[0].content)


def test_query_sends_client_default_and_per_call_purpose() -> None:
    seen: list[httpx.Request] = []
    client = _client(seen, purpose="audit")
    client.query("SELECT 1")
    client.query("SELECT 1", purpose="analytics")
    assert json.loads(seen[0].content)["purpose"] == "audit"
    assert json.loads(seen[1].content)["purpose"] == "analytics"


# ---------------------------------------------------------------------------
# 4. async parity
# ---------------------------------------------------------------------------


async def test_async_link_and_type_methods_match_sync_requests() -> None:
    seen: list[httpx.Request] = []
    client = _client(seen, purpose="audit")
    edge = {"link_name": "KNOWS", "source_id": "a", "source_type": "P",
            "target_id": "b", "target_type": "P"}
    client.create_link("KNOWS", "a", "P", "b", "P", properties={"w": 1})
    await client.acreate_link("KNOWS", "a", "P", "b", "P", properties={"w": 1})
    client.create_links([edge], idempotency_key="k1", durability="sync")
    await client.acreate_links([edge], idempotency_key="k1", durability="sync")
    client.register_type("Person", description="d")
    await client.aregister_type("Person", description="d")
    for sync_req, async_req in zip(seen[0::2], seen[1::2], strict=True):
        assert sync_req.method == async_req.method
        assert sync_req.url == async_req.url
        assert json.loads(sync_req.content) == json.loads(async_req.content)
    assert seen[3].url.path == "/v1/links/batch"
    assert seen[3].headers["idempotency-key"] == "k1"
    assert seen[3].headers["x-relata-durability"] == "sync"
    assert seen[5].url.path == "/v1/types"


async def test_async_graph_methods_match_sync_requests() -> None:
    seen: list[httpx.Request] = []
    client = _client(seen, purpose="audit")
    client.graph_pagerank("Person", damping=0.85)
    await client.agraph_pagerank("Person", damping=0.85)
    client.graph_dijkstra("Person", "a", "b")
    await client.agraph_dijkstra("Person", "a", "b")
    client.graph_scc("Person")
    await client.agraph_scc("Person")
    client.graph_link_predict("Person", "a", "b")
    await client.agraph_link_predict("Person", "a", "b")
    client.graph_traverse("a", direction="both", max_depth=2)
    await client.agraph_traverse("a", direction="both", max_depth=2)
    client.graph_shortest_path("a", "b", max_hops=3)
    await client.agraph_shortest_path("a", "b", max_hops=3)
    for sync_req, async_req in zip(seen[0::2], seen[1::2], strict=True):
        assert sync_req.method == async_req.method
        assert sync_req.url == async_req.url
        assert sync_req.content == async_req.content
    first = json.loads(seen[1].content)
    assert first == {"purpose": "audit", "sql": "GRAPH_PAGERANK('Person', DAMPING => 0.85)"}
    assert seen[9].url.params["direction"] == "any"
    for name in ("agraph_cycles", "agraph_community", "agraph_node_similarity",
                 "agraph_triangle_count"):
        assert callable(getattr(client, name))


# ---------------------------------------------------------------------------
# 5. memory adapters forward an API key
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module, cls_name", [
    ("relata_adapters.langchain", "RelataMemory"),
    ("relata_adapters.crewai", "RelataStorage"),
    ("relata_adapters.llamaindex", "RelataMemory"),
    ("relata_adapters.autogen", "RelataMemory"),
])
def test_memory_adapters_base_url_form_sends_api_key(
    module: str, cls_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    import relata_adapters._base as base

    captured: dict[str, Any] = {}

    class FakeMemory:
        def __init__(self, base_url: str, **kwargs: Any) -> None:
            captured["base_url"] = base_url
            captured.update(kwargs)

    monkeypatch.setattr(base, "Memory", FakeMemory)
    mod = importlib.import_module(module)
    getattr(mod, cls_name)(base_url=BASE, purpose="agent", bearer_token="rk_live_123")
    assert captured["base_url"] == BASE
    assert captured["bearer_token"] == "rk_live_123"
    assert captured["purpose"] == "agent"


# ---------------------------------------------------------------------------
# 6. GraphQL purpose travels in the x-relata-purpose header
# ---------------------------------------------------------------------------


def _graphql_client(seen: list[httpx.Request], *, purpose: str | None) -> RelataClient:
    mock = _recorder(seen, {"data": []})
    client = RelataClient(BASE, purpose=purpose)
    client._RelataClient__sync_transport = HttpTransport(  # type: ignore[attr-defined]
        BASE, None, 30.0, transport=mock, extra_headers=None
    )
    client._RelataClient__async_transport = AsyncHttpTransport(  # type: ignore[attr-defined]
        BASE, None, 30.0, transport=mock, extra_headers=None
    )
    return client


def test_graphql_sends_default_and_per_call_purpose_header() -> None:
    seen: list[httpx.Request] = []
    client = _graphql_client(seen, purpose="audit")
    client.graphql("{ Person { id } }")
    client.graphql("{ Person { id } }", purpose="fraud")
    assert seen[0].url.path == "/v1/graphql"
    assert seen[0].headers["x-relata-purpose"] == "audit"
    assert seen[1].headers["x-relata-purpose"] == "fraud"
    assert json.loads(seen[0].content) == {"query": "{ Person { id } }"}


async def test_agraphql_sends_purpose_header() -> None:
    seen: list[httpx.Request] = []
    await _graphql_client(seen, purpose="audit").agraphql("{ Person { id } }")
    assert seen[0].headers["x-relata-purpose"] == "audit"


def test_graphql_without_purpose_sends_no_header() -> None:
    seen: list[httpx.Request] = []
    _graphql_client(seen, purpose=None).graphql("{ Person { id } }")
    assert "x-relata-purpose" not in seen[0].headers
