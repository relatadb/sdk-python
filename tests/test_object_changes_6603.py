"""#6603: several types, long-poll and values on the change feed."""

from __future__ import annotations

import httpx
import pytest

from relata.objects import AsyncObjectClient, ObjectClient

BASE = "http://localhost:9090"


def page(cursor: str, events: list[dict[str, object]], has_more: bool) -> dict[str, object]:
    return {"feedId": "f", "events": events, "nextCursor": cursor, "hasMore": has_more, "head": 3}


def test_changes_sends_types_wait_and_values() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=page("f:3", [], False))

    client = ObjectClient(BASE, transport=httpx.MockTransport(handler))
    client.changes(
        object_type=["Doc", "Account"],
        wait_ms=20000,
        include_values=True,
        fields=["name", "status"],
    )
    assert dict(seen[0].url.params) == {
        "type": "Doc,Account",
        "wait_ms": "20000",
        "include": "values",
        "fields": "name,status",
    }


def test_changes_rejects_an_unsafe_type_in_a_list() -> None:
    client = ObjectClient(
        BASE, transport=httpx.MockTransport(lambda r: httpx.Response(200, json=page("f:1", [], False)))
    )
    with pytest.raises(ValueError):
        client.changes(object_type=["Doc", "bad name!"])


def test_follow_long_polls_when_caught_up_instead_of_sleeping(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[httpx.Request] = []
    pages = [
        page("f:1", [{"eventId": "f:1", "seq": 1}], False),
        page("f:2", [{"eventId": "f:2", "seq": 2}], False),
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=pages[len(seen) - 1])

    def no_sleep(_seconds: float) -> None:
        raise AssertionError("a long-polling follower must not sleep")

    monkeypatch.setattr("relata.objects.time.sleep", no_sleep)
    client = ObjectClient(BASE, transport=httpx.MockTransport(handler))
    follower = client.follow_changes(wait_ms=15000)
    assert next(follower)["nextCursor"] == "f:1"
    assert next(follower)["nextCursor"] == "f:2"
    follower.close()
    assert "wait_ms" not in seen[0].url.params, "the first read does not wait"
    assert seen[1].url.params["wait_ms"] == "15000"
    assert seen[1].url.params["cursor"] == "f:1"


def test_follow_paces_an_empty_long_poll_that_returns_early(monkeypatch: pytest.MonkeyPatch) -> None:
    pages = [page("f:1", [{"eventId": "f:1", "seq": 1}], False)] + [page("f:1", [], False)] * 3
    calls: list[int] = []
    slept: list[float] = []

    def handler(_req: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) > len(pages):
            raise RuntimeError("stop")
        return httpx.Response(200, json=pages[len(calls) - 1])

    monkeypatch.setattr("relata.objects.time.sleep", slept.append)
    client = ObjectClient(BASE, transport=httpx.MockTransport(handler))
    follower = client.follow_changes(wait_ms=15000, poll_interval=1.0)
    next(follower)
    with pytest.raises(Exception):
        next(follower)
    assert len(slept) == 3, "each early empty long-poll is paced, not spun"
    assert all(0 < s <= 1.0 for s in slept)


@pytest.mark.asyncio
async def test_async_follow_long_polls_when_caught_up() -> None:
    seen: list[httpx.Request] = []
    pages = [
        page("f:1", [{"eventId": "f:1", "seq": 1}], False),
        page("f:2", [{"eventId": "f:2", "seq": 2}], False),
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=pages[len(seen) - 1])

    client = AsyncObjectClient(BASE, transport=httpx.MockTransport(handler))
    follower = client.follow_changes(wait_ms=15000)
    assert (await follower.__anext__())["nextCursor"] == "f:1"
    assert (await follower.__anext__())["nextCursor"] == "f:2"
    await follower.aclose()
    assert seen[1].url.params["wait_ms"] == "15000"
