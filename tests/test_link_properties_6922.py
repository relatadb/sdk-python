"""#6922: create_link and create_links send relationship properties."""

from __future__ import annotations

from relata.client import RelataClient


def _capture(client: RelataClient) -> list[tuple[str, object]]:
    seen: list[tuple[str, object]] = []

    def post(path: str, body: object, **_: object) -> dict[str, object]:
        seen.append((path, body))
        return {"ok": True}

    client._sync.post = post  # type: ignore[method-assign]  # noqa: SLF001
    return seen


def test_create_link_sends_properties_only_when_given() -> None:
    client = RelataClient("http://example.invalid")
    seen = _capture(client)
    client.create_link("KNOWS", "p1", "Person", "p2", "Person")
    client.create_link(
        "KNOWS", "p1", "Person", "p2", "Person", properties={"since": "2024-01-10", "score": 0.9}
    )
    assert "properties" not in seen[0][1]  # type: ignore[operator]
    assert seen[1] == (
        "/v1/links",
        {
            "link_name": "KNOWS",
            "source_id": "p1",
            "source_type": "Person",
            "target_id": "p2",
            "target_type": "Person",
            "properties": {"since": "2024-01-10", "score": 0.9},
        },
    )


def test_create_links_passes_edge_properties_through() -> None:
    client = RelataClient("http://example.invalid")
    seen = _capture(client)
    edge = {
        "link_name": "KNOWS",
        "source_id": "p1",
        "source_type": "Person",
        "target_id": "p2",
        "target_type": "Person",
        "properties": {"verified": True},
    }
    client.create_links([edge])
    assert seen == [("/v1/links/batch", {"edges": [edge]})]
