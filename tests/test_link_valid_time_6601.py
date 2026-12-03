"""#6601: create_link and delete_link send the relationship's valid time."""

from __future__ import annotations

from relata.client import RelataClient


def test_create_and_delete_link_send_valid_time_only_when_given() -> None:
    client = RelataClient("http://example.invalid")
    seen: list[tuple[str, str, object]] = []

    def post(path: str, body: object, **_: object) -> dict[str, object]:
        seen.append(("POST", path, body))
        return {"ok": True}

    def delete(path: str, body: object, **_: object) -> dict[str, object]:
        seen.append(("DELETE", path, body))
        return {"ok": True}

    client._sync.post = post  # type: ignore[method-assign]  # noqa: SLF001
    client._sync.delete = delete  # type: ignore[method-assign]  # noqa: SLF001
    client.create_link(
        "KNOWS", "p1", "Person", "p2", "Person", valid_from="2024-01-10T00:00:00Z", valid_to=5
    )
    client.delete_link("KNOWS", "p1", "p2")
    client.delete_link("KNOWS", "p1", "p2", valid_to="2025-03-01")
    assert seen[0][2]["valid_from"] == "2024-01-10T00:00:00Z"  # type: ignore[index]
    assert seen[0][2]["valid_to"] == 5  # type: ignore[index]
    assert seen[1] == (
        "DELETE",
        "/v1/links",
        {"link_name": "KNOWS", "source_id": "p1", "target_id": "p2"},
    )
    assert seen[2][2] == {
        "link_name": "KNOWS",
        "source_id": "p1",
        "target_id": "p2",
        "valid_to": "2025-03-01",
    }


def test_create_links_sends_on_conflict_only_when_given() -> None:
    """ADR-0321: on_conflict is a request-level field."""
    client = RelataClient("http://example.invalid")
    seen: list[object] = []

    def post(path: str, body: object, **_: object) -> dict[str, object]:
        seen.append(body)
        return {"ok": True}

    client._sync.post = post  # type: ignore[method-assign]  # noqa: SLF001
    edge = {"link_name": "KNOWS", "source_id": "p1", "source_type": "Person",
            "target_id": "p2", "target_type": "Person"}
    client.create_links([edge])
    client.create_links([edge], on_conflict="update")
    assert seen == [{"edges": [edge]}, {"edges": [edge], "on_conflict": "update"}]
