"""Change feed and files (#6894)."""
from __future__ import annotations

from collections.abc import Iterator

import pytest
from functional_support import PURPOSE, wait_for

import relata
from relata.exceptions import RelataError


@pytest.mark.scenario("changefeed.cursor")
def test_change_feed_delivers_writes_after_cursor(
    objects: relata.ObjectClient, type_name: str
) -> None:
    try:
        start = objects.changes(object_type=type_name, start="latest", limit=100)
    except RelataError as exc:
        if exc.status_code in (404, 501, 503) and "chang" in str(exc).lower():
            pytest.skip(f"change feed not enabled on this server (RELATA_CHANGE_FEED_ENABLE): {exc}")
        raise
    cursor = start["nextCursor"]
    assert cursor, start
    for i in range(3):
        objects.upsert(type_name, f"o{i}", {"v": i}, purpose=PURPOSE)
    want = {"o0", "o1", "o2"}
    page = wait_for(
        lambda: objects.changes(object_type=type_name, cursor=cursor, limit=100),
        lambda p: want <= {e["id"] for e in p["events"]},
    )
    assert want <= {e["id"] for e in page["events"]}, page
    assert all(e["kind"] in ("create", "update") for e in page["events"]), page
    # small pages, followed by cursor, deliver every event once (dedupe on eventId)
    pages = list(objects.iter_change_pages(object_type=type_name, cursor=cursor, limit=2))
    ids = [e["eventId"] for p in pages for e in p["events"]]
    assert len(ids) == len(set(ids)) >= 3, ids


@pytest.fixture()
def files(client: relata.RelataClient) -> Iterator[relata.FilesClient]:
    c = relata.FilesClient.from_client(client)
    yield c
    c.close()


@pytest.mark.scenario("files.roundtrip")
def test_file_put_get_head_delete(files: relata.FilesClient, run_id: str) -> None:
    key = f"functional/{run_id}/hello.bin"
    data = bytes(range(256)) * 16
    meta = files.put(key, data)
    assert meta.key == key and meta.size == len(data), meta
    assert files.get(key).data == data
    head = files.head(key)
    assert head is not None and head.size == len(data), head
    files.delete(key)
    assert files.head(key) is None
