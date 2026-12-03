"""Ingest (queued + task polling, idempotency, durability) and object CRUD (#6894)."""
from __future__ import annotations

import pytest
from functional_support import (
    PURPOSE,
    RecordingTransport,
    check_replay,
    rows,
    wait_for,
    wait_rows,
)

import relata


@pytest.mark.scenario("ingest.queued_task")
def test_queued_ingest_task_polling_then_query(
    client: relata.RelataClient, type_name: str
) -> None:
    objs = [
        {"_type": type_name, "_pk": f"r{i}", "name": f"row {i}", "qty": i} for i in range(3)
    ]
    ack = client.ingest_document(objs, purpose=PURPOSE)
    assert ack.task_id, ack
    task = wait_for(
        lambda: client.ingest_document_status(ack.task_id),
        lambda t: t.status not in ("pending", "queued"),
    )
    assert task.task_id == ack.task_id
    assert task.status == "complete", task
    assert task.rows_written == 3 and task.rows_dropped == 0, task
    got = wait_rows(client, f"SELECT _pk, qty FROM {type_name} ORDER BY qty", 3)
    assert [(r["_pk"], r["qty"]) for r in got] == [("r0", 0), ("r1", 1), ("r2", 2)]


@pytest.mark.scenario("ingest.idempotent_retry")
def test_idempotency_key_retry_returns_same_receipt(
    client: relata.RelataClient, ingest: relata.IngestClient, type_name: str, run_id: str
) -> None:
    key = f"fn-idem-{run_id}"
    batch = [{"_pk": "a", "qty": 3}, {"_pk": "b", "qty": 4}]
    first = ingest.bulk(type_name, batch, idempotency_key=key, durability="sync")
    assert first.get("inserted") == 2, first
    replay = ingest.bulk(type_name, batch, idempotency_key=key, durability="sync")
    check_replay(first, replay)
    # the replay wrote nothing a second time
    assert sorted(r["_pk"] for r in rows(client, f"SELECT _pk FROM {type_name}")) == ["a", "b"]


@pytest.mark.scenario("ingest.durability_sync")
def test_durability_sync_header_on_envelope_bulk(
    base_url: str, api_key: str, client: relata.RelataClient, type_name: str, run_id: str
) -> None:
    """``/v1/ingest/bulk`` (chosen here by ``idempotency_key``) carries the durability header."""
    rec = RecordingTransport()
    with relata.IngestClient(base_url, bearer_token=api_key, purpose=PURPOSE, transport=rec) as ing:
        out = ing.bulk(
            type_name, [{"_pk": "s1", "qty": 1}], idempotency_key=f"fn-dur-{run_id}",
            durability="sync",
        )
    assert out.get("inserted") == 1, out
    sent = rec.ingest_requests()
    assert sent and sent[-1].url.path == "/v1/ingest/bulk"
    assert sent[-1].headers.get("x-relata-durability") == "sync", dict(sent[-1].headers)
    # a synchronous write is readable at once, without waiting on a queue
    assert rows(client, f"SELECT _pk FROM {type_name}") == [{"_pk": "s1"}]


@pytest.mark.scenario("ingest.durability_sync")
@pytest.mark.xfail(
    strict=False,
    reason="#7179: durability='sync' is silently dropped on plain bulk ingest (no "
    "X-Relata-Durability header unless an envelope-only option is also set)",
)
def test_durability_sync_header_on_plain_bulk(
    base_url: str, api_key: str, type_name: str
) -> None:
    rec = RecordingTransport()
    with relata.IngestClient(base_url, bearer_token=api_key, purpose=PURPOSE, transport=rec) as ing:
        ing.bulk(type_name, [{"_pk": "p1", "qty": 1}], durability="sync")
    sent = rec.ingest_requests()
    assert sent, "bulk sent no ingest request"
    assert sent[-1].headers.get("x-relata-durability") == "sync", (
        f"{sent[-1].url.path} sent without X-Relata-Durability: sync"
    )


@pytest.mark.scenario("objects.crud")
def test_object_create_read_update_delete(
    objects: relata.ObjectClient, type_name: str
) -> None:
    objects.upsert(type_name, "o1", {"name": "first", "n": 1}, purpose=PURPOSE)
    got = wait_for(lambda: objects.get(type_name, "o1", purpose=PURPOSE))
    assert got is not None and got["name"] == "first", got
    objects.upsert(type_name, "o1", {"name": "second", "n": 2}, purpose=PURPOSE)
    got = wait_for(
        lambda: objects.get(type_name, "o1", purpose=PURPOSE),
        lambda o: o is not None and o.get("name") == "second",
    )
    assert got is not None and got["name"] == "second" and got["n"] == 2, got
    objects.delete(type_name, "o1", purpose=PURPOSE)
    gone = wait_for(lambda: objects.get(type_name, "o1", purpose=PURPOSE), lambda o: o is None)
    assert gone is None, gone
