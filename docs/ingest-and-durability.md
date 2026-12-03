# Ingest and durability

`POST /v1/query` is read-only. Rows are written through the governed ingest doors, which the SDK
wraps in `IngestClient`, `ObjectClient`, `Namespace.write` and `RelataClient.commit`. The
important question for each call is what its acknowledgement promises.

The server-side contract is in
[Durable writes and cross-index freshness](https://github.com/relatadb/RelataDB/blob/develop/docs/src/guides/durable-writes-and-freshness.md).
This page shows the SDK calls for it.

## Which door does what

| SDK call | Route | Acknowledgement |
|---|---|---|
| `IngestClient.bulk(type, rows)` | `POST /v1/ingest` (NDJSON) | **Queued.** Rows validated and admitted to an in-process queue; returns `task_id`. Not yet in the WAL |
| `IngestClient.bulk(type, rows, idempotency_key=...)` (or `on_conflict=`, `source_checkpoint=`, `contract=`) | `POST /v1/ingest/bulk` | Synchronous: the rows are written before the response |
| `... durability="sync"` on the `/v1/ingest/bulk` form | `X-Relata-Durability: sync` | WAL fsynced before the response |
| `IngestClient.bulk_csv`, `ingest_iter` | `POST /v1/ingest` | Queued |
| `ObjectClient.upsert(type, id, fields)` | `POST /v1/ingest` | Queued (with `on_conflict="skip"`/`"error"`: the synchronous bulk door) |
| `ObjectClient.batch_upsert(type, rows)` | `POST /v1/ingest/bulk` | Synchronous; receipt has `inserted`, `updated`, `skipped`, `errors` |
| `ObjectClient.upsert(..., expected_version=n)` or `if_absent=True` | `PUT /v1/objects/{type}/{id}` | Atomic, durable before it returns, returns the new `version` |
| `RelataClient.commit(operations)` / `ObjectClient.commit` | `POST /v1/commit` | Up to 64 operations, all or nothing, one durable record |
| `client.namespace(name).write(rows)` | `POST /v1/ingest/auto` | Schemaless: creates the type with inferred fields if missing |
| `RelataClient.ingest_document(objects)` | `POST /v1/ingest/bulk` (`queued: true`) | Queued mixed-type rows; poll `ingest_document_status` |

> **SDK note.** `durability="sync"` is only sent on the `/v1/ingest/bulk` form. A plain
> `bulk(type, rows, durability="sync")` with none of `idempotency_key`, `on_conflict`,
> `source_checkpoint`, `contract` or `media_work_claim` goes to the queued `/v1/ingest` door
> without the header. Pass an `idempotency_key` to get a synchronous, durable write.

## Queued ingest and task polling

```python
import time
from relata import IngestClient, RelataClient

with RelataClient("http://localhost:9090", bearer_token=api_key, purpose="etl") as client:
    ingest = IngestClient.from_client(client)
    receipt = ingest.bulk("Person", [{"id": "p1", "name": "Alice"}])
    if receipt.get("rows_rejected"):
        print(receipt["errors"])      # schema rejections do not raise

    task = client.ingest_document_status(receipt["task_id"])
    while task.status == "pending":
        time.sleep(0.2)
        task = client.ingest_document_status(receipt["task_id"])
    print(task.status, task.rows_written, task.rows_dropped, task.drop_reasons)
```

`ingest_document_status` reads `GET /v1/ingest/tasks/{task_id}` for any ingest task. `pending` is
the only non-terminal state; `complete`, `partial`, `failed`, `uncertain` and `incomplete` are
terminal, and only rows counted in `rows_written` are stored. `uncertain` does not mean complete.

**What the queued acknowledgement does not promise.** The rows are not in the WAL yet. A crash
after the response and before the writer reaches the batch loses it with no error. If losing a
batch matters, use the synchronous form below, or re-submit a batch whose task does not reach
`complete` (stable ids or an idempotency key keep the re-submission from duplicating rows).

## Synchronous, durable, idempotent ingest

```python
receipt = ingest.bulk(
    "Person",
    rows,
    idempotency_key="persons-2026-12-04-batch-17",
    durability="sync",
)
```

- `idempotency_key` is sent as `Idempotency-Key`. A retry with the same key and rows replays the
  recorded response without a second write; the same key with different rows is
  `409 idempotency-conflict`.
- Every `/v1/ingest/bulk` request gets an automatic key when you pass none, and the SDK reuses it
  across its own transport retries. Pass your own key to stay exactly-once across separate calls
  (for example after your process restarts).
- `durability="sync"` holds the response until the WAL is fsynced.
- `on_conflict="upsert" | "skip" | "error"` sets the conflict policy.
- `source_checkpoint={"source": ..., "position": ...}` advances a durable source checkpoint only
  after a successful synchronous write (requires `durability="sync"`); read it back with
  `IngestControlClient.checkpoint(source)`.
- `contract={"dataset": ...}` validates against a data contract; invalid rows are quarantined
  (`IngestControlClient.list_quarantine`).

## Atomic multi-object commits

```python
result = client.commit(
    [
        {"op": "update", "type": "Account", "id": "a1", "expected_version": 17, "data": {"balance": 90}},
        {"op": "update", "type": "Account", "id": "a2", "expected_version": 4, "data": {"balance": 110}},
        {"op": "create", "type": "Transfer", "id": "t-8841", "data": {"from": "a1", "to": "a2"}},
    ],
    idempotency_key="order-8841",
)
print(result["commitId"], result["operations"])
```

A failed `expected_version` raises `PreconditionFailedError` (HTTP 412) with `failed_operation`
set, and nothing is written. See
[Conditional writes and commit](https://github.com/relatadb/RelataDB/blob/develop/docs/src/guides/conditional-writes-and-commit.md).

## Waiting until a write is searchable

An acknowledgement does not mean the full-text, vector and graph indexes reflect the write yet.
A completed ingest task carries a freshness block (kept as extra model data), and
`FreshnessClient.barrier` waits on its token:

```python
from relata.freshness import FreshnessClient, freshness_headers

freshness = (task.model_extra or {}).get("freshness") or {}
token = freshness.get("token")
if token:
    FreshnessClient.from_client(client).barrier(token, indexes=["lexical", "vector"], wait_ms=2000)
```

A token that is not visible within `wait_ms` (at most 30000) raises with the server's
`freshness-not-ready` problem. To gate a single read instead, send
`freshness_headers(token, wait_ms=2000)` as the `headers=` of a client used for that read.
`FreshnessClient.status()` reads `GET /v1/freshness/status`.

## Other ingest helpers

- `IngestClient.ingest_iter(type, iterable, batch_size=500)` streams an iterator in batches. It
  returns the number of rows sent, not rows written, and discards task ids.
- `IngestClient.bulk_csv(type, csv_text)` lets the server parse CSV.
- `IngestClient.otlp_traces/otlp_logs/otlp_metrics`, `import_stix`, `ingest_cdr` accept those
  formats.
- `ObjectClient.get(type, id)`, `get_versioned`, `delete`, `delete_where` read and remove single
  objects.
- `client.register_type(name, properties=[...])` registers a type before ingest; unknown types are
  refused with 400.

## Examples

[`examples/ingest.py`](../examples/ingest.py) · [`examples/document_ingest.py`](../examples/document_ingest.py)
