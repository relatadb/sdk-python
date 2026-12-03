# Change feed

`GET /v1/changes` is a pull-based, resumable change-data-capture feed of every committed write:
objects, ingest, SQL, links and deletes. The server keeps no per-consumer state; your consumer
stores its own cursor. `ObjectClient` wraps it with three methods.

The feed is **off by default**. Start the server with `RELATA_CHANGE_FEED_ENABLE=true`; while it is
off, reads raise the API error for `404 change-feed-disabled`. Writes made while the feed was off
are not captured. See the server guide,
[Object change feed](https://github.com/relatadb/RelataDB/blob/develop/docs/src/guides/object-change-feed.md),
for what produces events and how durability works.

## Follow the feed

`follow_changes` yields each non-empty page forever, reconnecting on transient failures:

```python
from relata import ObjectClient, RelataClient

with RelataClient("http://localhost:9090", bearer_token=api_key, purpose="sync") as client:
    objects = ObjectClient.from_client(client)
    cursor = load_cursor()                       # None on first run
    for page in objects.follow_changes(
        cursor=cursor,
        start=None if cursor else "latest",      # first run: skip history
        object_type=["Person", "Account"],
        wait_ms=20000,                           # long-poll when caught up
    ):
        for event in page["events"]:
            apply(event)                         # dedupe on event["eventId"]
        save_cursor(page["nextCursor"])          # only after the page is processed
```

- **At-least-once.** Persist `nextCursor` only after every event in the page is processed, and
  dedupe on `eventId`. After a crash, pass the saved cursor back as `cursor=`.
- **Events carry identity, not values.** Each event has `eventId`, `seq`, `kind` (`create`,
  `update`, `delete`), `type`, `id`, `version` and commit fields. Pass `include_values=True`
  (optionally `fields=[...]`) to attach each object's current row, read now and masked like an
  object read.
- **Reconnects.** Network loss, 429 and 5xx are retried from the last delivered cursor with
  exponential backoff (`reconnect_backoff` doubling to `max_backoff`, honouring `Retry-After`).
  After `max_reconnects` consecutive failures the last error is raised.
- **Polling.** When caught up, the follower sleeps `poll_interval` seconds, or with `wait_ms`
  (at most 25000) long-polls the server instead.
- Stop by closing the generator (`gen.close()`) or breaking out of the loop.

## Resync

A cursor the server can no longer serve raises the API error for `410 change-feed-resync-required`
at once, with no retry. This happens when the feed started a new history (a boot with the feed
off, a restore, an uncertain write) or the cursor fell out of retention. Re-read the current
state, then restart with `start="latest"`:

```python
from relata.exceptions import RelataError

try:
    for page in objects.follow_changes(cursor=cursor):
        ...
except RelataError as exc:
    if exc.status_code == 410:
        resnapshot()
        cursor = None   # then follow_changes(start="latest")
    else:
        raise
```

## One page at a time

- `changes(cursor=, limit=, object_type=, start=, wait_ms=, include_values=, fields=)` reads one
  page: `{"feedId", "events", "nextCursor", "hasMore", "head", ...}`.
- `iter_change_pages(...)` yields pages until `hasMore` is false, then ends; call it again to
  poll.

`AsyncObjectClient` has the same three methods.

## Related streams

`StreamingClient` consumes server-sent event streams that are not resumable by cursor:
`watch(sql, purpose=...)`, `watch_stream(type, since=...)`, `alerts()` and `graph_changes(...)`.
Use the change feed when you cannot miss a write.
