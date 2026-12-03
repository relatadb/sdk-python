# Errors and retries

Every SDK error derives from `relata.exceptions.RelataError`, so `except RelataError` catches them
all. The classes are also exported from the top-level `relata` package.

## Exception classes

| Class | Raised for |
|---|---|
| `PurposeError` | No purpose set (raised locally before sending), or HTTP 400 that rejects the purpose |
| `AuthError` | HTTP 401: missing, unknown or revoked API key |
| `ForbiddenError` | HTTP 403: authenticated but not allowed (ACL, or a tenant other than `default`) |
| `NotFoundError` | HTTP 404 (an admin-only route on the data port gets a hint to set `admin_base_url`) |
| `ConflictError` | HTTP 409, for example `idempotency-conflict` |
| `PreconditionFailedError` | HTTP 412: a conditional write or `commit` lost; has `current_version` and `failed_operation`. Nothing was written |
| `ValidationError` | HTTP 422 |
| `RateLimitedError` | HTTP 429; has `retry_after` and the `X-RateLimit-*` values `rate_limit_limit`, `rate_limit_remaining`, `rate_limit_reset` |
| `ServerError` | HTTP 5xx |
| `ConnectionError` | The server could not be reached (no `status_code`) |
| `ResponseTooLargeError` | A response body exceeded `max_response_bytes`; has `max_bytes`, `content_length` |
| `IncompleteQueryStreamError` | A streamed query ended without its verified completion; has `query_id`, `rows_received` |
| `RelataError` | Any other status, for example `410 change-feed-resync-required` |

`QuotaError` is still exported for compatibility, but the transport raises `RateLimitedError` for
HTTP 429. Catch `RateLimitedError`, or `RelataError` with `status_code == 429`.

`relata.exceptions.ConnectionError` shadows the Python builtin of the same name when imported
directly; import the module or alias it.

## Fields on every error

Relata answers errors as RFC 7807 problem+json. The SDK copies the fields onto the exception:

| Attribute | Meaning |
|---|---|
| `status_code` | HTTP status, or `None` for client-side errors |
| `code` | Machine-readable code. HTTP routes use kebab-case (`access-denied`, `parse-error`); query planner errors use `REL_*` (`REL_PARSE`, `REL_ACL`). Match the literal string |
| `retryable` | `True` when the server says the request can be retried |
| `retry_after` | Server retry guidance in seconds. It is not permission to replay a non-idempotent request |
| `request_id` | The `X-Request-ID` of the call; quote it when reporting a problem |
| `query_id` | Server query id, when there is one |
| `type_url` | Link to the error's documentation |
| `task_id`, `accepted`, `receipt_status` | On an accepted-then-uncertain write: poll the task instead of replaying |

```python
import time

from relata.exceptions import AuthError, PurposeError, RateLimitedError, RelataError

try:
    result = client.query("SELECT * FROM Person LIMIT 5")
except PurposeError:
    ...  # set purpose= on the client or the call
except AuthError:
    ...  # check the API key (relata token create)
except RateLimitedError as exc:
    time.sleep(exc.retry_after or 1)
except RelataError as exc:
    print(exc.status_code, exc.code, exc.request_id, exc)
```

The catalogue of codes is in
[Error codes](https://github.com/relatadb/RelataDB/blob/develop/docs/src/end-users/error-codes.md).

## What the SDK retries

Retries are **off by default**. `RelataClient(..., max_retries=3, retry_backoff_secs=0.5)` turns
them on with exponential backoff. Even then the SDK only resends requests that are safe to resend:

- **GET, HEAD and OPTIONS** are retried on connection errors, timeouts and HTTP 502, 503, 504.
- **POST and other non-idempotent verbs are never retried**, so a query, ingest, commit, link or
  memory write that fails is raised to you. Decide yourself whether to resend; use an idempotency
  key where the route has one.
- **`POST /v1/ingest/bulk` is the exception.** It always carries an `Idempotency-Key` (generated
  when you pass none) that is reused on every attempt, so it is retried on connection errors and
  502/504, but not on a 503 from Relata, which carries its own verdict.
- **Maintenance pauses.** A 503 whose body names `pause_reason` `rollover_begin`,
  `rollover_commit`, `backup` or `restore` with `retryable: true` was refused before any handler
  ran, so it is resent for every verb after its `Retry-After` (at most 5 s per wait), independently
  of `max_retries`, until `pause_retry_budget_secs` (default 30 per call) is spent. Set it to `0`
  to raise the 503 at once.

Every request carries an `X-Request-ID` (generated per attempt unless you set one through
`headers=`), and the server's id is stamped on the exception.

`FilesClient.upload` and `ObjectClient.follow_changes` have their own resume loops; see
[Files](files.md) and [Change feed](change-feed.md).

## Timeouts and response size

`timeout=` (seconds, default 30) applies per request. `max_response_bytes=` caps how much of any
single response the client will buffer (about 64 MiB by default); for larger results use
[streaming](querying.md#streaming-large-results).
