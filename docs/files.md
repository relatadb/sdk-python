# Files

`FilesClient` and `AsyncFilesClient` store opaque bytes under governed keys through
`/v1/files/content` and the resumable `/v1/files/uploads` session. Storing a file does not parse,
extract or index it; document and media extraction belong to OpenETL. The server contract is the
[HTTP Files API](https://github.com/relatadb/RelataDB/blob/develop/docs/src/specs/files-api.md).

```python
from relata import FilesClient, RelataClient

with RelataClient("http://localhost:9090", bearer_token=api_key, purpose="docs") as client:
    files = FilesClient.from_client(client)      # borrows the client's connection and key

    meta = files.put("reports/q3.pdf", pdf_bytes, content_type="application/pdf")
    print(meta.key, meta.size, meta.etag, meta.row_id)

    head = files.head("reports/q3.pdf")          # FileHead, or None if missing
    content = files.get("reports/q3.pdf")        # FileContent: data, etag, content_type, size
    page = files.list(prefix="reports/", limit=100)   # the server's JSON page; paginate with cursor=
    files.delete("reports/q3.pdf")
```

- `put` buffers the whole body; the server accepts uploads up to 128 MiB. Downloads are capped by
  the client's `max_response_bytes` (about 64 MiB by default); a larger body raises
  `ResponseTooLargeError`.
- An omitted `bucket` uses the default bucket. `create_folder(key)` writes a folder marker.
- `put` and `delete` are not retried automatically. After a timeout, check with `head` before
  writing again.
- The clients do not expose immutable versions, conditional writes or range requests. `delete`
  acknowledges the deletion; it does not promise physical destruction of every copy.

`FileMetadata` fields: `bucket`, `key`, `row_id`, `size`, `etag`, `content_type`, `modified_ns`,
`is_folder`, `download_url`, `media_work`.

## Resumable uploads

`upload` sends a file in chunks (8 MiB by default) with one chunk in memory:

```python
with open("scan.tiff", "rb") as fh:
    meta = files.upload("scans/scan.tiff", fh, content_type="image/tiff")
```

Each chunk is digest-checked. After a retryable failure (409, 422, 429, 5xx) the loop re-reads the
server's offset and resumes, up to `max_attempts` consecutive failures; the session is then left
in place, and passing its `upload_id=` back continues it. `verify_digest=True` (the default) sends
the whole-file SHA-256 so the server rejects corrupt content. The lower-level steps are
`start_upload`, `upload_chunk`, `upload_status`, `complete_upload` and `abort_upload`.

## Queueing media for processing

Pass `process=True` to queue an OpenETL media work item when the upload commits. `access` carries
the access attributes that derived rows inherit (`{}` declares an open file) and is refused
without `process=True`:

```python
from relata import MediaWorkClient

with open("scan.png", "rb") as fh:
    meta = files.upload("scans/scan.png", fh, content_type="image/png",
                        process=True, access={"classification": "internal"})
if meta.media_work and "work_id" in meta.media_work:
    item = MediaWorkClient.from_client(client).get(meta.media_work["work_id"])
```

`media_work` is `{work_id, state, created, status_url}` when an item was queued, or
`{queued: False, reason, ...}` when it was not (for example a content type that is not image,
audio or video). `files.media_content(row_id)` reads the stored bytes of a media row
(`GET /v1/media/{row_id}/content`).

## Cancellation

Cancelling an async call or hitting the HTTP timeout closes the client request. It does not abort
or roll back server work that was already accepted.
