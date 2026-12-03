# Relata Python SDK

Python SDK for [Relata DB](https://relatadb.dev), the governed temporal data engine.

- **Package:** `relata-sdk` on PyPI · Python 3.11+ · depends on `httpx` and `pydantic`
- **Repo:** [github.com/relatadb/sdk-python](https://github.com/relatadb/sdk-python), mirrored from
  [`sdks/python`](https://github.com/relatadb/RelataDB/tree/develop/sdks/python) in the RelataDB
  monorepo. Open pull requests and issues there.
- **By:** [ZySec AI](https://zysec.ai) · hello@zysec.ai

**Server compatibility.** SDK 3.0.x calls the `/v1` routes of a Relata DB 3.0.x server. Keep the
SDK and the server on the same major.minor version; older SDKs call unversioned routes and get
404 from a 3.0 server. See
[version pairing](https://github.com/relatadb/RelataDB/blob/develop/sdks/README-v3-migration.md#server-and-sdk-version-pairing).

## Quick start (5 minutes)

### 1. Start a server and create an API key

Follow [Get started](https://github.com/relatadb/RelataDB/blob/develop/docs/src/getting-started/get-started.md)
to run `relata serve`. Then create an API key with the admin token and export it:

```bash
RELATA_ADMIN_TOKEN_FILE=$PWD/admin.token relata token create --description python-sdk
export RELATA_API_KEY=<the secret it printed; it is shown once>
```

On your own machine you can skip keys with the loopback-only open mode
(`RELATA_AUTH_MODE=none RELATA_OPEN_DEV_ALLOWED=true relata serve`).

Relata DB 3.0 is single-tenant, so you do not pass a tenant.

### 2. Install

```bash
pip install relata-sdk
# or
uv add relata-sdk
```

### 3. Connect, ingest, query

```python
import os
import time

from relata import IngestClient, RelataClient

# The SDK reads no environment variables: pass the key yourself.
# RELATA_API_KEY is the name the relata CLI uses; None works in open mode.
api_key = os.environ.get("RELATA_API_KEY")

with RelataClient("http://localhost:9090", bearer_token=api_key, purpose="analytics") as client:
    print(client.health().status)  # "ok"

    # Writes go through the governed ingest door: /v1/query is read-only.
    ingest = IngestClient.from_client(client)
    receipt = ingest.bulk("Person", [
        {"id": "p1", "name": "Alice", "email": "alice@example.com"},
        {"id": "p2", "name": "Bob", "email": "bob@example.com"},
    ])

    # The default ingest is queued: wait for the background writer.
    task = client.ingest_document_status(receipt["task_id"])
    while task.status == "pending":
        time.sleep(0.2)
        task = client.ingest_document_status(receipt["task_id"])
    print(task.status, task.rows_written)  # complete 2

    result = client.query("SELECT * FROM Person WHERE name = 'Alice'")
    for row in result:
        print(row)

    hits = client.search("alice", "Person", limit=5)
    for hit in hits.hits:
        print(hit.id, hit.score)
```

Every query needs a purpose: set a default on the client (as above) or pass `purpose=` per call.
Without one the SDK raises `PurposeError` before sending the request.

> **Semantic search needs an embedder.** Without `RELATA_EMBED_URL` on the server, vector
> similarity, hybrid search and memory recall rank by token overlap, and results carry
> `embedding.mode=lexical-fallback`. The SDK logs a warning on the `relata` logger when it sees
> one. See [Search](docs/search.md).

The monorepo's [Python quickstart](https://github.com/relatadb/RelataDB/blob/develop/docs/src/getting-started/python-quickstart.md)
walks the same path with memory, Cypher and the Jupyter magic.

## Guides

| Guide | Covers |
|---|---|
| [Auth and tokens](docs/auth-and-tokens.md) | API keys, `bearer_token`, self-service token rotation, the admin listener |
| [Ingest and durability](docs/ingest-and-durability.md) | Queued vs synchronous ingest, idempotency keys, task polling, freshness barriers, atomic commits |
| [Querying](docs/querying.md) | SQL, `PURPOSE`, `AS OF`, parameters, the query builder, Cypher, GraphQL, streaming, Arrow |
| [Search](docs/search.md) | Full-text search, `namespace().query()`, hybrid search, `SIMILAR TO`, the lexical fallback |
| [Graph and links](docs/graph-and-links.md) | Typed links, link history, traversal, shortest path, graph algorithms |
| [Agent memory](docs/agent-memory.md) | `Memory` / `AsyncMemory`: add, recall, forget, procedures |
| [Change feed](docs/change-feed.md) | `ObjectClient.changes` / `follow_changes` over `GET /v1/changes` |
| [Files](docs/files.md) | `FilesClient`: buffered and resumable uploads, downloads, listing |
| [Errors and retries](docs/errors-and-retries.md) | Exception classes, problem+json fields, what the SDK retries |
| [Adapters](docs/adapters.md) | LangChain, LlamaIndex, CrewAI, AutoGen, AG2, Pydantic-AI, smolagents, LangGraph |
| [API reference](docs/api-reference.md) | Every typed client and where the generated method reference lives |

Runnable scripts live in [`examples/`](examples/).

## Async

The core `RelataClient` methods have `a`-prefixed async twins on the same object (`aquery`,
`asearch`, `ahealth`, `acommit`, `alist_links`, ...), and most typed clients have an `Async*`
counterpart (`AsyncIngestClient`, `AsyncObjectClient`, `AsyncFilesClient`, `AsyncMemory`, ...).
Some `RelataClient` helpers are sync-only today, among them `create_link`, `create_links`,
`graph_traverse`, `graph_shortest_path`, the `graph_*` algorithms and `register_type`.

```python
import asyncio
from relata import RelataClient

async def main() -> None:
    async with RelataClient("http://localhost:9090", purpose="analytics") as client:
        result = await client.aquery("SELECT * FROM Person LIMIT 5")
        print(len(result))

asyncio.run(main())
```

## License

Apache-2.0. See [`LICENSE`](LICENSE).
