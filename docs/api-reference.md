# API reference

## Generated method reference

Every public method of every client, with its parameters and docstring, is in the generated
[SDK method reference](https://github.com/relatadb/RelataDB/blob/develop/docs/src/reference/sdk-methods.md).
It is built from this source by `scripts/gen_sdk_reference.py` in the RelataDB monorepo, which
lists the Python, TypeScript and Go spelling of each method side by side, and the monorepo's docs
check fails when it is out of date. Which capability each SDK covers is tracked in
[`sdks/COVERAGE.md`](https://github.com/relatadb/RelataDB/blob/develop/sdks/COVERAGE.md).

The docstrings are also available in your editor and with `help()`, for example
`help(relata.RelataClient.query)`.

## `RelataClient`

```python
RelataClient(
    base_url: str,
    *,
    bearer_token: str | None = None,        # API key, sent as Authorization: Bearer
    purpose: str | None = None,             # default purpose for queries
    timeout: float = 30.0,
    tenant: str | None = None,              # 3.0: omit, or "default"
    acting_as: str | None = None,           # X-Acting-As
    delegated_by: str | None = None,        # X-Delegated-By
    headers: dict[str, str] | None = None,  # extra headers on every request
    max_retries: int = 0,                   # see errors-and-retries.md
    retry_backoff_secs: float = 0.5,
    compress: bool = False,                 # HTTP compression, off by default
    admin_base_url: str | None = None,      # admin listener, for BackupClient
    max_response_bytes: int = ...,          # about 64 MiB
    pause_retry_budget_secs: float = 30.0,  # maintenance-pause resends per call
)
```

Use it as a context manager (`with` or `async with`), or call `close()` / `aclose()`.

| Area | Methods (async twins carry an `a` prefix where they exist) |
|---|---|
| Query | `query`, `query_params`, `query_arrow`, `select` (builder), `graphql`, `namespace` |
| Search | `search`, `multi_search`, `similar_image` |
| Writes | `commit`, `ingest_document`, `ingest_document_status`, `submit_alert` |
| Schema | `list_types`, `type_detail`, `type_lifecycle`, `query_schema`, `register_type`, `deregister_type`, `schema_alter`, `list_edge_types`, `register_edge_type`, `list_type_detect_configs`, `set_type_detect_config`, `create_schema_branch`, `delete_schema_branch`, `ontology_migrate`, `enrichment_rules` |
| Links and graph | `create_link`, `create_links`, `list_links`, `delete_link`, `graph_traverse`, `graph_shortest_path`, `graph_dijkstra`, `graph_pagerank`, `graph_community`, `graph_scc`, `graph_cycles`, `graph_triangle_count`, `graph_node_similarity`, `graph_link_predict` |
| Identity | `resolve_identity`, `detect_identities`, `identity_cluster`, `same_identity`, `fuse_identities`, `split_identities`, `erase_subject` |
| Domain operators | `convoy_detect`, `dns_tunnel_detect`, `geofence` |
| Sessions and export | `session_diff`, `session_commit`, `session_discard`, `export_data` |
| Node | `health`, `ready`, `status`, `stats`, `version`, `observe_stream` |

## Typed clients

Build them with `Client.from_client(client)` to reuse the parent's URL, key and headers, or
construct them directly. An `Async*` twin exists where marked.

| Module | Class | Async | Surface |
|---|---|---|---|
| `relata.ingest` | `IngestClient` | yes | Bulk NDJSON/CSV ingest, OTLP, STIX, CDR, `ingest_iter` |
| `relata.objects` | `ObjectClient` | yes | Upsert, conditional writes, `get`, `delete`, `commit`, change feed |
| `relata.ingest_control` | `IngestControlClient` | yes | Source checkpoints, data contracts, quarantine |
| `relata.freshness` | `FreshnessClient` | yes | Freshness status and barriers |
| `relata.search` | `SearchClient` | yes | The typed retrieval door behind `namespace().query()` |
| `relata.vectors` | `VectorClient` | yes | `hybrid_search`, `similar_to`, `knn_search`, `embed`, `embed_batch` |
| `relata.rag` | `RagClient` | yes | Typed `/v1/rag/query` |
| `relata.streaming` | `StreamingClient` | yes | Row streams, Arrow IPC, SSE consumers (`watch`, `alerts`, `graph_changes`) |
| `relata.memory` | `Memory` | yes (`AsyncMemory`) | Agent memory (constructed directly) |
| `relata.files` | `FilesClient` | yes | Governed files, resumable uploads, media content |
| `relata.media_work` | `MediaWorkClient` | yes | OpenETL media work items |
| `relata.tokens` | `TokenClient` | yes | Self-service key list, audit, rotate, revoke |
| `relata.audit` | `AuditClient` | yes | Audit count and log |
| `relata.governance` | `GovernanceClient` | yes | Rules, retention holds, alerts, DSAR, erasure |
| `relata.identity` | `IdentityClient` | yes | Identity labels, lookup tables |
| `relata.resolution` | `ResolutionClient` | yes | `/v1/resolution` |
| `relata.investigation` | `InvestigationClient` | yes | Alert evidence, timeline, pivot |
| `relata.evidence` | `EvidenceClient` | yes | Evidence records |
| `relata.assertions` | `AssertionsClient` | yes | `/v1/assertions` |
| `relata.extraction` | `ExtractionClient` | yes | Ontology suggestions, entity existence |
| `relata.ontology_definitions` | `OntologyDefinitionsClient` | yes | `/v1/ontology/definitions` |
| `relata.mcp` | `McpClient` | yes | Typed MCP tool wrappers and `call_tool` |
| `relata.a2a` | `A2AClient` | yes | A2A tasks and agent card |
| `relata.system` | `SystemClient` | yes | Jobs and notification rules |
| `relata.app_primitives` | `AppPrimitivesClient` | no | Sequences and the durable job queue |
| `relata.backup` | `BackupClient` | yes | Backup and restore (admin listener) |
| `relata.embedding_migration` | `EmbeddingMigrationClient` | no | Embedding-model migration (admin listener) |
| `relata.tenants` | `TenantAdminClient` | yes | The caller's own tenant record (`me`) |
| `relata.feed_broker` | `FeedBrokerClient` | yes | A separately deployed feed broker, at its own URL |
| `relata.coref` | `CorefResolver` | yes | Session-scoped anaphora resolution over `Memory` |

## Response models

Defined in `relata.models` (Pydantic v2):

| Model | Fields |
|---|---|
| `QueryResult` | `rows`, `row_count`, `query_id`, `processing_time_ms`, `embedding`; iterable, `len()`, falsy when empty |
| `SearchResponse` | `hits`, `total`, `estimated_total_hits`, `facets`, `facet_stats`, `processing_time_ms` |
| `SearchHit` | `id`, `object_type`, `fields`, `score`, `highlights`, `highlight_spans`, `snippet`, `definition` |
| `HealthResponse` | `status`, `profile`, `node_id`, `is_healthy` (property) |
| `ReadyReport` | `is_ready`, `status`, `reason`, `detail` |
| `IngestDocumentResponse` | `task_id`, `rows_queued`, `rows_rejected`, `errors`, `queue_depth` |
| `IngestDocumentTaskStatus` | `task_id`, `status`, `rows_total`, `rows_written`, `rows_dropped`, `drop_reasons`, `outcome_uncertain`, `code`, `derived_error`, `retryable` |
| `EmbeddingFlag` | `mode`, `semantic`, `model`, `reason` |

Exceptions are listed in [Errors and retries](errors-and-retries.md).
