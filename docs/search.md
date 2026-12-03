# Search

The SDK has four search entry points. All of them run through the governed read path, so purpose,
ACL and cell masking apply as they do to a SQL query.

| Entry point | Route | Use it for |
|---|---|---|
| `client.search(query, type, ...)` | `POST /v1/search` | Full-text (BM25) search with highlights, facets and filters |
| `client.namespace(type).query(...)` / `SearchClient.query(type, ...)` | `POST /v1/query` | A typed JSON retrieval door: text, filters, `rank_by` |
| `VectorClient.hybrid_search`, `similar_to`, `knn_search` | `POST /v1/query` | BM25 + vector fusion, multi-vector similarity, pure KNN |
| `client.query("HYBRID_SEARCH FROM ...")` | `POST /v1/query` | The same operators in SQL, with the result's `embedding` flag |

See the server's [Search and retrieval](https://github.com/relatadb/RelataDB/blob/develop/docs/src/end-users/search.md)
guide for ranking, typo tolerance and index behaviour.

## The lexical fallback

Vector similarity needs an embedder. **Without `RELATA_EMBED_URL` on the server, vector
similarity, hybrid search and memory recall fall back to token overlap**, and results carry
`embedding.mode = "lexical-fallback"` (`embedding.semantic = False`). The SDK parses that flag on
`QueryResult.embedding` and on memory recall, and logs a warning on the `relata` logger:

```python
result = client.query("HYBRID_SEARCH FROM Document QUERY 'graph retrieval' LIMIT 10")
if result.embedding and not result.embedding.semantic:
    print("lexical fallback:", result.embedding.mode, result.embedding.reason)
```

`EmbeddingFlag.mode` is `"semantic"`, `"lexical-fallback"` or `"caller-vector"`. Set
`RELATA_QUERY_EMBED_POLICY=strict` on the server to refuse instead of falling back. See the
[embedder sidecar guide](https://github.com/relatadb/RelataDB/blob/develop/docs/src/guides/embedder-sidecar.md).

## Full-text search

```python
hits = client.search(
    "alice",
    "Person",
    limit=5,
    highlight=True,
    filters={"city": "Pune"},      # equality filters, applied server-side
    facets=["city"],
)
print(hits.total, hits.estimated_total_hits, hits.facets)
for hit in hits.hits:
    print(hit.id, hit.score, hit.fields.get("name"), hit.highlights)
```

`SearchResponse` fields: `hits`, `total`, `estimated_total_hits`, `facets`, `facet_stats`,
`processing_time_ms`. `SearchHit` fields: `id`, `object_type`, `fields`, `score`, `highlights`,
`highlight_spans`, `snippet`, `definition`. Other options: `matching_strategy`
(`"all"`, `"last"`, `"frequency"`), `typo_tolerance`, and `metric` / `weights`, which route the
request through hybrid fusion. `client.multi_search([...])` sends several searches in one call.

## The namespace door

`client.namespace(name)` is a typed JSON door that compiles to a governed plan, with no SQL on the
client. `write()` is schemaless (`POST /v1/ingest/auto` creates the type with inferred fields).

```python
docs = client.namespace("Document")
docs.write([{"id": "d1", "title": "Knowledge graphs 101", "status": "published"}])
res = docs.query(
    text="graph retrieval",
    match_column="title",
    filters=[{"field": "status", "op": "eq", "value": "published"}],
    limit=10,
)
for row in res:
    print(row["title"])
```

`filters` take `{field, op, value}` (ops `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `like`, `ilike`,
`in`, `between`) or an equality dict. `rank_by` accepts the server's array forms, for example
`["bm25", "title", "..."]` or `["vector", "ann", "..."]`. `SearchClient.query(namespace, ...)` is
the same door with `query_vector=` / `query_vector_model=` for a caller-supplied query embedding.
`AsyncNamespace` is the async form.

## Hybrid, similarity and KNN

```python
from relata.vectors import VectorClient

vectors = VectorClient.from_client(client)

hits = vectors.hybrid_search("Document", query_text="graph retrieval", k=10)
for row in hits:
    print(row.get("title"))

similar = vectors.similar_to("Document", "d1", k=5)       # SIMILAR TO over every _emb_* slot
vec = vectors.embed("graph retrieval")["embedding"]       # POST /v1/embed
nearest = vectors.knn_search("Document", "_emb_text", vec, k=10)
```

- `hybrid_search` emits `HYBRID_SEARCH FROM <type> QUERY '<text>' LIMIT <k>`; the server embeds
  the text. It takes `query_text` (required), `k`, `rerank`, `metric` (`"cosine"`, `"l2"`,
  `"dotproduct"`) and `weights` (`[graph, bm25, vector]`). It does not accept a caller embedding,
  and it returns plain rows without the `embedding` flag: use the SQL form above to see it.
- To supply your own query vector and skip the server embedder, pass `query_vector=` (and
  optionally `query_vector_model=`) to `client.query(...)` with a `HYBRID_SEARCH` or
  `RAG_RETRIEVE` statement.
- `knn_search` orders by cosine distance over a named embedding slot.

## Examples

[`examples/hybrid_search_quickstart.py`](../examples/hybrid_search_quickstart.py) ·
[`examples/hybrid_search.py`](../examples/hybrid_search.py) ·
[`examples/multi_search.py`](../examples/multi_search.py)
