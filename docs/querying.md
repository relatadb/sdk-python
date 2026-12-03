# Querying

`RelataClient.query(sql)` sends `POST /v1/query` and returns a `QueryResult`. The query path is
read-only: write with the [ingest doors](ingest-and-durability.md).

```python
from relata import RelataClient

with RelataClient("http://localhost:9090", bearer_token=api_key, purpose="analytics") as client:
    result = client.query("SELECT id, name FROM Person ORDER BY name LIMIT 10")
    for row in result:          # iterate rows (dicts)
        print(row["name"])
    print(len(result), result.query_id, result.processing_time_ms)
    if not result:
        print("no rows")
```

`QueryResult` fields: `rows`, `row_count` (`len(result)`), `query_id`, `processing_time_ms`, and
`embedding` on retrieval results (see [Search](search.md#the-lexical-fallback)). The SQL dialect
has its own rules (for example `SELECT *` row shapes and unsupported aggregates); see the
[SQL grammar](https://github.com/relatadb/RelataDB/blob/develop/docs/src/end-users/sql-grammar.md)
and the [query cookbook](https://github.com/relatadb/RelataDB/blob/develop/docs/src/end-users/query-cookbook.md).

## Purpose

Every query declares why it runs. The SDK sends it as the `purpose` field of the request:

```python
client = RelataClient(url, bearer_token=api_key, purpose="analytics")  # client default
client.query("SELECT COUNT(*) FROM Person", purpose="audit")            # per-call override
```

`RelataClient.query`, `query_params` and the builder raise `PurposeError` before sending when
neither a per-call nor a default purpose is set. On the server, purpose mode is `open` by default:
the purpose is recorded in the audit log and not checked against a registry. Under enforcement an
unregistered purpose is refused with `PurposeError`.

The SQL `PURPOSE '<id>'` prefix is also accepted inside the statement text, for example
`PURPOSE 'investigation:CASE-42' SELECT * FROM CallEvent`. See
[Purpose](https://github.com/relatadb/RelataDB/blob/develop/docs/src/end-users/purpose.md).

## Time travel with `AS OF`

Relata keeps every version of a row on two time axes: valid time and system time.

```python
# Valid time: what was true on 1 June 2024
client.query("SELECT * FROM Person AS OF '2024-06-01T00:00:00Z' WHERE id = 'p1'")

# System time: what the database knew on 1 June 2024
client.query("SELECT * FROM Person AS OF SYSTEM TIME '2024-06-01T00:00:00Z' WHERE id = 'p1'")
```

A query carries at most one `AS OF` clause. See
[Bi-temporal queries](https://github.com/relatadb/RelataDB/blob/develop/docs/src/end-users/bitemporal.md)
for the combinations that are supported. Link and graph reads take `as_of=` / `as_of_system=`
arguments instead (see [Graph and links](graph-and-links.md)).

## Parameters

Never format user input into SQL. `query_params` binds `$1`, `$2`, ... server-side; `?`
placeholders are rewritten to `$N` for you:

```python
client.query_params(
    "SELECT * FROM Person WHERE age = $1 AND city = $2",
    [25, "Karachi"],
)
```

## Query builder

```python
result = (
    client.select("Person")
    .where_param("nationality = ?", "IN")
    .where("age > 25")
    .as_of("2025-01-01")
    .with_provenance()
    .order_by("name ASC")
    .limit(20)
    .execute()
)
print(client.select("Person").limit(5).sql())  # inspect the SQL without running it
```

Builder methods: `select`, `from_`, `where`, `where_param`, `as_of`, `with_provenance`, `purpose`,
`limit(n, after=cursor)`, `offset`, `order_by`, `paths_between`, `lookup_identity`, `match_face`,
`raw`, `sql`, `execute`, `aexecute`. `where()` refuses dangerous tokens; use `where_param` for
values.

## Cypher, GQL and GraphQL

A statement starting with `MATCH` is detected as Cypher. `dialect="cypher"` or `dialect="gql"`
selects the language explicitly, and `matcher="vf3" | "bfs"` forces a subgraph matcher for
multi-hop patterns:

```python
client.query("MATCH (n:Person {id: 'p1'}) RETURN *")
client.query(
    "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) RETURN a, b, c",
    matcher="vf3",
)
```

`graphql()` runs a GraphQL selection through the same governed path and returns `data`; a
non-empty `errors` envelope raises `RelataError`:

```python
people = client.graphql("{ Person(where: { age: { _gt: 30 } }, limit: 10) { id name age } }")
```

## Streaming large results

`StreamingClient.query_rows` reads `POST /v1/query/stream` and yields rows as they arrive.
Exhaust the iterator before treating the result as complete: a missing completion frame,
truncation, transport failure or row-count mismatch raises `IncompleteQueryStreamError` (with
`query_id` and `rows_received`). Rows already yielded are not replayed.

```python
from relata.streaming import StreamingClient

for row in StreamingClient.from_client(client).query_rows("SELECT * FROM Event"):
    handle(row)
```

`AsyncStreamingClient.from_client(client).query_rows(sql)` is the async form.

## Arrow

`client.query_arrow(sql)` returns a `pyarrow.Table` from `POST /v1/query/arrow` (install
`pyarrow`). `StreamingClient.query_arrow_raw(sql)` yields the raw Arrow IPC bytes.

## Schema and types

`list_types()`, `type_detail(name)`, `query_schema()`, `register_type(name, properties=[...])`,
`schema_alter(...)` and `list_edge_types()` read and change the ontology. Schema-changing routes
such as `create_schema_branch`, `ontology_migrate` and `enrichment_rules` need a schema-admin key
(see [Auth and tokens](auth-and-tokens.md)).

## Jupyter

```python
%load_ext relata.ipython

%%relata --purpose analytics
SELECT * FROM Person LIMIT 10
```

Results render as a pandas DataFrame when pandas is installed.

## Examples

[`examples/basic_query.py`](../examples/basic_query.py) ·
[`examples/parameterized.py`](../examples/parameterized.py) ·
[`examples/bitemporal.py`](../examples/bitemporal.py) ·
[`examples/graphql.py`](../examples/graphql.py) ·
[`examples/streaming.py`](../examples/streaming.py)
