# Graph and links

Relata stores relationships as typed, bi-temporal **links** between objects. Links are written
through `/v1/links` and read by the graph doors and SQL graph operators.

## Declare an edge type

```python
client.register_edge_type("Person", "Organization", "WORKS_AT")   # POST /v1/types/edges
print(client.list_edge_types())
```

## Create links

```python
client.create_link(
    "WORKS_AT",
    source_id="p1", source_type="Person",
    target_id="org-1", target_type="Organization",
    properties={"role": "engineer", "since": 2021},
    valid_from="2021-03-01T00:00:00Z",        # default: now; valid_to omitted = still open
)
```

`properties` is a flat map: up to 64 entries, names that do not start with `_`, values a string
(up to 4096 bytes), a bool or a finite number. Anything else is `400 invalid-link-properties`.
Times are integer nanoseconds or UTC ISO-8601.

For many edges use `create_links`, which sends `POST /v1/links/batch` (up to 5000 edges):

```python
receipt = client.create_links(
    [
        {"link_name": "KNOWS", "source_id": "p1", "source_type": "Person",
         "target_id": "p2", "target_type": "Person", "weight": 0.8},
        {"link_name": "KNOWS", "source_id": "p2", "source_type": "Person",
         "target_id": "p3", "target_type": "Person"},
    ],
    idempotency_key="knows-batch-1",
    on_conflict="skip",          # or "update": replace a version whose weight/properties changed
    durability="sync",
)
```

Edge versions are keyed by `(link_name, source_id, target_id, valid_from, valid_to)`, so a retry
after a timeout or crash cannot duplicate an edge; existing versions are counted under
`already_present`.

## Read and end links

```python
page = client.list_links(link_name="KNOWS", source_id="p1", limit=100)
for link in page["links"]:
    print(link["link_name"], link["source_id"], link["target_id"], link.get("properties"))
next_page = client.list_links(link_name="KNOWS", source_id="p1", cursor=page.get("next_cursor"))

# What did the graph look like at a valid time / system time?
client.list_links(source_id="p1", as_of="2022-01-01T00:00:00Z")
client.list_links(source_id="p1", as_of_system="2022-01-01T00:00:00Z")

# Close the link now, keeping history; or record it as ended at a valid time.
client.delete_link("WORKS_AT", "p1", "org-1")
client.delete_link("WORKS_AT", "p1", "org-1", valid_to="2024-06-30T00:00:00Z")
```

`delete_link` closes every matching current edge and returns `deleted` (zero on a repeat). It is
never retried automatically; a `503` with `retryable: false` means the outcome needs
reconciliation. `alist_links` and `adelete_link` are the async forms. `create_link` and
`create_links` have no async form today.

## Traverse

```python
client.graph_traverse("p1", direction="out", max_depth=2, limit=100)
client.graph_shortest_path("p1", "p9", max_hops=4)
client.graph_traverse("p1", max_depth=2, as_of="2022-01-01T00:00:00Z")
```

`direction` is `"outbound"`, `"inbound"` or `"any"` (the SDK maps `"out"`, `"in"`, `"both"`).
Both calls accept `as_of` and `as_of_system`.

In SQL and Cypher:

```python
client.query("SELECT * FROM PATHS_BETWEEN('p1', 'org-1', max_hops => 4)")
client.query("MATCH (a:Person {id: 'p1'})-[:KNOWS]->(b:Person) RETURN b")
```

## Graph algorithms

Each runs as a governed SQL operator over one object type:

| Method | Operator |
|---|---|
| `graph_pagerank(type, damping=, max_iter=)` | PageRank centrality |
| `graph_community(type)` | Community detection |
| `graph_scc(type)` | Strongly connected components |
| `graph_cycles(type)` | Cycle detection |
| `graph_triangle_count(type)` | Triangle count |
| `graph_node_similarity(type, node)` | Node similarity |
| `graph_link_predict(type, from_id, to_id)` | Link prediction |
| `graph_dijkstra(type, from_id, to_id)` | Weighted shortest path |

## Watching graph changes

`StreamingClient.from_client(client).graph_changes(type="Person")` consumes the
`GET /v1/graph/changes` server-sent event stream. For a resumable, cursor-based feed of every
write, including links, use the [change feed](change-feed.md).

## Examples

[`examples/graph_traversal.py`](../examples/graph_traversal.py) ·
[`examples/analytics.py`](../examples/analytics.py)
