# Agent memory

`Memory` is a small, Mem0-style surface over the governed `/v1/memory/*` routes. Purpose is
required and non-empty: every memory write and recall is recorded with it.

```python
import os
from relata import Memory

with Memory(
    "http://localhost:9090",
    purpose="agent-notes",
    bearer_token=os.environ.get("RELATA_API_KEY"),
    session_id="chat-42",              # default session for add/search
) as mem:
    mid = mem.add("Alice prefers dark mode", confidence=0.9)
    for hit in mem.search("ui preferences", top_k=3):
        print(hit["id"], hit["content"], hit["score"])
    mem.forget(mid)
```

`Memory` is constructed directly (it has no `from_client`). `AsyncMemory` has the same methods:
`async with AsyncMemory(...) as mem: await mem.add(...)`.

> **Recall without an embedder is lexical.** Without `RELATA_EMBED_URL` on the server, recall
> ranks by token overlap, not meaning; the result's `embedding.mode` is `lexical-fallback` and the
> SDK logs a warning on the `relata` logger. See [Search](search.md#the-lexical-fallback).

## Store

| Method | What it does |
|---|---|
| `add(content, confidence=1.0, memory_class="semantic", session_id=None)` | Store one memory; returns its id. `memory_class` is `episodic`, `semantic` or `procedural` |
| `add_batch(items)` | Store many (strings or dicts with `content` and optional `confidence`, `memory_class`, `session_id`, `purpose`); returns ids in order, `""` for an item that failed validation |
| `update(memory_id, content)` | Supersede a memory; returns the new id |
| `associate(source_id, target_id, relation)` / `associate_batch(items)` | Link memories with a typed relation |
| `summarise(source_ids, summary_content=None)` | Produce a summary memory from sources |
| `review(memory_id, "approve" \| "reject", reason=None)` | Approve or reject a pending memory (memory from an `external:` origin is hidden from recall until reviewed) |

## Recall

```python
hits = mem.search(
    "ui preferences",
    top_k=5,
    min_confidence=0.5,      # CONFIDENCE
    budget_tokens=200,       # BUDGET: bound the tokens one recall can return
    recency_half_life_secs=86400,
)
detailed = mem.search_detailed("ui preferences", budget_tokens=200)
print(detailed["rows"], detailed.get("recall_cost_tokens"), detailed.get("cancelled"))

for frame in mem.recall_stream("ui preferences"):    # SSE, one memory per frame
    print(frame)
```

`search` returns ranked rows with `id`, `content`, `confidence`, `score` and `memory_class`. It
ranks by confidence, recency and relevance and also takes `session_id`, `as_of` (bi-temporal),
`stability_days` and `cancel_threshold`. `batch_search(queries)` runs several recalls at once.

## Inspect and retract

- `get(memory_id)` returns one memory or `None`.
- `episodes(session_id=None, as_of=None)` lists episodes.
- `justify(memory_id)` returns the provenance chain; `resolve(memory_id)` follows supersession to
  the current head.
- `forget(memory_id)` schedules a governed retention retract. It is not a hard delete; it returns
  the policy decision (`memory_item_id`, `policy`, `forget_at_ns`).

## Procedures

Versioned agent procedures:

```python
mem.remember_procedure("agent-1", "onboarding", "Greet, then verify identity")
mem.recall_procedure("agent-1", name="onboarding")
mem.recall_procedure("agent-1", all_versions=True, limit=10)
```

## Framework adapters

LangChain, LlamaIndex, CrewAI, AutoGen and others wrap `Memory`; see [Adapters](adapters.md).
The server reference is
[Agent memory](https://github.com/relatadb/RelataDB/blob/develop/docs/src/end-users/agent-memory.md).

## Example

[`examples/memory_quickstart.py`](../examples/memory_quickstart.py)
