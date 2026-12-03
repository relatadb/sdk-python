# Agent-framework adapters

The `relata_adapters` package maps the memory or tool interface of common agent frameworks onto
Relata, so governance (purpose, ACL, audit) stays on. Apart from LangGraph, the adapters do not
import their framework, so they load whether or not it is installed.

| Framework | Import | Shape | Built from |
|---|---|---|---|
| LangChain | `relata_adapters.langchain.RelataMemory` | `BaseMemory` | `Memory` or `base_url` + `purpose` |
| LlamaIndex | `relata_adapters.llamaindex.RelataMemory` | `BaseMemory` | `Memory` or `base_url` + `purpose` |
| CrewAI | `relata_adapters.crewai.RelataStorage` | `Storage` | `Memory` or `base_url` + `purpose` |
| AutoGen v0.2 | `relata_adapters.autogen.RelataMemory` | `Memory` (async) | `Memory` or `base_url` + `purpose` |
| AG2 (v0.4+) | `relata_adapters.ag2.RelataAG2Memory` | `MemoryProtocol` | `RelataClient` |
| Pydantic-AI | `relata_adapters.pydantic_ai.RelataMemoryBackend` | memory backend | `RelataClient` |
| smolagents | `relata_adapters.smolagents.RelataTool` | tool callable | `RelataClient` |
| LangGraph | `relata_langgraph.RelataCheckpointer` / `AsyncRelataCheckpointer` | `BaseCheckpointSaver` | `endpoint` + `token` |

## Memory-backed adapters

The LangChain, LlamaIndex, CrewAI and AutoGen adapters accept either a ready `Memory` or
`base_url=` and `purpose=`. The `base_url` form sends no API key, so it only works against an
open-mode server. With keys, build the `Memory` yourself:

```python
import os
from relata import Memory
from relata_adapters.langchain import RelataMemory

mem = Memory(
    "http://localhost:9090",
    purpose="agent",
    bearer_token=os.environ["RELATA_API_KEY"],
)
lc_memory = RelataMemory(mem, session_id="chat-42", memory_key="history", top_k=5)
# chain = ConversationChain(llm=..., memory=lc_memory)
```

They use the semantic-memory model (store, then recall by relevance), the same as
[Agent memory](agent-memory.md).

## Client-backed adapters

AG2, Pydantic-AI and smolagents take a `RelataClient`, so they inherit its key and purpose:

```python
from relata import RelataClient
from relata_adapters.smolagents import RelataTool

client = RelataClient("http://localhost:9090", bearer_token=api_key, purpose="agent")
tool = RelataTool(client, tool_name="query_knowledge")
```

`RelataAG2Memory(client, session_id=...)` and `RelataMemoryBackend(client, session_id=...)` follow
the same pattern.

## Picking an adapter at runtime

```python
from relata_adapters.registry import get_memory_adapter, list_available_adapters

print(list_available_adapters())     # {"langchain": True, "llama_index": False, ...}
Adapter = get_memory_adapter()       # first installed framework's class, or None
```

## LangGraph checkpointer

LangGraph checks `isinstance(checkpointer, BaseCheckpointSaver)`, so `relata_langgraph` is a real
subclass with an optional dependency:

```bash
pip install "relata-sdk[langgraph]"
```

```python
import os
from relata_langgraph import RelataCheckpointer

checkpointer = RelataCheckpointer(
    endpoint="http://localhost:9090",
    token=os.environ["RELATA_API_KEY"],     # an API key from `relata token create`
)
app = workflow.compile(checkpointer=checkpointer)
```

`AsyncRelataCheckpointer` is the async form. See the
[LangGraph checkpointer guide](https://github.com/relatadb/RelataDB/blob/develop/docs/src/guides/langgraph-checkpointer.md).
