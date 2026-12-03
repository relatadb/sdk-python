"""SQL with PURPOSE / AS OF, search, graph links, agent memory (#6894)."""
from __future__ import annotations

import os
import time
from collections.abc import Iterator

import pytest
from functional_support import PURPOSE, check_embedding_flag, rows, wait_for, wait_rows

import relata


@pytest.fixture()
def seeded(ingest: relata.IngestClient, client: relata.RelataClient, type_name: str) -> str:
    """Three rows written synchronously (``/v1/ingest/bulk`` with ``on_conflict``)."""
    ingest.bulk(
        type_name,
        [
            {"_pk": "d1", "name": "Amy", "content": "graviton quasar nebula collapse observed"},
            {"_pk": "d2", "name": "Zed", "content": "graviton pulsar accretion disk spin rate"},
            {"_pk": "d3", "name": "Bob", "content": "the chef simmered a rich tomato sauce"},
        ],
        on_conflict="upsert",
        durability="sync",
    )
    wait_rows(client, f"SELECT _pk FROM {type_name}", 3)
    return type_name


@pytest.mark.scenario("sql.purpose")
def test_query_with_purpose(client: relata.RelataClient, seeded: str) -> None:
    by_param = client.query(f"SELECT name FROM {seeded} WHERE _pk = 'd1'", purpose=PURPOSE)
    assert by_param.rows == [{"name": "Amy"}], by_param.rows
    by_clause = client.query(
        f"PURPOSE '{PURPOSE}' SELECT name FROM {seeded} WHERE _pk = 'd3'", purpose=PURPOSE
    )
    assert by_clause.rows == [{"name": "Bob"}], by_clause.rows
    bound = client.query_params(f"SELECT name FROM {seeded} WHERE _pk = $1", ["d2"])
    assert bound.rows == [{"name": "Zed"}] and bound.row_count == 1, bound.rows


@pytest.mark.scenario("sql.as_of")
def test_as_of_reads_the_past_version(
    client: relata.RelataClient, objects: relata.ObjectClient, type_name: str
) -> None:
    objects.upsert(type_name, "f1", {"v": "one"}, purpose=PURPOSE)
    wait_rows(client, f"SELECT v FROM {type_name}", 1)
    time.sleep(1.2)
    between = time.time_ns()
    time.sleep(1.2)
    objects.upsert(type_name, "f1", {"v": "two"}, purpose=PURPOSE)
    now = wait_for(
        lambda: rows(client, f"SELECT v FROM {type_name}"), lambda r: [x["v"] for x in r] == ["two"]
    )
    assert [r["v"] for r in now] == ["two"], now
    past = client.query(f"SELECT v FROM {type_name} AS OF '{between}'", purpose=PURPOSE)
    assert [r["v"] for r in past.rows] == ["one"], past.rows
    assert client.query(f"SELECT v FROM {type_name} AS OF '100'", purpose=PURPOSE).rows == []


@pytest.mark.scenario("search.bm25")
def test_bm25_search_finds_the_matching_row(client: relata.RelataClient, seeded: str) -> None:
    res = wait_for(lambda: client.search("tomato", seeded, limit=5), lambda r: bool(r.hits))
    assert res.hits, "BM25 search found nothing"
    assert res.hits[0].id == "d3", res.hits


@pytest.mark.scenario("search.hybrid_embedding_flag")
def test_hybrid_search_reports_embedding_mode(client: relata.RelataClient, seeded: str) -> None:
    """With no embedder configured the result says it is a lexical fallback (#5726)."""
    result = wait_for(
        lambda: client.query(
            f"HYBRID_SEARCH FROM {seeded} QUERY 'graviton quasar nebula' LIMIT 10", purpose=PURPOSE
        ),
        lambda r: bool(r.rows),
    )
    assert result.rows, "HYBRID_SEARCH returned no rows for a term every BM25 hit shares"
    check_embedding_flag(
        result, embedder_configured=os.environ.get("RELATA_FUNCTIONAL_EMBEDDER") == "1"
    )


@pytest.mark.scenario("graph.links")
def test_create_link_then_paths_between(client: relata.RelataClient, type_name: str) -> None:
    a, b, c = (f"{n}-{type_name}" for n in ("pa", "pb", "pc"))
    created = client.create_link("knows", a, type_name, b, type_name)
    assert created.get("status") == "created", created
    client.create_link("knows", b, type_name, c, type_name)
    paths = wait_for(
        lambda: client.query(f"PATHS_BETWEEN('{a}', '{c}', MAX_HOPS => 5)", purpose=PURPOSE).rows,
        lambda r: len(r) >= 3,
        timeout=20.0,
    )
    assert [r["node_id"] for r in paths[:3]] == [a, b, c], paths
    listed = client.list_links(link_name="knows", source_id=a)
    assert any(link.get("target_id") == b for link in listed["links"]), listed


@pytest.mark.scenario("pagination.cursor")
def test_list_links_pages_with_cursor(client: relata.RelataClient, type_name: str) -> None:
    hub = f"hub-{type_name}"
    targets = {f"t{i}-{type_name}" for i in range(3)}
    for t in sorted(targets):
        client.create_link("follows", hub, type_name, t, type_name)
    seen: list[str] = []
    cursor: str | None = None
    for _ in range(10):
        page = client.list_links(link_name="follows", source_id=hub, limit=1, cursor=cursor)
        links = page["links"]
        assert isinstance(links, list) and len(links) <= 1, page
        seen.extend(str(link["target_id"]) for link in links)
        cursor = page.get("next_cursor")  # type: ignore[assignment]
        if not cursor:
            break
    assert sorted(seen) == sorted(targets), seen
    assert len(seen) == len(set(seen)), f"a cursor page repeated a link: {seen}"


@pytest.fixture()
def memory(base_url: str, api_key: str, run_id: str) -> Iterator[relata.Memory]:
    m = relata.Memory(base_url, purpose=PURPOSE, bearer_token=api_key, session_id=f"fn-{run_id}")
    yield m
    m.close()


@pytest.mark.scenario("memory.remember_recall")
def test_agent_memory_remember_and_recall(memory: relata.Memory, run_id: str) -> None:
    marker = f"zephyrine{run_id}"
    mid = memory.add(f"The {marker} launch window opens on Tuesday", memory_class="episodic")
    assert mid, "remember returned no id"
    stored = memory.get(mid)
    assert stored is not None and marker in str(stored.get("content")), stored
    hits = wait_for(
        lambda: memory.search(marker, top_k=5), lambda r: any(h.get("id") == mid for h in r)
    )
    hit = next((h for h in hits if h.get("id") == mid), None)
    assert hit is not None, f"recall did not return the remembered item: {hits}"
    assert marker in str(hit.get("content")), hit
