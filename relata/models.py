"""
Pydantic v2 response models for the Relata HTTP API.

All fields mirror the exact JSON keys returned by the server.  Optional fields
use ``None`` as the default so that older server versions that omit a field
remain compatible.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from relata.embedding_flag import EmbeddingFlag, warn_if_lexical

# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------


class QueryResult(BaseModel):
    """Result of a ``POST /v1/query`` call.

    The server returns ``{"rows": <int count>, "columns": [...], "data": [...],
    "query_id": "...", "elapsed_ms": N}``. The SDK normalises this so callers
    always see ``rows`` as a list of dicts, regardless of the wire shape.

    Attributes:
        rows: List of result rows, each row is a ``dict`` mapping column name
            to value.  Values use Python-native types (int, float, str, bool,
            ``None``).
        query_id: Opaque server-assigned identifier for this query execution.
            Include this in bug reports or support tickets.
        elapsed_ms: Server-side execution time in milliseconds.  Does **not**
            include network round-trip time.
        row_count: Number of rows returned.  Always equals ``len(rows)``; the
            field exists as a convenience to avoid ``len()`` calls.
        columns: Column names in projection order (when the server provides them).
        provenance: Provenance records (``source``, ``method``, ``confidence``,
            ``recorded_at``, ``derived_from``) returned for ``... WITH PROVENANCE``
            statements; ``None`` when the statement did not ask for them.
    """

    rows: list[dict[str, Any]] = Field(default_factory=list)
    query_id: str = Field(default="", description="Server-assigned query execution ID")
    elapsed_ms: int = Field(
        default=0, description="Server-side execution time in ms (legacy)", ge=0
    )
    processing_time_ms: int | None = Field(
        default=None, description="Server-side processing time in ms (#1252)", ge=0
    )
    row_count: int = Field(default=0, description="Number of rows returned")
    columns: list[str] = Field(default_factory=list, description="Column names in order")
    next_cursor: str | None = Field(
        default=None, description="Opaque keyset cursor returned when another query page exists"
    )
    truncated: bool = Field(default=False, description="Whether the server truncated returned rows")
    graph_version: str | None = Field(
        default=None, description="Opaque process-local graph equality token; not a cursor"
    )
    partial: bool = Field(
        default=False, description="Whether the server returned a partial shard result"
    )
    provenance: list[dict[str, Any] | None] | None = Field(
        default=None,
        description="PROV-O records the server attaches when the statement ends WITH PROVENANCE",
    )
    embedding: EmbeddingFlag | None = Field(
        default=None,
        description="Query-embedding flag on HYBRID_SEARCH/SIMILAR/RAG_RETRIEVE results (#5726)",
    )

    @property
    def has_next_cursor_metadata(self) -> bool:
        """Whether the server sent the v3 `next_cursor` response field."""
        return "next_cursor" in self.model_fields_set

    @model_validator(mode="before")
    @classmethod
    def _normalise_wire_shape(cls, data: Any) -> Any:  # noqa: ANN401
        """The server sends ``rows`` as an int count and the actual row data
        in ``data``. Normalise so ``rows`` is always a list."""
        if isinstance(data, dict):
            if "data" in data and isinstance(data["data"], list):
                data["rows"] = data["data"]
            elif "rows" in data and isinstance(data["rows"], int):
                data["rows"] = []
            # Populate columns if the server sent them
            if "columns" not in data:
                data["columns"] = []
            # Back-fill processing_time_ms from elapsed_ms when the new field
            # is absent (older server versions) (#1252).
            if data.get("processing_time_ms") is None and data.get("elapsed_ms") is not None:
                data["processing_time_ms"] = data["elapsed_ms"]
        return data

    @model_validator(mode="after")
    def _sync_row_count(self) -> QueryResult:
        self.row_count = len(self.rows)
        warn_if_lexical(self.embedding)
        return self

    # Make QueryResult iterable so callers can do `for row in result:`.
    def __iter__(self) -> Iterator[dict[str, Any]]:  # type: ignore[override]
        return iter(self.rows)

    def __len__(self) -> int:
        return self.row_count

    def __repr__(self) -> str:
        return (
            f"QueryResult("
            f"query_id={self.query_id!r}, "
            f"row_count={self.row_count}, "
            f"elapsed_ms={self.elapsed_ms})"
        )

    def __bool__(self) -> bool:
        return self.row_count > 0


# ---------------------------------------------------------------------------
# Health / Status
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """Response from ``GET /health``.

    Attributes:
        status: ``"ok"`` when the node is healthy.
        profile: Deployment profile (``"free"`` on the open edition). ``None``
            when a network-facing node answers with the minimal body (#7222).
        node_id: Stable node identifier, or ``None`` in the minimal body.
    """

    status: str = Field(..., description="'ok' when the node is healthy")
    profile: Optional[str] = Field(
        None, description="Deployment profile (free on the open edition)"
    )
    node_id: Optional[str] = Field(None, description="Stable node identifier")

    @property
    def is_healthy(self) -> bool:
        """Return ``True`` when ``status == 'ok'``."""
        return self.status == "ok"

    def __repr__(self) -> str:
        return (
            f"HealthResponse("
            f"status={self.status!r}, "
            f"profile={self.profile!r}, "
            f"node_id={self.node_id!r})"
        )


class StatusResponse(BaseModel):
    """Response from ``GET /v1/system/status``.

    Attributes:
        profile: Deployment profile (``"free"`` on the open edition).
        role: Node role; always ``"coordinator"`` on the open edition.
        query_quota: Remaining query cost units for the current principal.
            Hard limit enforced by the server; queries that exceed this raise
            :class:`~relata.exceptions.QuotaError`.
    """

    profile: str = Field(..., description="Deployment profile")
    role: str = Field(..., description="Node role (coordinator on the open edition)")
    query_quota: int = Field(..., description="Remaining cost units for this principal", ge=0)

    def __repr__(self) -> str:
        return (
            f"StatusResponse("
            f"profile={self.profile!r}, "
            f"role={self.role!r}, "
            f"query_quota={self.query_quota})"
        )


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


class AuditCountResponse(BaseModel):
    """Response from ``GET /v1/audit/count``.

    Attributes:
        entries: Total number of audit log entries recorded.
        chain_valid: ``True`` when the hash chain covering all entries is
            intact.  A ``False`` value indicates potential tampering and should
            be escalated immediately.
    """

    entries: int = Field(..., description="Total audit log entries", ge=0)
    chain_valid: bool = Field(..., description="True when the hash chain is intact")

    @property
    def is_tampered(self) -> bool:
        """Return ``True`` when the audit chain is broken (potential tampering)."""
        return not self.chain_valid

    def __repr__(self) -> str:
        return (
            f"AuditCountResponse("
            f"entries={self.entries}, "
            f"chain_valid={self.chain_valid})"
        )


# ---------------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------------


class IngestDocumentResponse(BaseModel):
    """Receipt from queued mixed-type ``POST /v1/ingest/bulk``.

    Attributes:
        task_id: Process-local task ID used to poll persistence progress.
        rows_queued: Number of rows accepted into the in-memory queue.
        rows_rejected: Number of rows rejected before queue admission.
        errors: Per-row errors returned before queue admission.
        queue_depth: Current ingest queue depth after this submission.
    """

    model_config = ConfigDict(extra="allow")

    task_id: str = Field(..., description="Process-local background ingest task ID")
    rows_queued: int = Field(..., description="Rows accepted into the in-memory queue", ge=0)
    rows_rejected: int = Field(default=0, description="Rows rejected before queue admission", ge=0)
    errors: list[str] = Field(default_factory=list, description="Per-row admission errors")
    queue_depth: int = Field(default=0, description="Ingest queue depth after submission", ge=0)

    def __repr__(self) -> str:
        return (
            f"IngestDocumentResponse("
            f"task_id={self.task_id!r}, "
            f"rows_queued={self.rows_queued}, "
            f"rows_rejected={self.rows_rejected})"
        )


class IngestDocumentTaskStatus(BaseModel):
    """Current status returned by ``GET /v1/ingest/tasks/{task_id}``.

    Persistent local receipts survive restart; unresolved work becomes
    uncertain without reingestion. Volatile profiles remain process-local.
    Additional receipt_durability/recovered fields are preserved as metadata.
    Poll the originating node with the authenticated tenant; queue acceptance
    does not certify global index or replica completion.
    """

    model_config = ConfigDict(extra="allow")

    task_id: str = Field(..., description="Background ingest task ID")
    status: str = Field(
        ...,
        description=(
            "pending is nonterminal; complete, partial, failed, uncertain, and incomplete are "
            "terminal outcomes; uncertain does not mean complete"
        ),
    )
    rows_total: int = Field(default=0, description="Rows scheduled for persistence", ge=0)
    rows_written: int = Field(default=0, description="Rows persisted so far", ge=0)
    rows_dropped: int = Field(default=0, description="Rows dropped by the background writer", ge=0)
    drop_reasons: list[str] = Field(
        default_factory=list,
        description=(
            "Confirmed writer drop reasons, or an uncertainty diagnostic for uncertain status"
        ),
    )
    outcome_uncertain: bool | None = Field(
        default=None, description="True when the final write outcome could not be confirmed"
    )
    code: str | None = Field(
        default=None, description="Machine-readable task error code, when present"
    )
    derived_error: str | None = Field(
        default=None,
        description=(
            "Diagnostic for a recorded derived-write failure; it can appear while status is pending"
        ),
    )
    retryable: bool | None = Field(
        default=None,
        description=(
            "False when a derived-write failure is recorded or the primary outcome is uncertain; "
            "blind retry is unsafe"
        ),
    )
    write_token: dict[str, int] | None = Field(
        default=None,
        alias="_relata_write_token",
        description="Optional write watermark returned after completion",
    )


class AlertSubmitRequest(BaseModel):
    """Application alert. The server assigns tenant and stable identity."""

    matched_key: str | None = None
    idempotency_key: str = Field(..., min_length=1, max_length=256)
    purpose: str
    alert_type: str
    severity: str
    matched_type: str
    matched_row_id: str
    context: dict[str, Any]


class AlertSubmitReceipt(BaseModel):
    """Local durable acceptance; notifications are best-effort."""

    alert_id: str
    status: str
    durability: str


class EventTarget(BaseModel):
    """Tenant-scoped target reference for ``POST /v1/ingest/events``."""

    object_type: str
    key: str
    value: str


class EventAppendRequest(BaseModel):
    """One generic event for an installed schema type marked ``append_only``."""

    object_type: str
    idempotency_key: str = Field(..., min_length=1, max_length=256)
    target: EventTarget
    attributes: dict[str, Any] = Field(..., min_length=1)
    purpose: str | None = None


class EventAppendReceipt(BaseModel):
    """Receipt issued after local WAL fsync or an exact idempotent replay."""

    event_id: str
    object_type: str
    status: str
    durability: str


# ---------------------------------------------------------------------------
# Introspection — Version / Stats / ReadyReport (pairs with #86)
# ---------------------------------------------------------------------------


class VersionInfo(BaseModel):
    """Response from ``GET /version``.

    Attributes:
        version: Relata server version (e.g. ``"1.1.0"``).
        commit: Git commit hash the binary was built from.
        profile: Deployment profile (``free`` on the open edition).
        schema_version: Ontology / row-model schema version, useful for
            migration gating.
        features: Optional list of compiled-in feature flags.
    """

    version: str = Field(..., description="Relata server version")
    commit: str | None = Field(default=None, description="Git commit hash")
    profile: str | None = Field(default=None, description="Deployment profile")
    schema_version: str | None = Field(default=None, description="Ontology schema version")
    features: list[str] = Field(default_factory=list, description="Compiled-in feature flags")

    def __repr__(self) -> str:
        return (
            f"VersionInfo("
            f"version={self.version!r}, "
            f"profile={self.profile!r}, "
            f"schema_version={self.schema_version!r})"
        )


class Stats(BaseModel):
    """Response from ``GET /v1/system/stats``.

    The shape mirrors the partner storage-backend contract §9 — every field
    the server populates is exposed; fields the server does not yet emit
    (e.g. ``log_leaves`` pending #85, ``tokens`` pending #84) default to
    ``None`` so the model is forward-compatible.

    Attributes:
        records: Total content-addressed blobs (partner §2).
        states: Total live rows across all types (partner §3).
        snapshot_rows: Total rows in incrementally-refreshed MVs (partner §4).
        log_leaves: Current WAL write_seq (partner §5; pending #85).
        tokens: Current dedup-token count (partner §7; pending #84).
        raw: The full server response, in case the caller wants a field the
            typed model does not surface.
    """

    records: int | None = Field(default=None, description="Total content-addressed blobs")
    states: int | None = Field(default=None, description="Total live rows")
    snapshot_rows: int | None = Field(default=None, description="Rows in MVs")
    log_leaves: int | None = Field(default=None, description="WAL write_seq (pending #85)")
    tokens: int | None = Field(default=None, description="Dedup token count (pending #84)")
    raw: dict[str, Any] = Field(
        default_factory=dict,
        description="Full server response for fields the typed model does not surface",
    )

    @model_validator(mode="after")
    def _capture_raw(self) -> Stats:
        # Pydantic v2 does not expose the input dict after validation; we use a
        # separate constructor on the client side if the caller wants the raw
        # payload. This validator is a no-op placeholder for forward-compat.
        return self

    def __repr__(self) -> str:
        return (
            f"Stats("
            f"records={self.records}, "
            f"states={self.states}, "
            f"snapshot_rows={self.snapshot_rows}, "
            f"log_leaves={self.log_leaves}, "
            f"tokens={self.tokens})"
        )


class ReadyReport(BaseModel):
    """Response from ``GET /health/ready``.

    Attributes:
        is_ready: ``True`` when the node is ready to serve (HTTP 200).
            ``False`` when any of the 9 downstream conditions trips (HTTP 503).
            Derived from the HTTP status / ``status`` field when the server
            omits it.
        status: Server-side status string (e.g. ``"ok"``, ``"shedding"``).
        reason: Machine-friendly tag identifying which condition tripped
            (``queue_backpressure`` / ``wal_failures`` / ``audit_drops`` /
            ``dead_worker`` / ``remote_backend_unreachable`` /
            ``kms_unreachable`` / ``replication_lag`` /
            ``embedder_circuit_open`` / ``lease_renewal_failures``).
        detail: Optional human-friendly explanation.
    """

    is_ready: bool | None = Field(default=None, description="True when the node is ready to serve")
    status: str = Field(..., description="Server-side status string")
    reason: str | None = Field(default=None, description="Machine-friendly shed reason")
    detail: str | None = Field(default=None, description="Human-friendly explanation")

    @model_validator(mode="after")
    def _derive_is_ready(self) -> ReadyReport:
        # The server returns 200 with status="ok" on the happy path and 503
        # with status="shedding" on a trip. The SDK's _classify_error raises
        # ServerError on 503, so if we got here we're on 200 — but be
        # defensive: derive is_ready from the status string when the server
        # omits the field.
        if self.is_ready is None:
            self.is_ready = self.status.lower() == "ok"
        return self

    def __repr__(self) -> str:
        return (
            f"ReadyReport("
            f"is_ready={self.is_ready}, "
            f"status={self.status!r}, "
            f"reason={self.reason!r})"
        )


# ---------------------------------------------------------------------------
# Search (#670)
# ---------------------------------------------------------------------------


class SearchHit(BaseModel):
    """A single document returned by ``POST /v1/search``.

    The wire hit carries the row under ``data`` and, when highlighting was requested,
    ``snippet`` plus ``highlights`` as an array of ``{start, end, term}`` spans (#5666 shared
    fixtures). ``fields`` / ``highlight_spans`` expose them; the legacy ``fields`` /
    dict-shaped ``highlights`` wire shape is still accepted. ``object_type`` is not on the wire:
    ``RelataClient.search`` fills it from the request.
    """

    id: str = Field(..., description="Object ID")
    object_type: str = Field(default="", description="Object type name (from the request)")
    fields: dict[str, Any] = Field(default_factory=dict, description="Object fields")
    score: float = Field(..., description="BM25 relevance score")
    highlights: dict[str, str] = Field(
        default_factory=dict,
        description="Legacy field-level snippets with <em> tags (dict-shaped servers only)",
    )
    highlight_spans: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Matched spans {start, end, term} (present when highlight=True)",
    )
    snippet: str | None = Field(
        default=None, description="Highlighted snippet with <mark> tags (highlight=True)"
    )
    definition: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Ontology definition version the row was written under: "
            "{stamp, current, stale}; None when the type has no published definition (#5711)"
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _normalise_wire_shape(cls, data: Any) -> Any:  # noqa: ANN401
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if "fields" not in data and isinstance(data.get("data"), dict):
            data["fields"] = data["data"]
        if isinstance(data.get("highlights"), list):
            data["highlight_spans"] = data["highlights"]
            data["highlights"] = {}
        return data


class SearchResponse(BaseModel):
    """Response from ``POST /v1/search`` (#670)."""

    hits: list[SearchHit] = Field(default_factory=list)
    total: int = Field(default=0, description="Total matching documents")
    estimated_total_hits: int = Field(default=0, description="Full matching-set size (#967)")
    facets: dict[str, dict[str, int]] = Field(
        default_factory=dict, description="Facet counts keyed by field then value"
    )
    facet_stats: dict[str, dict[str, float]] = Field(
        default_factory=dict, description="Numeric facet stats (min/max/sum/avg) (#967)"
    )
    processing_time_ms: int = Field(default=0, description="Server-side processing time")

    @model_validator(mode="before")
    @classmethod
    def _normalise_wire_shape(cls, data: Any) -> Any:  # noqa: ANN401
        """The wire names these members ``estimatedTotalHits`` / ``facetStats`` (camelCase)."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for wire, field in (("estimatedTotalHits", "estimated_total_hits"), ("facetStats", "facet_stats")):
            if wire in data and field not in data:
                data[field] = data[wire]
        return data


# ---------------------------------------------------------------------------
# RAG (RAG epic — #4523, wraps POST /v1/rag/query per #4514/ADR-0299)
# ---------------------------------------------------------------------------


class RagHit(BaseModel):
    """A single hit from ``POST /v1/rag/query`` (#4514's ADR-0299 contract).

    Every field below is part of the frozen request/response parameter table
    in #4514 ("do not deviate without re-opening ADR-0299") — none may be
    renamed or silently dropped, and ``bm25_score``/``vector_score`` must
    never be collapsed into a single fused number client-side: they are the
    substrate SDK-side MMR / cross-channel fusion is built on and cannot be
    retrofitted once real clients exist.
    """

    bm25_score: float = Field(
        ..., description="Lexical (BM25) channel score — always present, never fused away"
    )
    vector_score: float = Field(
        ..., description="Dense (vector) channel score — always present, never fused away"
    )
    rerank_score: float | None = Field(
        default=None,
        description="Sidecar cross-encoder score — present only when rerank=True was set",
    )
    chunk_id: str = Field(..., description="Citation linkage — the DocumentChunk id")
    report_id: str = Field(
        ...,
        description=(
            "Citation linkage — the source document id. Expected to be renamed "
            "document_source_id once #4495's DocumentSource naming lands on the "
            "wire; the field carries the same value under either name."
        ),
    )
    text: str = Field(..., description="Chunk text — citation-grade, no second round-trip needed")
    section_path: list[str] = Field(
        default_factory=list, description="Document section breadcrumb, e.g. ['3', '3.2']"
    )
    page_start: int = Field(..., description="First page the chunk spans")
    page_end: int = Field(..., description="Last page the chunk spans")
    prev_chunk_id: str | None = Field(
        default=None, description="Adjacent previous chunk id (DocumentChunk pass-through)"
    )
    next_chunk_id: str | None = Field(
        default=None, description="Adjacent next chunk id (DocumentChunk pass-through)"
    )
    entity_ids: list[str] = Field(
        default_factory=list, description="Entity ids anchored to this chunk"
    )
    relevance_confidence: float | None = Field(
        default=None,
        description=(
            "Non-LLM per-hit confidence signal (#4520): "
            "w1 * channel_agreement(bm25_score, vector_score) + w2 * entity_overlap_fraction, "
            "purely arithmetic over already-retrieved scores/text — no network or LLM call. "
            "None when the server predates #4520. Distinct from the SDK's own judgement-based "
            "iteration confidence (relata.rag_loop); see ADR-0299's 'Rejected explicitly' clause."
        ),
    )


class EntityCandidate(BaseModel):
    """One candidate entity in a :class:`Clarification` (#4534).

    Mirrors #4514's ``clarification.candidates[]`` entry shape (ADR-0299) —
    an entity id the caller can resume with via ``filters``, plus enough
    display metadata (``label``/``document_count``/``top_aliases``) that a
    human-in-the-loop UI or an LLM re-prompt can present the choice without a
    second round-trip.
    """

    entity_id: str = Field(..., description="Canonical entity id — resume with this")
    label: str = Field(..., description="Human-readable display label, e.g. 'Ahmad Akhtar'")
    document_count: int = Field(default=0, description="Documents this candidate appears in", ge=0)
    top_aliases: list[str] = Field(
        default_factory=list, description="A few known aliases for this candidate, if any"
    )


class Clarification(BaseModel):
    """A ``clarification`` object from ``POST /v1/rag/query`` (#4514/#4534, ADR-0299).

    Present when a query's entity resolution landed in the ambiguous branch
    (two or more candidates within margin of each other, per
    ``relata-identity::active_learning::disambiguate``) — the server returns
    this instead of (or alongside empty) result rows so the caller can prompt
    for an explicit choice rather than getting a silent top-1 pick.
    """

    type: str = Field(default="entity_disambiguation", description="Clarification kind")
    question: str = Field(..., description="Human-readable prompt, e.g. 'Which one?'")
    candidates: list[EntityCandidate] = Field(
        default_factory=list, description="Candidates to choose from"
    )


class Refusal(BaseModel):
    """A client-side refusal from the content-safety pre-filter (#4536).

    Unlike :class:`Clarification` (populated from a real ``/v1/rag/query``
    server response), a :class:`Refusal` is constructed entirely client-side
    by :func:`~relata.rag_understanding.check_content_safety` *before* any
    ``/v1/rag/query`` or ``/v1/query`` call is made — the point of the gate is to
    avoid ever constructing that call for clearly out-of-scope content. It is
    a coarse pre-filter, not a substitute for governance already enforced
    in-scan by RelataDB's ACL/cell-masking (ADR-0299 §11).
    """

    reason: str = Field(
        default="content_safety", description="Machine-readable refusal reason code"
    )
    category: str = Field(..., description="Matched dangerous-content category label")
    message: str = Field(..., description="Human-readable explanation, safe to surface to callers")


class RagQueryResponse(BaseModel):
    """Response from ``POST /v1/rag/query`` (#4514/ADR-0299).

    ``hits`` is the only field the contract guarantees; ``total`` is a client
    convenience (always ``len(hits)``) mirroring :class:`SearchResponse`.
    ``clarification`` (#4534) is present only when the query's entity
    resolution was ambiguous — see :class:`Clarification`. Resume with the
    caller's pick via ``RagClient.resume_with_selection()``
    (:mod:`relata.rag`), which turns ``clarification.candidates[i].entity_id``
    into the ``filters: [{"field": "canonical_entity_id", "op": "in", ...}]``
    entry the follow-up call carries — no new field, ``/v1/rag/query`` stays
    stateless.

    Four more fields (``refused``/``sql_result``/``low_confidence``/
    ``low_confidence_reason``) are client-side-only additions from #4536's
    content-safety gate + structured-attribute-filter routing — the server
    never populates them; :mod:`relata.rag_understanding`'s
    ``smart_rag_query``/``asmart_rag_query`` set them before returning.
    """

    hits: list[RagHit] = Field(default_factory=list)
    total: int = Field(default=0, description="Number of hits — always equals len(hits)")
    clarification: Clarification | None = Field(
        default=None,
        description="Present only when entity resolution was ambiguous (#4534)",
    )
    refused: Refusal | None = Field(
        default=None,
        description=(
            "Present only when the client-side content-safety gate (#4536) "
            "refused this query before any /v1/rag/query or /v1/query call was made"
        ),
    )
    sql_result: QueryResult | None = Field(
        default=None,
        description=(
            "Present when #4536's structured-attribute-filter router answered "
            "via a governed SQL /v1/query call instead of retrieval — real "
            "filtered rows, not a semantic-similarity guess"
        ),
    )
    low_confidence: bool = Field(
        default=False,
        description=(
            "True when an attribute-filter-shaped query (#4536) could not be "
            "routed to SQL (no matching canonical field) and fell back to "
            "retrieval instead"
        ),
    )
    low_confidence_reason: str | None = Field(
        default=None, description="Explanation for low_confidence, when set"
    )
    embedding: EmbeddingFlag | None = Field(
        default=None, description="Query-embedding flag of the retrieval (#5726)"
    )

    @model_validator(mode="after")
    def _sync_total(self) -> RagQueryResponse:
        self.total = len(self.hits)
        warn_if_lexical(self.embedding)
        return self

    @property
    def is_ambiguous(self) -> bool:
        """``True`` when the server returned a :attr:`clarification` object."""
        return self.clarification is not None

    @property
    def is_refused(self) -> bool:
        """``True`` when the client-side content-safety gate (#4536) refused
        this query before any call was made — see :attr:`refused`."""
        return self.refused is not None

    @property
    def is_sql_routed(self) -> bool:
        """``True`` when #4536's structured-attribute-filter router answered
        via SQL instead of retrieval — see :attr:`sql_result`."""
        return self.sql_result is not None
