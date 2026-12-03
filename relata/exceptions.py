"""
Relata SDK exceptions.

All exceptions raised by the SDK are subclasses of :class:`RelataError`.
Callers can catch the base class to handle all SDK errors uniformly, or
catch a specific subclass to handle a particular failure mode.

The v1.1 expansion (#79) adds:

- RFC 7807 ``application/problem+json`` fields (``code``, ``type_url``,
  ``retryable``, ``request_id``) on every server-side error.
- Typed subclasses keyed on HTTP status + ``code``: :class:`ForbiddenError`,
  :class:`NotFoundError`, :class:`ConflictError`, :class:`ValidationError`,
  :class:`RateLimitedError` (with ``retry_after``).
"""

from __future__ import annotations


class RelataError(Exception):
    """Base class for all Relata SDK errors.

    Attributes:
        message: Human-readable error description.
        status_code: HTTP status code from the server, or ``None`` for
            client-side errors (e.g. network failures, validation errors).
        code: The server's RFC 7807 problem+json ``code`` extension field, or
            ``None`` when the response is the legacy ``{"error": "..."}``
            shape. Two vocabularies exist in real responses (#2555): most
            HTTP errors (auth/ACL/ingest/admin/...) use kebab-case, e.g.
            ``"access-denied"``, ``"parse-error"`` (catalogue:
            ``docs/api/error-codes.md``); `/v1/query`'s planner/execution
            errors use the ``QueryError``-derived ``REL_*`` form, e.g.
            ``"REL_PARSE"``, ``"REL_ACL"`` (catalogue:
            ``docs/src/end-users/error-codes.md``). Match on the literal
            string rather than assuming either form — do not rely on
            dotted-form codes like ``"RELATA.QUERY.PURPOSE_REQUIRED"``,
            which were never implemented server-side.
        type_url: RFC 7807 ``type`` URL linking to the error docs.
        retryable: ``True`` when the server says the request can be retried.
        request_id: The ``X-Request-ID`` from the response, when available.
        query_id: Server query identifier, when supplied.
        retry_after: Server retry guidance in seconds, when supplied; not permission
            to replay a non-idempotent request.
        task_id: Ingest task identifier when the server reports one in the error
            body (an accepted-then-uncertain 5xx). Poll it instead of replaying.
        accepted: ``True``/``False`` when the server states whether the request was
            accepted before failing, else ``None`` (unknown).
        receipt_status: Server receipt state on the error body (for example
            ``"uncertain"``), else ``None``.
        confirmation_id: On a ``TWO_PERSON_REQUIRED`` refusal, the id to send
            back from a different admin credential to confirm the operation,
            else ``None``.
        confirmation_expires_at_ns: When that ``confirmation_id`` expires
            (Unix nanoseconds), else ``None``.
    """

    task_id: str | None = None
    accepted: bool | None = None
    receipt_status: str | None = None
    confirmation_id: str | None = None
    confirmation_expires_at_ns: int | None = None

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        type_url: str | None = None,
        retryable: bool = False,
        request_id: str | None = None,
        query_id: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.type_url = type_url
        self.retryable = retryable
        self.request_id = request_id
        self.query_id = query_id
        self.retry_after = retry_after

    def __repr__(self) -> str:
        parts = [f"message={self.message!r}"]
        if self.status_code is not None:
            parts.append(f"status_code={self.status_code}")
        if self.code:
            parts.append(f"code={self.code!r}")
        if self.request_id:
            parts.append(f"request_id={self.request_id!r}")
        return f"{type(self).__name__}({', '.join(parts)})"

    def __str__(self) -> str:
        prefix = f"[HTTP {self.status_code}]" if self.status_code is not None else ""
        rid = f" (request_id={self.request_id})" if self.request_id else ""
        return f"{prefix} {self.message}{rid}".strip()


# ---------------------------------------------------------------------------
# Backward-compatible legacy aliases — the v1.0 constructor signature.
# ---------------------------------------------------------------------------


class IncompleteQueryStreamError(RelataError):
    """A query returned HTTP 200 but did not finish its verified row stream.

    Previously yielded rows are partial. Exhaust the iterator before using the
    answer as complete; this error never triggers an automatic replay.
    """

    def __init__(
        self, message: str, *, query_id: str | None = None, rows_received: int = 0,
    ) -> None:
        super().__init__(message, status_code=200, retryable=False, query_id=query_id)
        self.rows_received = rows_received


class PurposeError(RelataError):
    """Raised when a query is rejected due to a missing or invalid purpose."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        code: str | None = None,
        type_url: str | None = None,
        retryable: bool = False,
        request_id: str | None = None,
        query_id: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            code=code,
            type_url=type_url,
            retryable=retryable,
            request_id=request_id,
            query_id=query_id,
            retry_after=retry_after,
        )


class AuthError(RelataError):
    """Raised when the server rejects the request as unauthenticated (HTTP 401)."""

    def __init__(
        self,
        message: str,
        status_code: int = 401,
        code: str | None = None,
        type_url: str | None = None,
        retryable: bool = False,
        request_id: str | None = None,
        query_id: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            code=code,
            type_url=type_url,
            retryable=retryable,
            request_id=request_id,
            query_id=query_id,
            retry_after=retry_after,
        )


class ConnectionError(RelataError):
    """Raised when the SDK cannot reach the Relata server."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=None)


class ResponseTooLargeError(RelataError):
    """Raised when a response body exceeds the transport's ``max_response_bytes``
    cap (#3214) — protects the client from OOM via a malicious/buggy server.

    Attributes:
        max_bytes: The configured response cap that was exceeded.
        content_length: The advertised ``Content-Length`` when the server sent
            one (``None`` for chunked/unannounced bodies — the cap is enforced
            on the bytes actually read in that case).
    """

    def __init__(
        self, message: str, *, max_bytes: int, content_length: int | None = None
    ) -> None:
        super().__init__(message, status_code=None)
        self.max_bytes = max_bytes
        self.content_length = content_length


class ServerError(RelataError):
    """Raised when the server returns an unexpected 5xx error."""

    def __init__(
        self,
        message: str,
        status_code: int,
        code: str | None = None,
        type_url: str | None = None,
        retryable: bool = False,
        request_id: str | None = None,
        query_id: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            code=code,
            type_url=type_url,
            retryable=retryable,
            request_id=request_id,
            query_id=query_id,
            retry_after=retry_after,
        )


# ---------------------------------------------------------------------------
# v1.1 typed subclasses (#79)
# ---------------------------------------------------------------------------


class ForbiddenError(RelataError):
    """HTTP 403 — the principal is authenticated but not authorised."""


class NotFoundError(RelataError):
    """HTTP 404 — the requested resource does not exist."""


class ConflictError(RelataError):
    """HTTP 409 — a version or uniqueness conflict."""


class PreconditionFailedError(RelataError):
    """HTTP 412 — a conditional write (``If-Match`` / ``If-None-Match`` / bundle
    ``expectedVersion``) lost: the object is not at the version the caller read.

    Nothing was written. Re-read the object and retry with its current version.

    Attributes:
        current_version: Live version of the object, or ``None`` when it does
            not exist (also the response's ``ETag``).
        failed_operation: Index of the failing operation in a ``commit`` bundle,
            or ``0`` for a single conditional write.
    """

    def __init__(
        self,
        message: str,
        *,
        current_version: int | None = None,
        failed_operation: int | None = None,
        status_code: int = 412,
        code: str | None = None,
        type_url: str | None = None,
        retryable: bool = False,
        request_id: str | None = None,
        query_id: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            code=code,
            type_url=type_url,
            retryable=retryable,
            request_id=request_id,
            query_id=query_id,
            retry_after=retry_after,
        )
        self.current_version = current_version
        self.failed_operation = failed_operation


class ValidationError(RelataError):
    """HTTP 422 — the request body failed validation."""


class RateLimitedError(RelataError):
    """HTTP 429 — rate limit or quota exceeded.

    Attributes:
        retry_after: Seconds to wait before retrying, from the ``Retry-After``
            header or the problem+json ``retry_after`` extension.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 429,
        retry_after: float | None = None,
        rate_limit_limit: float | None = None,
        rate_limit_remaining: float | None = None,
        rate_limit_reset: float | None = None,
        code: str | None = None,
        type_url: str | None = None,
        retryable: bool = False,
        request_id: str | None = None,
        query_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            code=code,
            type_url=type_url,
            retryable=retryable,
            request_id=request_id,
            query_id=query_id,
            retry_after=retry_after,
        )
        self.retry_after = retry_after
        # #1321: X-RateLimit-* quota headers (None when the server omitted them).
        self.rate_limit_limit = rate_limit_limit
        self.rate_limit_remaining = rate_limit_remaining
        self.rate_limit_reset = rate_limit_reset


class QuotaError(RateLimitedError):
    """HTTP 429 whose problem ``code`` names a quota (#7179).

    Raised for ``quota-exceeded`` (per-principal cost-unit quota), the
    route-specific ``*-quota-exceeded`` codes (``rule-``, ``upload-``,
    ``media-work-``) and the query engine's ``REL_QUOTA``. A plain token-bucket
    throttle (``rate-limited``) stays a :class:`RateLimitedError`. Because this
    is a subclass, ``except RateLimitedError`` still catches every 429.
    """

    def __init__(
        self,
        message: str,
        status_code: int = 429,
        code: str | None = None,
        type_url: str | None = None,
        retryable: bool = False,
        request_id: str | None = None,
        query_id: str | None = None,
        retry_after: float | None = None,
        *,
        rate_limit_limit: float | None = None,
        rate_limit_remaining: float | None = None,
        rate_limit_reset: float | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            retry_after=retry_after,
            rate_limit_limit=rate_limit_limit,
            rate_limit_remaining=rate_limit_remaining,
            rate_limit_reset=rate_limit_reset,
            code=code,
            type_url=type_url,
            retryable=retryable,
            request_id=request_id,
            query_id=query_id,
        )
