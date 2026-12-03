"""Connect, auth and typed error mapping against a live server (#6894)."""
from __future__ import annotations

import os
import time
from collections.abc import Iterator

import pytest
from functional_support import PURPOSE, check_health

import relata
from relata.exceptions import (
    AuthError,
    ConflictError,
    ForbiddenError,
    NotFoundError,
    PurposeError,
    QuotaError,
    RateLimitedError,
    RelataError,
)


@pytest.mark.scenario("connect.health")
def test_health(client: relata.RelataClient) -> None:
    check_health(client.health())


@pytest.mark.scenario("connect.health")
async def test_async_health_and_schema(base_url: str, api_key: str) -> None:
    async with relata.RelataClient(base_url, bearer_token=api_key, purpose=PURPOSE) as aclient:
        check_health(await aclient.ahealth())
        schema = await aclient.aquery_schema(purpose=PURPOSE)
    assert isinstance(schema.get("object_types"), (list, dict)), schema


@pytest.mark.scenario("auth.401")
def test_bad_key_is_401_auth_error(base_url: str) -> None:
    with relata.RelataClient(base_url, bearer_token="not-a-real-key", purpose=PURPOSE) as bad:
        with pytest.raises(AuthError) as ei:
            bad.query("SELECT 1")
    assert ei.value.status_code == 401, ei.value
    assert ei.value.request_id, "a 401 must carry the server's request id"


@pytest.mark.scenario("auth.401")
def test_missing_key_is_401_auth_error(base_url: str) -> None:
    with relata.RelataClient(base_url, purpose=PURPOSE) as anon:
        with pytest.raises(AuthError) as ei:
            anon.query("SELECT 1")
    assert ei.value.status_code == 401


@pytest.mark.scenario("auth.403")
def test_admin_route_with_data_key_is_403_forbidden(client: relata.RelataClient) -> None:
    """The functional key is a plain data-plane token, so an admin-only write is refused."""
    with pytest.raises(ForbiddenError) as ei:
        client.enrichment_rules({"rules": []})
    assert ei.value.status_code == 403, ei.value


@pytest.mark.scenario("errors.404")
def test_unknown_type_is_404_not_found(client: relata.RelataClient, run_id: str) -> None:
    with pytest.raises(NotFoundError) as ei:
        client.type_detail(f"FnNoSuchType{run_id}")
    assert ei.value.status_code == 404 and ei.value.request_id, ei.value


@pytest.mark.scenario("errors.409")
def test_idempotency_key_reuse_with_other_body_is_409_conflict(
    ingest: relata.IngestClient, type_name: str, run_id: str
) -> None:
    key = f"fn-conflict-{run_id}"
    ingest.bulk(type_name, [{"_pk": "a", "qty": 1}], idempotency_key=key)
    with pytest.raises(ConflictError) as ei:
        ingest.bulk(type_name, [{"_pk": "a", "qty": 99}], idempotency_key=key)
    assert ei.value.status_code == 409, ei.value


@pytest.mark.scenario("errors.purpose")
def test_query_without_purpose_is_refused_client_side(base_url: str, api_key: str) -> None:
    """Current SDK policy: no purpose, no request (#7179 item 3 tracks following the server mode)."""
    with relata.RelataClient(base_url, bearer_token=api_key) as no_purpose:
        with pytest.raises(PurposeError):
            no_purpose.query("SELECT 1")


@pytest.fixture(scope="module")
def rate_limited(base_url: str, api_key: str) -> Iterator[RelataError]:
    """Burst a (preferably rate-limited) server until it answers 429; skip if it never does."""
    base = os.environ.get("RELATA_FUNCTIONAL_RATE_LIMITED_URL") or base_url
    key = os.environ.get("RELATA_FUNCTIONAL_RATE_LIMITED_API_KEY") or api_key
    limited: RelataError | None = None
    with relata.RelataClient(base, bearer_token=key, purpose=PURPOSE, max_retries=0) as c:
        for _ in range(400):
            try:
                c.type_detail("FnRateLimitProbe")
            except NotFoundError:
                continue
            except RelataError as exc:
                if exc.status_code == 429:
                    limited = exc
                    break
                raise
    if limited is None:
        pytest.skip(
            "server never answered 429 in 400 requests; point RELATA_FUNCTIONAL_RATE_LIMITED_URL "
            "at a server with a low RELATA_RATE_LIMIT_RPS"
        )
    yield limited
    # leave the server usable for whatever runs next
    time.sleep(min(limited.retry_after or 1.0, 10.0) + 0.2)


@pytest.mark.scenario("errors.429")
def test_429_is_rate_limited_error_with_retry_after(rate_limited: RelataError) -> None:
    assert isinstance(rate_limited, RateLimitedError), type(rate_limited)
    assert rate_limited.status_code == 429
    assert rate_limited.retry_after is not None and rate_limited.retry_after > 0


@pytest.mark.scenario("errors.429")
@pytest.mark.xfail(
    strict=False,
    reason="#7179: QuotaError is exported and documented but never raised; a 429 becomes "
    "RateLimitedError only",
)
def test_429_is_catchable_as_quota_error(rate_limited: RelataError) -> None:
    assert isinstance(rate_limited, QuotaError), type(rate_limited)
