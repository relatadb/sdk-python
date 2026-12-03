"""Functional suite: the Python SDK against a live Relata server (#6894, epic #6885).

Configuration (environment):

``RELATA_FUNCTIONAL_URL``
    Data-plane base URL of a running server, e.g. ``http://127.0.0.1:9090``.
    Falls back to ``SRPY_BASE`` so a server started by
    ``docs/testing/sdk-real/python/serve.sh`` works unchanged.
``RELATA_FUNCTIONAL_API_KEY``
    A plain data-plane registry token (no admin role). Falls back to ``SRPY_TOKEN``.
``RELATA_FUNCTIONAL_ADMIN_URL`` (optional)
    The admin listener, passed as ``admin_base_url``. Falls back to ``SRPY_ADMIN``.
``RELATA_FUNCTIONAL_RATE_LIMITED_URL`` / ``RELATA_FUNCTIONAL_RATE_LIMITED_API_KEY`` (optional)
    A server started with a low ``RELATA_RATE_LIMIT_RPS`` for the 429 checks. Defaults to the
    main server; the 429 checks skip when no request is ever rate-limited.
``RELATA_FUNCTIONAL_EMBEDDER`` (optional)
    Set to ``1`` when the server has an embedding endpoint (``RELATA_EMBED_URL``). Unset, the
    search check expects the ``lexical-fallback`` / ``no endpoint`` embedding flag.

Without the URL and key every live test skips with one reason, so default CI stays green until
a server is wired in (#6886). Tests marked ``offline`` (negative controls) run without a server.

Each test carries ``@pytest.mark.scenario("<id>")`` naming the shared-scenario id it covers, for
the cross-SDK coverage check planned in #6886.
"""
from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from functional_support import PURPOSE

import relata

HERE = Path(__file__).resolve().parent


def _env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


URL = _env("RELATA_FUNCTIONAL_URL", "SRPY_BASE")
API_KEY = _env("RELATA_FUNCTIONAL_API_KEY", "SRPY_TOKEN")
ADMIN_URL = _env("RELATA_FUNCTIONAL_ADMIN_URL", "SRPY_ADMIN")
SKIP_REASON = (
    "functional suite needs a live Relata server: set RELATA_FUNCTIONAL_URL and "
    "RELATA_FUNCTIONAL_API_KEY (#6894; CI server wiring is #6886)"
)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "scenario(id): shared cross-SDK scenario id (#6886)")
    config.addinivalue_line("markers", "offline: runs without a live server (negative controls)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if URL and API_KEY:
        return
    skip = pytest.mark.skip(reason=SKIP_REASON)
    for item in items:
        if HERE in Path(str(item.fspath)).resolve().parents and not item.get_closest_marker(
            "offline"
        ):
            item.add_marker(skip)


@pytest.fixture(scope="session")
def base_url() -> str:
    assert URL is not None
    return URL.rstrip("/")


@pytest.fixture(scope="session")
def api_key() -> str:
    assert API_KEY is not None
    return API_KEY


@pytest.fixture(scope="session")
def run_id() -> str:
    """Per-run suffix so type names never collide across runs or parallel jobs."""
    return uuid.uuid4().hex[:10]


@pytest.fixture()
def type_name(run_id: str, request: pytest.FixtureRequest) -> str:
    """A unique object type per test: ``Fn<TestName><run_id>``."""
    stem = "".join(part.capitalize() for part in request.node.name.split("[")[0].split("_")[1:])
    return f"Fn{stem[:40]}{run_id}"


@pytest.fixture()
def client(base_url: str, api_key: str) -> Iterator[relata.RelataClient]:
    c = relata.RelataClient(
        base_url, bearer_token=api_key, purpose=PURPOSE, admin_base_url=ADMIN_URL
    )
    yield c
    c.close()


@pytest.fixture()
def ingest(client: relata.RelataClient) -> Iterator[relata.IngestClient]:
    c = relata.IngestClient.from_client(client)
    yield c
    c.close()


@pytest.fixture()
def objects(client: relata.RelataClient) -> Iterator[relata.ObjectClient]:
    c = relata.ObjectClient.from_client(client)
    yield c
    c.close()
