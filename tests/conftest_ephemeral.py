"""Pytest fixture that spawns an ephemeral Relata server for integration tests.

The server is started with a boot ``RELATA_BEARER_TOKEN`` and a
``RELATA_ADMIN_TOKEN`` (it refuses to start without both), and the fixture then
mints a real API key on the loopback admin listener (``POST /admin/tokens``,
the same as ``relata token create``). ``token`` is that API key: 3.0 never
accepts ``RELATA_BEARER_TOKEN`` or ``RELATA_ADMIN_TOKEN`` on a data request
(#7179).

Usage in any test file::

    from tests.conftest_ephemeral import relata_server

    def test_health(relata_server):
        import httpx
        r = httpx.get(f"http://127.0.0.1:{relata_server['port']}/health",
                      headers={"Authorization": f"Bearer {relata_server['token']}"})
        assert r.status_code == 200
"""
import os
import socket
import subprocess
import time
from collections.abc import Iterator

import httpx
import pytest


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


def _wait_for_port(proc: subprocess.Popen[bytes], port: int, deadline: float) -> None:
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.1)
    proc.kill()
    raise RuntimeError(f"relata on port {port} did not start within 10 s")


@pytest.fixture(scope="session")
def relata_server() -> Iterator[dict[str, object]]:
    """Start a relata serve process on a random port, mint an API key, yield
    config, and kill the process on teardown."""
    port = _free_port()
    admin_port = _free_port()
    boot_token = os.environ.get("RELATA_TEST_BOOT_TOKEN", "relata-test-boot")
    admin_token = os.environ.get("RELATA_TEST_ADMIN_TOKEN", "relata-test-admin")
    bin_path = os.environ.get("RELATA_BIN", "relata")

    proc = subprocess.Popen(
        [bin_path, "serve"],
        env={
            **os.environ,
            "RELATA_PORT": str(port),
            "RELATA_ADMIN_BIND": f"127.0.0.1:{admin_port}",
            "RELATA_BEARER_TOKEN": boot_token,
            "RELATA_ADMIN_TOKEN": admin_token,
            "RELATA_LOG_LEVEL": "warn",
        },
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    deadline = time.monotonic() + 10
    _wait_for_port(proc, port, deadline)
    _wait_for_port(proc, admin_port, deadline)

    admin_url = f"http://127.0.0.1:{admin_port}"
    try:
        resp = httpx.post(
            f"{admin_url}/admin/tokens",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"description": "sdk-python-ephemeral"},
            timeout=10.0,
        )
        resp.raise_for_status()
        api_key = str(resp.json()["secret"])
    except Exception:
        proc.kill()
        proc.wait()
        raise

    yield {
        "port": port,
        "token": api_key,
        "base_url": f"http://127.0.0.1:{port}",
        "admin_url": admin_url,
        "admin_token": admin_token,
    }

    proc.kill()
    proc.wait()
