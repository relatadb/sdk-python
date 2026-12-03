# Auth and tokens

Relata DB 3.0 has one kind of request credential: an **API key** from the server's token registry.
The SDK sends it as `Authorization: Bearer <key>` on every request.

## Create a key

Keys are created on the admin listener with the admin token, using the `relata` CLI (#7148):

```bash
RELATA_ADMIN_TOKEN_FILE=$PWD/admin.token relata token create --description my-app
# prints the secret once; it is never listed again
```

`relata token create --role schema-admin` creates a schema-admin key, needed for schema-changing
routes such as schema branches, `ontology_migrate` and `enrichment_rules`. `relata token list`,
`relata token rotate <id>` and `relata token revoke <id>` manage keys. The server credentials
`RELATA_BEARER_TOKEN` and `RELATA_ADMIN_TOKEN` are never accepted on a data request.

See [Security: credentials at a glance](https://relatadb.dev/docs/guides/security)
for the full table.

## Pass the key to the SDK

The SDK reads **no** credential environment variable. Read it yourself and pass it as
`bearer_token`. `RELATA_API_KEY` is the name the `relata` CLI client commands read, so it is a
sensible name for your application too:

```python
import os
from relata import RelataClient

client = RelataClient(
    "http://localhost:9090",
    bearer_token=os.environ["RELATA_API_KEY"],
    purpose="analytics",
)
```

Typed clients built with `from_client(client)` (for example `IngestClient.from_client(client)`)
reuse the parent's URL, key and headers. Clients that are constructed directly take the same
`bearer_token=` argument: `Memory`, `IngestClient`, `ObjectClient`, `FilesClient`, `TokenClient`
and others.

The one exception that reads the environment is the Jupyter magic `%load_ext relata.ipython`,
which takes `RELATA_URL` (default `http://localhost:9090`) and `RELATA_TOKEN`, or
`%relata_config --url ... --token ...`.

**Open mode.** A server started with `RELATA_AUTH_MODE=none RELATA_OPEN_DEV_ALLOWED=true` on a
loopback bind accepts requests without a key; leave `bearer_token` unset. Never use open mode
outside local development.

**Single tenant.** Relata DB 3.0 serves only the `default` tenant. Do not pass `tenant=`; any value
other than `"default"` is refused with 403. Multi-tenancy is a Relata Enterprise DB capability.

## Purpose

Purpose is not a credential, but every query carries one. `RelataClient(..., purpose=...)` sets a
default, and most methods accept `purpose=` per call. `RelataClient.query` raises `PurposeError`
locally when neither is set (the server does not require one; see #7179). On the server, purpose mode is `open` by default: a declared purpose
is recorded in the audit log. See [Querying](querying.md#purpose).

## Rotate and revoke your own key

`TokenClient` wraps the caller's self-service routes under `/v1/auth/tokens/self`:

```python
from relata import RelataClient
from relata.tokens import TokenClient

with RelataClient("http://localhost:9090", bearer_token=api_key, purpose="ops") as client:
    tokens = TokenClient.from_client(client)
    print(tokens.list_self())        # GET  /v1/auth/tokens/self
    print(tokens.self_audit())       # GET  /v1/auth/tokens/self/audit
    fresh = tokens.rotate_self()     # POST /v1/auth/tokens/self/rotate: carries the new secret
    # tokens.revoke_self(token_id)   # DELETE /v1/auth/tokens/self/{id}
```

After `rotate_self()` the old key stops working: build a new client with the new secret.
Creating keys for others and listing every key stay on the admin listener and are not part of
`TokenClient`.

## Admin listener

`/admin/*` routes are served only on the loopback admin listener (`RELATA_ADMIN_BIND`, default
`127.0.0.1:9091`). The SDK clients that call them are `BackupClient` and
`EmbeddingMigrationClient`; pass `admin_base_url="http://127.0.0.1:9091"` to `RelataClient`
(inherited by `BackupClient.from_client`) when the admin listener is split from the data plane.
A bare 404 from an admin-only route is rewritten into a hint naming this option.

## Delegation and extra headers

- `acting_as=` / `delegated_by=` send `X-Acting-As` / `X-Delegated-By` for delegated calls.
- `headers={...}` overlays arbitrary headers on every request; your values win over SDK defaults.
  An application that authenticates its own users can pass `X-Relata-Principal` here with a
  service key allowed to assert principals (see the security guide).

## Example

[`examples/tokens.py`](../examples/tokens.py)
