# `anda_engine_server`

A thin, stateless HTTP front-end that exposes one or more Anda engines over a
CBOR/JSON RPC endpoint plus `.well-known` discovery routes. Agent logic,
tools, and any session/persistence state live in the [`anda_engine`](../anda_engine)
runtime; this crate only authenticates callers and forwards typed requests to
the target engine.

Use `anda_engine` 0.22 to construct the `Engine` values passed to this server.

## Features

- **Multi-Engine Support**: Serve multiple Anda engine instances behind one
  server, addressed by engine principal or the `default` alias.
- **RPC**: `POST /{id}` dispatches `agent_run` / `tool_call` / `information`,
  with CBOR or JSON negotiated from the request `Content-Type`.
- **Discovery**: `.well-known` routes advertise each engine's public
  `EngineCard` (only exported agents/tools) to anonymous callers.
- **Authentication**: Bearer CWTs signed by trusted Ed25519 keys; unauthenticated
  callers are treated as anonymous and gated by each engine's visibility policy.
- **Pluggable middleware**: Compression, an optional `x-api-key` guard, and
  arbitrary axum/tower layers.

## Example

See the [anda_cli](../anda_cli/README.md) for example usage with this server.

## HTTP contract

| Endpoint | Response | Authentication and caching |
| --- | --- | --- |
| `GET /`, `GET /.well-known/information`, `GET /.well-known/agents` | `AppInformation`, including the resolved `caller` | Anonymous access is allowed; supplied credentials must verify. Responses use `Cache-Control: no-store`. |
| `GET /.well-known/agents/{id}` | Public `EngineCard` with exported functions | Does not authenticate or personalize the card; private functions are excluded. |
| `POST /{id}` | RPC result for `agent_run`, `tool_call`, or `information` | Supplied credentials must verify; the engine enforces execution permissions. |

`{id}` is an engine principal or `default`. Every registered map key must equal
the associated `Engine::id()`; `build_router()` rejects mismatches. An explicit
default must exist in that map; otherwise the first key in map order is used.

Discovery responses negotiate JSON/CBOR using `Accept` quality weights and
wildcards. A more specific range overrides a wildcard, including an explicit
`q=0` exclusion. JSON wins equal weights and is the default when `Accept` is
absent. If neither representation is acceptable, the server returns `406`.
Both representations are emitted without media parameters; ranges requiring
additional media parameters do not match. Discovery adds `Vary: Accept`, which
is retained alongside the compression layer's `Vary: Accept-Encoding`.

RPC uses the request `Content-Type` for both the outer envelope and the encoded
`params`/success payload: `application/cbor`, `application/json`, or a type with
a `+cbor`/`+json` suffix. Other types return `415`, and an undecodable envelope
returns `400`. `Accept` does not change the RPC codec. Execution and
parameter errors are returned inside the existing `RPCResponse::Err` envelope
with HTTP `200`; invalid credentials return `401`. The default axum request
body limit is 2 MiB and can be customized with a router middleware.

Middlewares are applied in registration order, with each `router.layer(...)`
wrapping the previous router: registering A then B runs requests as
`B → A → handler`, and responses as `handler → A → B`.
`with_app_name` and `with_app_version` configure `serve()` startup logs; use
`with_extra_info` to add discovery metadata.

## Authentication contract

A bearer CWT is the only supported credential. It is a COSE_Sign1 message signed
by one of the keys passed to `ServerBuilder::with_ed25519_pubkeys`, with the COSE
algorithm set to `EdDSA` (-8) or `Ed25519` (-19):

```rust,ignore
let server = ServerBuilder::new()
    .with_engines(engines, None)
    .with_ed25519_pubkeys(vec![issuer_key]); // ed25519_dalek::VerifyingKey
```

- `sub` must be a valid principal in text form; it becomes the caller.
- `exp` is required and `nbf` is checked when present, both with five minutes of
  clock skew.
- Send one `Authorization` header with `Bearer` followed by one or more spaces
  and the base64url-encoded COSE_Sign1 bytes. The scheme is case-insensitive.
  The server also accepts the legacy `b64:` prefix for compatibility.

Trusted keys are server-wide, and a trusted key can sign a token for **any**
principal, so trust only issuers that may act as every caller. Tokens are **not**
bound to the request body or to a particular engine, and this server does not
enforce `aud` or scope claims: a captured token can be replayed until it expires.
Issue short-lived tokens, use TLS, and set `RequestMeta::engine`, which both
`agent_run` and `tool_call` validate. Engine access still depends on the resolved
principal's permissions.

A request without any credential is anonymous. A credential that does not verify,
an `Authorization` scheme other than `Bearer`, and any credential sent to a server
without trusted keys are rejected with `401` rather than becoming anonymous. The
public engine-card GET endpoint does not use credentials, even when supplied; it
returns no caller-specific information.

### Migrating from signed envelopes

Servers before 0.22 also accepted ICP signed envelopes, sent as
`Authorization: ICP ...` or `ic-auth-*` headers. These requests and requests with
multiple `Authorization` headers return `401` even if a valid bearer is present.
Envelopes let any key holder authenticate as its own principal; with CWTs, the
server must trust the signing key first. Principals do not change, so `managers`,
stored conversations, and other principal-keyed data keep working.

## Architecture

The server is a stateless forwarder in front of the Anda engine, handling:
- HTTP request routing and CBOR/JSON codec negotiation
- Authentication (bearer CWT)
- Agent and tool dispatch into the target engine

Session management, tool integrations (shell, filesystem, fetch, etc.), and
per-caller access control are provided by [`anda_engine`](../anda_engine), not
by this crate.

RPC handlers release encoded parameter buffers after decoding, before awaiting
the engine. Server discovery borrows static metadata during serialization;
engine cards are rebuilt so refreshed dynamic tool definitions remain visible.

## License

Copyright © 2026 [LDC Labs](https://github.com/ldclabs).

`ldclabs/anda` is licensed under the MIT License. See the [MIT license][license] for the full license text.

[license]: ./../LICENSE-MIT
