# Local OpenAI / Anthropic API — implementation status

This document records the current implementation for issue #41. It separates
implemented transport and model-host code from integration work that is not
yet validated or available out of the box.

## HTTP and protocol layer — `claymore-api`

Implemented endpoints:

- `GET /v1/models`
- `POST /v1/chat/completions`
- `POST /v1/messages`

The protocol layer:

- Preserves ordered messages and their roles. It does not invent a generic
  ChatML prompt; the model adapter must apply the audited model-specific
  conversation template.
- Validates supported fields and rejects unknown or unsupported parameters,
  tools, multimodal content and streaming requests instead of silently
  ignoring them.
- Returns provider-specific success and error envelopes.
- Includes backend-supplied input/output token counts and maps backend stop
  reasons to OpenAI `stop`/`length` and Anthropic `end_turn`/`max_tokens`.
- Routes stable model identifiers through `ModelRegistry`. Unknown IDs return
  404; configured but unavailable models return 503. Only adapters reporting
  themselves available are listed by `GET /v1/models`.

The synchronous HTTP listener:

- Binds to `127.0.0.1:8080` by default.
- Requires `allow_remote = true` and a non-empty bearer key for non-loopback
  binding.
- Enforces a configurable body-size limit (1 MiB by default), a global request
  rate limit (60/minute by default), and socket read/write timeouts (30 seconds
  by default). Receiving one request is bounded by an absolute monotonic
  deadline of `read_timeout` across the head and the body together: a client
  that dribbles bytes is cut with HTTP 408 when the deadline passes. Bearer
  authentication and the rate-limit admission are evaluated as soon as the
  request head is complete, before the body is read, so an unauthenticated or
  over-limit connection is rejected without waiting for its upload.
  Authentication accepts the `Authorization: Bearer` header on every route and,
  additionally, the `x-api-key` header on `/v1/messages` (the default header of
  the official Anthropic SDKs); both are compared in constant time, and a wrong
  value in either header is rejected with 401.
- Exposes `serve_one()` and `shutdown()`; the embedding application pumps
  requests on the model runtime's owner thread. No worker thread moves a
  thread-affine model host.
- Carries Claymore's `CancellationToken` into the selected model adapter.
  Applications can pass a caller-owned token through
  `serve_one_with_cancellation()` and cancel it cooperatively.

### Security requirement before exposing a launcher or CLI

**The HTTP `Host` header is not currently validated.** This leaves a DNS
rebinding risk when the server is bound to loopback without authentication:
a malicious web page may resolve an attacker-controlled hostname to
`127.0.0.1`, reach the local listener, inspect `/v1/models` and potentially
trigger model generations. Loopback binding alone does not prevent this attack.

Before adding or exposing any launcher/CLI that makes this listener readily
available, implement and test strict `Host` validation. When no API key is
configured, reject requests whose `Host` is not an explicitly allowed local
host (`localhost`, `127.0.0.1`, `[::1]`) or an explicitly configured address.
Parse hostnames and ports deliberately; do not use a loose substring or
prefix comparison. The allowlist must reflect the actual configured bind
addresses. This is a required security gate, not a feature already delivered
by the current PR.

### Operational limitation: synchronous request handling

The listener handles one request at a time on the model runtime's owner thread.
A slow client can therefore occupy that thread while the request head is being
read, for up to the configured `read_timeout` (30 seconds by default), before
authentication can be evaluated. This can cause head-of-line blocking and,
when remote access is enabled, a low-cost denial of service.

Do not describe the current listener as resistant to slow-client denial of
service. Keep remote binding restricted to trusted networks. For deployments
that need remote access or stronger isolation, put a properly configured
reverse proxy in front of the listener, with connection/read timeouts and
request limits. A proxy is a mitigation, not a substitute for implementing
appropriate server-side protections.

### Supported protocol subset

| Surface | Supported | Explicitly not supported |
| --- | --- | --- |
| OpenAI Chat Completions | Text messages with system/developer/user/assistant roles; `max_tokens` or `max_completion_tokens`; non-streaming response and usage | Streaming, tools, tool choice, temperature, top-p, stop sequences, penalties, logprobs, response format, multimodal content |
| Anthropic Messages | Text system prompt; user/assistant text messages; `max_tokens`; non-streaming response and usage | Streaming, tools, tool choice, temperature, top-k/top-p, stop sequences, metadata, thinking blocks, multimodal content |
| OpenAI Models | `GET /v1/models`, using backend-reported availability | — |
| Anthropic Models | Not implemented | No Anthropic-specific model catalogue is claimed |
| OpenAI Responses | Not implemented | `POST /v1/responses` is not supported |

## Model-host adapters — `claymore-host-api`

### Clover

`CloverModelBackend::open_pinned` validates the pinned Clover configuration
and checkpoint inventory. It uses the real `CloverCpuBackend`,
`CloverGenerationHost`, expert cache/admission path and `ScheduledRuntime`.
It is a CPU execution path, not a CUDA implementation.

A `CloverChatTokenizer` implementation must be supplied by the embedding
application and validate its tokenizer files and chat template against the
pinned checkpoint. The repository does not yet ship a concrete tokenizer and
chat-template implementation for this adapter.

The adapter remains unavailable to `ModelRegistry` until its real one-token
`preflight()` succeeds. The synthetic-checkpoint integration test
`clover_adapter_runs_real_cpu_generation_host_and_returns_backend_counts`
passes on the current issue-41 branch HEAD. It exercises the real Clover CPU
backend, generation host and scheduler path with a synthetic checkpoint; it
does not validate a production checkpoint or supply a concrete tokenizer.
The adapter is therefore validated at the CPU integration-contract level,
while production checkpoint/tokenizer integration remains an embedding-app
responsibility.

### DiffusionGemma

With the optional `gemma-cuda` feature,
`GemmaModelBackend::open_pinned` validates the pinned DiffusionGemma checkpoint
and generation policy, creates the CUDA graph and binds a model-specific
tokenizer. Its `CudaGemmaBackend` drives the real `CudaGraph` through
`GemmaDiffusionExecutor`, while `ScheduledRuntime` supplies the shared
scheduler graph. Generation remains block diffusion; it is not converted into
an autoregressive loop.

A `GemmaChatTokenizer` implementation must validate the tokenizer files and
chat template against the exact checkpoint revision. The backend remains
unavailable to `ModelRegistry` until its real one-token `preflight()` succeeds.

No concrete tokenizer/chat-template implementation is currently bundled.
Real checkpoint execution also requires hardware validation on the target CUDA
device; the CPU CI contract tests do not establish hardware correctness.

## Remaining integration and operational limitations

- No CLI command yet constructs the model registry and starts/stops the HTTP
  listener. The embedding application must load the adapters, perform their
  required validation/preflight, register them in `ModelRegistry`, bind the
  listener and pump `serve_one()` on the runtime owner thread.
- Automatic client-disconnect detection and cancellation are not implemented.
  Caller-driven cooperative cancellation is available through the cancellation
  token API, but the server must not claim disconnect cancellation.
- A long-running generation blocks the synchronous listener until the backend
  returns. Socket timeouts do not impose a generation deadline; the caller must
  manage cancellation/deadlines.
- The bearer key is sent over plain HTTP. Remote binding is suitable only on a
  trusted network; use a separately managed TLS termination layer for
  untrusted networks. TLS is not implemented here.
- Model adapters expose snapshots of their existing host/runtime telemetry to
  the embedding application; no HTTP `/metrics` endpoint is implemented.
- The request-rate limit is global to one server instance, not per client.
- The listener accepts one request at a time and closes each connection.
- No streaming protocol, OpenAI Responses API or Anthropic model-list endpoint
  is exposed.
- Official OpenAI and Anthropic SDK end-to-end compatibility tests remain
  outstanding.

The HTTP crate owns protocol parsing, validation, routing and transport. Model
adapters own checkpoint validation, tokenizer/chat-template integration,
generation policy and execution against the existing Claymore runtime. No
production path may use a test backend or fabricated generation output.
