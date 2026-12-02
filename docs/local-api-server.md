# Local OpenAI / Anthropic API — implementation status

This document describes the current implementation slice for issue #41. It is
intentionally explicit about what is implemented and what is not yet connected
to a real Claymore model host.

## Implemented in `claymore-api`

- Provider-neutral request contract that preserves ordered message roles and text content; model adapters are responsible for applying their own audited chat templates.\n- Strict request validation and a multi-model `ModelRegistry` that routes stable model IDs to independent adapters, distinguishes unknown models from configured-but-unavailable models, and lists only loaded/available models.
- OpenAI Chat Completions request/response and error envelopes.
- Anthropic Messages request/response and error envelopes.
- A synchronous HTTP/1.1 listener exposing:
  - `GET /v1/models`
  - `POST /v1/chat/completions`
  - `POST /v1/messages`
- The listener is pumped by calling `LocalHttpServer::serve_one()` on the
  caller's thread. It does not spawn worker threads. This is deliberate: current
  Claymore model hosts and schedulers are owner-thread-bound and must not be
  moved to detached HTTP workers.
- Loopback bind by default (`127.0.0.1:8080`), configurable request-body limit
  (1 MiB by default), configurable global request rate limit (60 requests/minute
  by default), and read/write timeout (30 seconds by default).
- Optional bearer-key authentication. Binding a non-loopback address requires
  both `allow_remote = true` and a non-empty API key.
- Unknown fields, unsupported sampling controls, tools, multimodal content and
  streaming requests are rejected; they are not silently ignored.

## Supported request subset

| Surface | Supported | Explicitly not supported |
| --- | --- | --- |
| OpenAI Chat Completions | Text messages with system/developer/user/assistant roles; `max_tokens` or `max_completion_tokens`; non-streaming response | Streaming, tools, tool choice, temperature, top-p, stop sequences, penalties, logprobs, response format, multimodal content |
| Anthropic Messages | Text system prompt; user/assistant text messages; `max_tokens`; non-streaming response | Streaming, tools, tool choice, temperature, top-k/top-p, stop sequences, metadata, thinking blocks, multimodal content |
| OpenAI Models | `GET /v1/models`, using only backend-reported available models | No model is listed merely because its name is configured |
| Anthropic Models | Not implemented | No Anthropic-specific model catalogue is claimed |
| OpenAI Responses | Not implemented | `POST /v1/responses` is not supported |

The Anthropic response includes input/output token counts supplied by the backend.
The OpenAI response currently omits usage rather than fabricating token counts.

## Required model integration — not yet implemented

The HTTP layer depends on an `InferenceBackend` implementation. That boundary
must be connected to the real model hosts, scheduler/admission path, cancellation
and telemetry before either model can be advertised as available.

At this point, this branch does **not** provide production `InferenceBackend`
implementations for DiffusionGemma or Clover, a CLI command that constructs and
starts those hosts, or a verified real-checkpoint request path. A test backend
is used only by protocol and transport tests; it is not a fallback runtime.

The existing Clover host is owner-thread-bound and its crate documentation
explicitly does not claim a serving stack or production-validated long-running
operation. DiffusionGemma still needs an equivalent serving integration. These
are integration dependencies, not reasons to fabricate a model response.

## Operational limitations

- The HTTP listener is a synchronous owner-thread pump. The application must
  call `serve_one()` regularly while driving its model runtime. A long-running
  generation blocks the listener until that backend call returns.
- Client disconnect cancellation is not yet connected to a model cancellation
  token. A backend must not claim disconnect cancellation until this is wired
  and tested.
- The API key is sent over plain HTTP. Remote binding is therefore suitable only
  on a trusted network; use a separately managed TLS termination layer for
  untrusted networks. TLS is not implemented here.
- The request-rate limit is global to one server instance, not per client.
- The listener accepts one request at a time and closes each connection.
- No streaming protocol is exposed. OpenAI Responses and Anthropic model-list
  compatibility are not claimed.

## Minimal library wiring

The embedding application constructs an `InferenceBackend` over its real model
host, configures `LocalHttpConfig`, binds `LocalHttpServer`, and calls
`serve_one()` from the same owner thread that is permitted to drive the runtime.
The API crate does not construct checkpoints, tokenizers, model graphs, or
CUDA resources itself.
