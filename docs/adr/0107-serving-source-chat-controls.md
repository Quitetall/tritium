# ADR0107 — Typed source chat controls in serving requests

Status: PROPOSED implementation candidate, 2026-10-15. Extends ADR0106 and
ADR0104 under ADR0033; no public activation or empirical qualification.

Expose source chat controls through the Tritium extension
`chat_template_kwargs: {"enable_thinking": false}` on chat completions. The
nested object is typed, not an arbitrary template context: accepting unbounded
keywords could override messages or imply unimplemented tools/template policy.
Both buffered and SSE requests use the same existing tokenizer rendering seam
before tokenization, context admission and generation dispatch.

Omitting the object, supplying outer `null`, or supplying `{}` retains source
defaults and existing explicit legacy fallback. A present `enable_thinking`
must be a non-null boolean; strings, numbers, arrays, null, unknown nested keys
and duplicate declared fields are malformed requests. Existing unrelated
top-level unknown-field tolerance stays unchanged. This is a Tritium extension,
not a claim that the field is part of every OpenAI-compatible server.
Clients previously relying on this formerly ignored field must remove arbitrary
keywords and send the documented object; malformed recognized controls now fail.

Lower the admitted value to `ChatRenderOptions`, without editing model assets,
guessing markers or filtering output. For explicit controls, a tokenizer refusal
or an absent rendered prompt returns HTTP400 `invalid_request_error` before
encoding or dispatch, with `param: chat_template_kwargs`. This includes a
nonconforming adapter returning absence for an explicit control; the router
must not silently fall back. Default render errors retain `param: messages`.
Malformed JSON/DTO requests retain the existing JSON rejection envelope.

A source template may ignore the boolean. This controls its input only, not
model reasoning, final-answer availability, speed or output policy. Default
serving behavior, response/SSE shapes, readiness, resource ceilings, model/package
identities and model-release gates do not change. Client libraries can supply
the extension using their existing extra-body mechanism; no LAMU route, global
installation or active listener is changed by this candidate.

The Rust `ChatRequest` gains an optional member. JSON omission is backward
compatible; downstream Rust struct literals must add `chat_template_kwargs:
None`. The nested DTO stays serde-only and available without the async feature.
This source-level candidate change is recorded before public stabilization;
it does not silently amend a frozen stable Rust contract.

## Verification and rollback

Exercise actual in-process HTTP requests with the real HF tokenizer adapter
and a recorded model-free generator. Check default/true/false source prompts,
history, alternating request isolation, buffered/SSE completion, malformed
types/unknown nested keys/duplicates, missing-template/unsupported/error/absence
refusal before encoding and dispatch, and existing request/resource limits.
Retain default wire tests and DTO-only feature checks. Fixtures establish
request plumbing, not actual model quality or performance. A later bounded
real-model serving trial must separately retain source/options/EOS/resource
identities. Rollback removes this candidate member/route lowering before
stabilization, never changes artifacts, old evidence or release obligations.
