# ADR 0050 — Body-lifetime request admission and bounded probe reserve

Status: **IMPLEMENTING** (2026-10-09; public-release qualification and human
activation remain open)

Relates: ADR 0033 and plan 0052, bounded requests, authenticated probes and
production failure recovery.

## Context

The previous `ConcurrencyLimitLayer` held a permit only until response headers
were returned. Retained or slowly consumed SSE bodies could therefore escape
the configured request cap. Applying this layer separately to Axum routes also
created independent per-route semaphores rather than a router-wide budget.
Waiting for service readiness could retain an unbounded population of waiting
requests outside the handler deadline.

Simply holding every permit through response completion would allow a full
generation population to deny authenticated readiness, liveness and metrics.
That could cause orchestration to restart a healthy but saturated process.
An unbounded probe exemption is not an acceptable fix.

## Decision

1. With `max_concurrent_requests = N > 0`, all ordinary routes share one
   semaphore of N permits, including model listing and every model-work POST.
   Router clones share the same semaphore.
2. Authenticated `GET /healthz`, `GET /readyz` and `GET /metrics` first use the
   shared budget, then may use one additional reserved permit when it is full.
   The maximum admitted population is therefore N shared requests plus one probe. The
   reserve is intentionally explicit; N is not a process-wide socket limit.
   Idle capacity remains available to concurrent collectors; the reserve does
   not impose a one-probe limit while shared capacity is available.
   No authentication exemption is introduced. Other methods and paths do not
   acquire probe privileges.
3. Admission is nonblocking, before body extraction or model work. Exhaustion
   returns HTTP 429, the existing OpenAI `rate_limit_exceeded` envelope, and
   `Retry-After: 1`. This replaces hidden readiness waiting with bounded
   rejection. Principal-rate limits remain separate and unchanged.
   After authentication/principal admission, generation routes check the
   existing readiness/drain predicate before capacity: a known draining or
   unready process retains its typed 503 instead of reporting overload. No
   request body extraction or model entry is needed for this rejection.
4. A permit belongs to the handler until a response exists, then to that exact
   response body. It is released on observed end-of-stream, body error or body
   drop, including never-polled bodies. Cancellation of a pending handler also
   releases its permit. All frame types, including trailers, are preserved;
   this adds no token relay, event buffer or body copy.
5. `max_concurrent_requests = 0` continues to disable this limiter, including
   its probe reserve. Existing request deadlines and principal limits remain
   in effect unless independently disabled.

## Compatibility and boundaries

The config layout, default N=64, Generator API, SSE/OpenAI framing and existing
metrics meanings do not change. Callers can now receive immediate capacity
429s where they previously waited or exceeded the intended body budget.
Capacity rejection does not increment the per-principal rate-rejection counter;
the existing admission-status telemetry still observes HTTP 429.

`tritium_requests_inflight` continues to describe middleware execution, not
retained bodies. It must not be used as proof of body-budget occupancy.
The reserved overflow bound is one even when ordinary capacity is larger.
Collectors must consume or close responses to return capacity.

This is a router admission bound, not a bound on accepted sockets, incomplete
HTTP headers, unauthenticated requests, transport write latency or total bytes.
Edge connection/header budgets remain deployment responsibilities and separate
qualification obligations. A worker or native kernel can outlive a dropped
response; native cancellation latency and KV reclamation remain independent
gates.

## Verification

- Retain an unpolled SSE body at N=1; another ordinary request must receive 429.
  Dropping or consuming the first body must recover ordinary capacity.
- Retain model-listing and buffered-chat responses; all ordinary routes must
  share that same population bound.
- With ordinary capacity exhausted, each authenticated probe remains usable.
  Holding the reserved probe body rejects another probe until completion/drop.
  Invalid credentials remain 401 under saturation.
- Eight concurrent retained metrics bodies use idle shared capacity; a ninth
  may use the reserve at N=8, but a tenth is rejected. This preserves the frozen
  deployment matrix's normal eight-collector workload without an unbounded
  control-plane exemption.
- Exercise body EOF, trailers, errors, drop and cancelled handler lifetimes.
- Saturation must not mask draining generation as overload; all three
  model-work POST routes retain their 503 classification.
- Prove disabled-cap compatibility and rerun the existing serve contract suite,
  scoped warnings-denied Clippy and formatting.

Software tests establish these lifecycle invariants, not physical model/device
load, resource high-water marks, OCI/Kubernetes behavior or release approval.

## Rollback

Revert the implementation and this behavior change together before release;
do not claim bounded streaming admission with the old limiter. Zero disables
the limiter for explicitly trusted deployments but does not satisfy the
production bounded-request gate. No frozen empirical gate is weakened.
