# ADR 0180 — Native cache observations (implementation amendment to ADR 0033)

> **Renumbered 2026-12-09.** Formerly `0033-native-cache-observations-2026-10-09.md`.
> ADR 0033 stays with the record committed first under that number,
> [`0033-v11-full-public-release.md`](./0033-v11-full-public-release.md).
> See the [renumbering table](./README.md#renumbered-records). Apart from renumbered
> ADR references, the text below is unchanged. ADR 0033 also carries a shorter section with
> the same decision, "Implementation amendment: native cache observations (2026-10-09)";
> this record is the fuller text (MTP reference transactions, the per-snapshot budget
> arithmetic, migration and rollback).

Date: 2026-10-09
Status: implementation contract; empirical qualification remains unproven
Parent: ADR 0033, plan 0051 whole-Qwen ONNX qualification

## Decision

Whole-Qwen ONNX qualification compares executed native cache values, not only
deterministic ONNX replay. Rust language and MTP runners expose
`reference_states(cache, max_state_bytes)`: immutable owned FP32 observations
from a nonempty committed cache belonging to that exact runner. Language
observations use graph output order and names: `next_conv.N`,
`next_recurrent.N`, or `present_k.N`, `present_v.N`; MTP uses
`present_k.0`, `present_v.0`. Shapes preserve channel-major convolution,
value-head recurrence and sequence-major KV layouts.

The positive value-payload budget is capped at 256 MiB. Shape, overflow,
finite-value, cursor and runner-provenance checks precede publication, and
aggregate payload sizes are checked before copying values. Device-owned
DeltaNet recurrence is rejected because its host buffer is not authoritative.
Observations neither transfer cache ownership nor advance a cursor; no implicit
device download is permitted.

Python `QwenModel.reference_language` gains opt-in `include_states=False`,
`max_state_bytes=268435456` and `state_steps=None` keyword arguments. Selection
lists unique in-range transaction indices; absent selection observes all when
enabled. Selected transactions share one value-payload budget. Names, shapes
and flattened values are independent copied getters on frozen outputs; Python
getter copies are outside the retained native-value budget. Normal inference
does not copy snapshots. Invalid/empty selections are rejected.

The Qwen3.6-27B configuration has 48 recurrent layers, each containing
48 * 128 * 128 FP32 values: recurrence alone is 144 MiB per snapshot. Two
snapshots exceed the cap. The worker therefore observes prompt separately,
then selects only final decode while replaying prompt plus decode. This does
not raise the cap or truncate the cache inventory.

Worker prompt/decode cases require native observations, exact names/order/shapes
and finite CPU FP32 ONNX caches. Cache-value and observed/replay logit errors
join the existing maximum-absolute-error gate. Frozen `1e-3` tolerance and exact
ONNX replay checks are unchanged; receipt schemas and admission are unchanged.

The same requirement applies to every authorized MTP reference transaction:
prefill and cached decode must expose owned `state_names`, `state_shapes` and
flattened `states`. The worker requires the full ordered `present_k.0`,
`present_v.0` inventory, validates both observed and replay output geometry,
and includes both native-versus-ONNX KV errors in the existing `1e-3` gate.
Matching but incomplete inventories and deterministic wrong caches cannot
qualify. Exact ONNX replay remains an additional independent determinism check.
This is a qualification-interface requirement, not an implementation or grant
of production `reference_mtp` authorization.

## Authority and remaining work

Snapshots are arithmetic observations, not qualification receipts. Observing a
draft-only MTP runner does not promote its source, issue a parity receipt,
enable production `reference_mtp` or satisfy any public release gate. Production
MTP authorization and final-candidate execution still require independent
evidence. This amendment is not human release authorization.

## Migration and rollback

Existing callers retain the default no-snapshot behavior. Qualification workers
require a candidate wheel containing the new observation interface and reject
old/missing observations. If rolled back, keep whole-Qwen qualification blocked;
do not fall back to treating ONNX replay as native cache parity. Device state
observation needs a separate explicit download interface and hardware tests.
