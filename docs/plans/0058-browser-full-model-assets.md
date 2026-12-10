# Full model browser assets and training lifecycle

> **Amended by [ADR 0178](../adr/0178-cuda-only-v11-release-scope.md) (decided 2026-11-19, recorded 2026-12-09):**
> browser WebGPU training is deferred from v1.1. The physical Chrome, Firefox and macOS
> Safari qualification below is not a v1.1 release requirement; it applies when the browser
> lane returns under ADR 0178 D4. The text below is unchanged.

Status: **PROPOSED** (2026-10-14). Implements proposed ADR 0086 and the open
full-model requirements in plans 0049/0050. V1 remains frozen. No new public
schema, operation, release gate, or capability is owner-accepted here.

## Required outcome

An installed candidate runs the complete pinned SmolLM2-135M language graph:
bounded initialization, actual PTQ calibration/conversion, one QAT step,
checkpoint and failure-atomic resume, complete hard export/strict reload, and
real generation. Physical Chrome/Firefox/Safari qualify candidate bytes and
their limits/transfer traces. A synthetic asset transfer or one-block graph
is not this outcome.

## Dependency order

1. **Freeze the proposed profile after owner acceptance.** Resolve exact
   model/config/capability/session/evidence versions, immutable asset identities,
   canonical Rust inventory encoding, declared window/metadata limits, alias
   rules, numerical readout/calibration semantics, and migration/rollback.
   Enumerate any new manifest or readout operation; do not silently extend V2.
2. **Bounded transfer primitive.** Keep it private. Test exact reads, metadata
   admission, total/window bounds, caller-byte isolation, corruption, cancellation,
   read/stage/seal/abort failures, and commit-point behavior through reader/receiver
   seams. Memory/Blob and file adapters are distinct execution paths. A synthetic
   108 MiB transfer must finish with bounded windows and independent reopen/hash;
   report logical snapshots separately from measured memory and receiver storage.
3. **Rust asset/inventory codecs.** Validate versions/fields/limits, complete
   owner inventories, aliases, dtypes/shapes/layouts, byte and semantic identities,
   source references, and state invariants using bounded binary guest calls.
   Golden cross-language vectors cover chunk-size independence, malformed final
   windows, overflow, duplicate/missing/overlapping segments, and mutable sources.
4. **Aggregate planner and staged GPU ownership.** Derive actual budgets from
   receiving device limits and real layouts. Include reader/source backing,
   host/guest working buffers, resident owners, state, candidates, activations,
   scalar/readout staging, and driver/allocator unknowns. Upload into unpublished
   owners; commit the whole model only after every asset validates. Fail before
   allocation when a logical tensor exceeds an admitted binding/kernel limit.
5. **Streamed checkpoint and warm resume.** Capture one consistent epoch,
   write immutable state inventories, independently reopen, reserve old plus
   candidate state, and atomically swap owners. Prove cancellation, corruption,
   read failure, capacity failure, and device loss cannot publish mixed epochs
   or a partly restored model. Separately test cold resume; do not substitute it
   for warm failure atomicity.
6. **Complete hard model export/reload.** Reuse accepted SALT/typed model
   representations rather than inventing independent inference identities.
   Export every covered matrix and preserved tensor, exact aliases, config,
   graph, tokenizer, and coverage. Reopen and execute exported bytes on CPU and
   the actual browser path without latent/dense substitution.
7. **Language compiler, calibration, and inference.** Compile all SmolLM2
   layers and tying; bind pinned config/source/tokenizer, positions, masks, and
   loss. Implement actual declared calibration statistics and optimizer step.
   Version explicit readout/generation behavior, tie-breaking and finite-value
   semantics; isolate allowed result readback from hidden operator transfers.
8. **Installed archive and measured tutorial.** Run V1 and V2 from exact
   source-free tarballs; prove TypeScript/production bundling and native parity.
   Verify full inventories, checkpoint/export bytes, real token generation, and
   the frozen five-minute limit on declared reference hardware. Produce tables
   from admitted receipts, not estimates.
9. **Physical browser faults and transfer qualification.** Execute Chrome,
   Firefox, and physical macOS Safari on distinct declared lanes. Retain all
   canonical operation and new asset/lifecycle vectors, peak-memory measurements,
   six existing fault classes plus segment/source/epoch failures, and traces
   proving the declared resident path. Missing tooling/devices remain unknown.
10. **Independent review and activation.** Revalidate source/package/asset/
    workload bindings and reproduction on a second machine. Preserve the other
    nine full-release tracks; obtain human authorization before registry or
    public capability activation. No full-release completion is implied by
    finishing this browser plan alone.

## Current evidence and exclusions

V1 allocation-order repair `f0ff6883` preserves its 64 MiB frame and reduces
tested payload-sized copies. The retained SmolLM2 config yields a 108 MiB f32
embedding alone. Current embedding/ternary-matmul scheduling requires f32
weights, the guest has a 192 MiB ceiling, lifecycle requests use bounded JSON,
and the result surface contains only loss/receipt. These are actual software
constraints, not a reason to weaken the full-model goal.

The first candidate transfer module does not change the package export map,
wire versions, frozen vectors, or browser qualification schema. Synthetic byte
streams can validate transfer mechanics; they cannot prove tensor semantics,
physical GPU residency, real model quality, peak memory, or the tutorial gate.

## Cheap work before expensive compute

Complete schema/codecs, checked planners, source adapters, failure transactions,
compiler coverage, exact small-vector parity, and installed package tests first.
Use existing pinned model assets when authorized and available. Do not download
flagship weights, launch long fitting, reserve paid hardware, or infer physical
passes from fake adapters. Small real-model/physical runs come after their
software prerequisites; Qwen quality/runtime/reproduction remain separate gates.
