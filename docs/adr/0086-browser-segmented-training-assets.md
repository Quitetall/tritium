# Browser training with segmented assets and atomic lifecycle state

> **Amended by [ADR 0178](./0178-cuda-only-v11-release-scope.md) (decided 2026-11-19, recorded 2026-12-09):**
> browser WebGPU training is deferred from v1.1. The physical Chrome, Firefox and macOS
> Safari requirements below do not gate v1.1; they apply if this proposal is accepted for
> the release in which the browser lane returns (ADR 0178 D4). The text below is unchanged.

Status: **PROPOSED** (2026-10-14). Decider: Brian Lam. No owner acceptance,
public activation, empirical clearance, or new model-support claim is recorded.
Extends ADR 0033 and plans 0049/0050; follows ADR 0085's distinction between
source bytes, working storage, resident state, and measured physical memory.
Execution plan: [0058](../plans/0058-browser-full-model-assets.md).

The compiled browser product currently cannot initialize the complete pinned
SmolLM2-135M graph through V1: its f32 embedding is 108 MiB, while `TRWEBP1`
admits at most 64 MiB for the entire initializer. Enlarging that constant would
leave the 8 MiB JSON/lifecycle limits, 192 MiB WASM memory ceiling, monolithic
checkpoint/export, loss-only result interface, and absent language compiler
unresolved. Propose versioned model assets and lifecycle state, preserving V1
and its tests, rather than treating a block-level demonstration as the full
model tutorial required by ADR 0033.

## Proposed decision

### Keep one session interface and separate data from control

Add explicitly versioned model/config/session capability profiles. Existing V1
objects, operation IDs, numerical vectors, errors, and limits remain unchanged.
Unknown versions continue to fail; no implicit V1-to-V2 conversion occurs.
Keep preparation, training, checkpoint/resume, export, and disposal behind the
session module. Callers do not manage GPU owner lifetimes, hashing loops,
temporary checkpoints, or per-operation WASM dispatch.

V2 refers to immutable **training assets**, each carrying one tensor owner's
initial or checkpoint state. An **asset inventory** binds recipe identity,
owner/alias mapping, dtype, shape, representation, exact byte length, asset
identity, optimizer layout, and completed step. Aliases reference one owner;
they never upload, checkpoint, or update duplicate copies. Stored-byte identity
is not semantic tensor identity, model authenticity, or a qualification receipt.
Reuse `.trit`/SALT identities and typed metadata where their semantics match;
do not introduce incompatible spelling for existing model blobs.

Inventory encoding and validation belong to a Rust-owned typed profile with
derived schemas and golden vectors. Its exact byte specification is a required
implementation slice, not invented by the internal streaming helper. Reject
duplicates, unknown fields/versions, overflow, unsafe asset references, gaps,
overlap, role/shape drift, and incomplete owner inventories before persistent
receiver allocation. Initial values and state-layout invariants remain subject
to canonical validation before publication.

### Stream assets into unpublished owners

Use an immutable reader seam shared by memory/Blob and retained file or explicitly
authorized HTTP-range adapters. Readers must return exactly requested windows,
bind source identity, enforce their own I/O deadlines, and expose actual working
costs. A caller callback or a digest is not proof of an atomic writer snapshot.
Source-adapter capability, revision/range checks, final source verification, and
custody remain distinct obligations.

A transfer window is transient; it is not a stored model shard or a new tensor
owner. Reserve source, host, and receiver working storage before allocation.
Copy raw window bytes into a bounded owner before hashing/staging, ignoring
caller iterators and forged length properties. Whole-asset byte identity must
match before sealing. If per-window stored identities are declared, validate
them too; do not call a provisional chunk verified merely because it was read.

The initial binary-control candidate uses windows no larger than 8 MiB,
separate small metadata, and the existing bounded WASM guest. Do not encode
millions of lanes into JSON or concatenate the asset for validation. Exact
window/metadata limits need acceptance and conformance vectors. A segment
reader does not bypass GPU `maxBufferSize`, storage-binding, workgroup, u32 ABI,
or planner limits; oversized logical owners require explicit kernel/storage
support, not silent splitting or host emulation.

```text
declared inventory -> capacity/shape admission -> private owner staging
                   -> complete value/identity verification -> session commit
```

Successful individual asset transfer is not successful model preparation.
Publish the session only after every owner, alias, recipe, source, and state
invariant has passed. Failures discard unpublished owners and keep unknown
cleanup/device status explicit.

### Budget preparation and warm resume separately

Account source backing and reader buffers, decoded/staged windows, metadata,
WASM buffers, GPU parameters/gradients/optimizer state, candidates, activations,
loss/readout buffers, transfers, and retained snapshots. Reuse the receiving
adapter's real planners; unknown costs are not zero. Logical maxima are not
physical RAM/VRAM qualification, and browser/runtime/driver overhead needs
independent measurements.

Warm resume must preserve the last committed owners until a complete candidate
can be installed. Admit old state plus candidate state and workspaces up front;
if both cannot fit, return capacity before mutation. Cancellation or transport
failure cannot leave half-restored live parameters. Device loss remains terminal.
Cold preparation of a new session is a distinct operation, not evidence that
failure-atomic warm resume works. A receiver's seal/publish operation must be
atomic and have an explicit commit point; cancellation after that point does
not turn committed success into an advertised rollback.

### Stream checkpoints and complete model exports

A V2 training snapshot contains all required parameter and optimizer planes,
aliases, recipe, exact step, and state identity. Snapshot capture holds a
consistent execution epoch; it cannot mix planes from different steps.
Checkpoint/resume must use bounded canonical Rust codecs and independently
reopen the complete inventory. An on-disk bundle is not a new monolithic
JavaScript array. Failed writes leave no published checkpoint root.

Hard export must produce a complete model inventory with all covered matrices,
preserved tensors, graph/config/tokenizer assets, and exact coverage. SALT
per-tensor codecs and limits are retained or explicitly versioned. A matrix
package, checkpoint, partial block, or opaque collection of files is not a
complete language model. Strict reload and generation must use the exported
bytes, not retained latent weights or a dense fallback.

### Add real language compilation, calibration, and explicit readout

Compile the pinned SmolLM2 architecture into the supported operation inventory,
including embedding/head tying, every transformer block, masks, positions,
loss, and selected optimizer ownership. Bind the graph to exact source/config
and tokenizer identities; reject unsupported features rather than omitting them.
No arbitrary JavaScript autograd frontend is introduced.

The full pipeline needs an explicit calibration result and inference readout,
not just a scalar training loss. Public calibration boundaries may return
declared final statistics; individual operators cannot stage hidden tensor
readbacks. Inference must expose measured result readbacks and leave committed
training state/step unchanged. A GPU token-reduction readout is a candidate,
not an existing frozen Tape operation: specify and qualify it separately before
claiming it. Tokenization/control work in WASM is not hidden tensor arithmetic.
Training remains resident between explicit public boundaries.

### Preserve qualification scope

Do not reuse V1 browser receipts to qualify V2 assets or model-scale behavior.
Version the evidence profile explicitly while preserving the existing V1
validator. Required evidence includes full SmolLM2 load, one actual PTQ
calibration slice and conversion, QAT step, consistent checkpoint, failure-atomic
resume, complete hard export/reload, real generation, exact coverage, source and
artifact identities, declared limits, physical memory, and five-minute timing
excluding the first download. CPU numerical reference and canonical codec parity
remain mandatory; frozen tolerances are not relaxed.

Chrome, Firefox, and physical macOS Safari must run candidate bytes on admitted
physical devices, all existing manifest vectors and new transport/lifecycle
vectors, cancellation/loss/memory/identity faults, and transfer traces. Bounded
WASM fallback may refuse model-scale workloads; it must still pass its declared
vectors and never claim WebGPU execution. Missing hardware and measurements
remain unknown. This ADR does not require browser Qwen-27B QAT or remove any
native Qwen language/MTP, SOTA, serving, or release obligation.

## Alternatives and consequences

- **Raise V1 limits:** rejected. It breaks the frozen contract, does not address
  data/control duplication or missing generation, and creates larger hidden
  allocation peaks.
- **Large monolithic V2:** simpler initial plumbing, but retains whole-buffer
  duplication and ties usable model size to guest/host allocation ceilings.
  It is not the preferred direction for portable or out-of-core infrastructure.
- **Block-only or server-side browser demo:** useful diagnostics, but does not
  meet the complete browser pipeline or physical WebGPU gate.
- **Segmented V2:** preferred proposal. It localizes streaming, validation,
  ownership, and atomic publication behind the session module, at the cost of
  source adapters, new codecs, workspace accounting, language compilation, and
  larger failure-test matrices. It does not reduce resident training state by
  itself or make every device support every model.

## Migration and rollback

Owner acceptance and a frozen specification precede public V2 enablement.
Implement candidates under private/experimental seams without adding V2 to
the shipped exports or activation registry. Keep V1 corpus/archives/validators
unchanged and replay both versions independently. Migrations bind old and new
identities explicitly; no receipt or old artifact is rewritten. Rollback
disables V2 capability/entry points, discards unpublished state, and restores
V1 operation without reinterpretation of V2 inputs. Public release still needs
all independent gates and explicit human authorization.

## First implementation candidate

The private `asset-transfer.ts` module is a bounded whole-asset byte transfer
with explicit reader and staged receiver seams. It verifies exact windows and
whole BLAKE3 identity, uses one owned snapshot per window, aborts unpublished
state on failure/cancellation, and seals only at its commit point. It is not
a V2 wire profile, Rust tensor validator, GPU receiver, session-wide transaction,
model loader, or physical-memory receipt. Its tests and larger-than-V1 synthetic
transfer demonstrate that primitive only; they cannot clear the full-model gate.
