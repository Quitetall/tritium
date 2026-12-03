# ADR0070 — Backend-owned transactional DeltaNet recurrence

Status: PROPOSED (implementation candidate, 2026-10-12)

Implements a plan0055 P4/P5 prerequisite, not full resident graph qualification.

## Decision

Add a device-neutral DeltaNetGeometry and DeltaNetStep in tritium-spec, and an
optional TernaryBackend::resident_deltanet factory returning an owned
ResidentDeltaNet executor. None means unsupported geometry/backend; invalid
geometry and allocation/driver failures are errors, never silent host fallback.
Defaults remain unsupported. ResidentDeltaNet owns state, stream and kernel
lifetimes and exposes stage, step, staged read/write, infallible commit, geometry,
and backend-owner validation. Staging starts from committed state; an abandoned
stage is overwritten by the next stage. Commit swaps buffers without allocation
or driver work, preserving whole-model all-layer commit preflight.

The CUDA adapter relocates its existing implementation, not its arithmetic.
Keep existing concrete CUDA methods as compatibility adapters to that same
implementation, rejecting use through a different stream owner. The NN module
uses only the spec interface, without concrete CUDA state or backend downcasts,
and can execute any backend that explicitly provides this optional capability.
Host transcendentals and gated normalization, projection arithmetic and ordinary
host recurrence remain unchanged. This is not a full graph resident executor.

Keep TRITIUM_DELTANET_CUDA=0 as the compatibility host opt-out despite its legacy
name. After resident ownership is established, disabling it or changing backend
must error until cache reset: stale host state cannot be a fallback. On a late
host-to-resident transition, initialize the new owner's committed state from
the host committed recurrence before staging. Failed initialization does not
publish that owner. Reset drops the resident owner and clears the host cache.
Allocation/stage/step/read failures and downstream projection failures cannot
publish committed length/output or recurrent state. Retrying stages from the
last committed prefix. Ordinary execution does not read the full state back;
only explicitly requested observations do so.

## Verification and rollback

Test public mixer execution against an injected transactional adapter: dispatch
without CUDA features, owner mismatch, unsupported fallback, allocation/stage/
step/read failures, exact prefix rollback/retry, late host-state initialization,
observation selection and reset. This adapter is structural evidence only, not
numerical/GPU evidence. Existing host golden/text/MTP tests prove unchanged host
behavior. Compile CUDA wiring separately; actual physical device parity and the
plan0055 five-run <=2% median regression gate remain required, never inferred
from compile-only or synthetic checks. Whole-model cancellation/commit tests
remain applicable. No release receipt or hardware capability is approved here.

Rollback restores the NN concrete CUDA selection and old CUDA method ownership
without changing weights/formats. Existing public CUDA entrypoints survive this
candidate; final legacy retirement needs its owning migration gate. Remaining:
final shared weights/ArchitectureSpec/Executor, whole Qwen resident projections/
attention/MLP/KV/MTP, all surfaces and original v1.1 empirical/release gates.

## Implementation checkpoint — 2026-10-12

Code candidate 739d76b10d2536cb36ffce632dcceca137933b3b removes concrete CUDA
selection/types from the NN DeltaNet owner and implements the spec factory with
actual CUDA stream/function ownership and unchanged recurrent arithmetic.
CUDA checks kernel/device launch limits before allocation; driver/allocation
failure is never unsupported fallback. Late host prefix transfer, stream-owner
binding and transactional failure/retry are implemented, not only planned.

Frozen scoped checks passed 351 tests (zero failed/ignored), strict host and
toolkit-free CUDA all-target Clippy, docs, fmt, canonical precommit and source
guards. Physical CUDA parity/performance and the final resident graph remain
unverified. Normal code commit is local; full code pre-push validation/publication
remains owed. Detailed scope, failed command correction, invocation/source/log
identities and all ten remaining plan items are retained at
/home/brianklam/Projects/Tritium/archive/verification/backend-deltanet-wip-20261012/.
No qualification/owner authorization or v1.1 completion is implied.
