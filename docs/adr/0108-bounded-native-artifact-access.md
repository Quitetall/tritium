# Bounded native artifact access

Status: **PROPOSED** implementation candidate, 2026-10-21. Continues ADR0090,
ADR0099 and accepted ADR0044. No owner adoption or release qualification inferred.

The initial native owner receiver materialized the whole package for verification,
export and level access, and rejected metadata-only shells because it reused
producer materialization checks. Level sessions retained a frozen byte image.
These are separate
load-memory costs; neither is represented by the native tensor payload budget.

First, admit metadata-only persistent tensor slots when loading a model shell,
without admitting them as conversion or calibration source data. Reuse the same
owner/alias/dtype/shape/catalog checks with materialization required by default
for producers. A loaded model must have actual CPU state from the package; a
caller shell is not source evidence. Nonpersistent buffers must already be
materialized on CPU, or loading must reject before publishing an executable
model. Do not invent derived buffer values, accept a different graph contract,
or turn meta storage into observed tensor bytes. Preserve explicit inplace,
source-shell rollback, tied owners and inference-only execution.

The source-lifetime decision for payload access is pending. The recommended
second stage retains the current snapshot default and adds explicit file-backed
access, using one retained file descriptor and the existing seek reader. The
caller must keep its source unchanged while the level is open; range reads and
terminal verification reject mutation, truncation or growth. Current byte-image
sessions remain independent of later external writes. A private disk snapshot
is the alternative: it preserves snapshot semantics with bounded RAM, but adds
a complete package copy, disk occupancy and load I/O. Do not silently change the
existing lifetime contract or infer that mmap is an immutable snapshot.

Both storage adapters must share one engine-owned fit-log binding checker over
the existing typed model reader. Keep manifest, complete inventory, semantic
digests, source/fit ancestry, PackageId and original evidence-root checks in
Rust. File-backed access must not duplicate validation in Python, manufacture
SealedEvidence from reopened JSONL, bypass native capability/budget admission,
or reconstruct dense selected weights. Metadata and log allocations remain
separately bounded; bounded payload windows are not a whole-process RSS claim.
Export must preserve exact original package/log bytes through the existing
no-clobber publication module and stage private effects until final verification.

Metadata reopen and verification can use seek-backed admission independently
of the retained-session choice: those operations return identities, not a source
snapshot. Add engine::open_model_reader_with_fit_log over Read + Seek and the
existing read limits, sharing one private manifest/semantic binding walk with
the byte adapter. Preserve typed reader failures in QuantEngineError::ModelRead.
The Python receiver keeps its existing package/evidence ceilings, fresh original
file checks, identity comparisons and return types. Metadata limits derive from
the existing package ceiling rather than adding an undocumented smaller cap.
Transient asset and dense-preserved tensor extraction may use the same admitted
reader independently of retained-session lifetime. Admit the requested length
before allocating only its result buffer, use the existing checked visitors,
and finish complete source verification before exposing bytes to Python. Selected
additive tensors remain outside the dense-preserved interface. Retained levels
keep their byte-image path until the source-lifetime choice is resolved. A
constrained-child allocation fixture is software evidence, not physical RSS or a
checkpoint-scale fit claim.

Exact export may likewise advance without choosing a retained-session lifetime.
Add visit_package to the existing package and typed model seek readers: fixed-size chunks,
exact PackageId on the bytes actually visited, length checks and terminal source
verification. Visitor effects stay private until success. The directory sink
admits the original canonical JSONL and expected PackageId before creating the
destination through DirectoryTensorSink::publish_verified_model_reader, copies
into its existing pending file, checks that pending file
through the same typed reader/log checker, and verifies the retained original
again before the existing no-clobber commit. Preserve original visitor/source
errors through QuantEngineError::ModelVisit and preserve post-commit warnings;
do not manufacture a SealedEvidence or normalize
the original log. This is not an atomic snapshot against external writers or a
power-loss/security qualification.

Implementation order is metadata-only shell loading, shared reader/log admission,
bounded metadata reopen and verification, transient bounded payload access and
streaming export, then retained level access under the selected lifetime contract.
Prove CPU/meta-shell output and alias
parity, producer meta rejection, nonpersistent-state refusal, rollback, both
storage adapters' parity, changed-source/fault/no-clobber cases and bounded-read
fixtures at the public interfaces. Real checkpoint-scale RSS, load latency,
hardware, quality, security and independent release gates remain separate.

Native-owner post-PTQ refinement is also missing: the current public refiner
accepts generic conversion/refinement parents, not NativeModelConversion.
This access work does not add a second fitter or bridge through legacy dense
state. Native refinement needs its own Rust-owned recipe/ancestry contract and
immutable child materialization before it can close that release obligation.

Rollback removes additive shell/storage adapters while retaining existing
snapshot loading and leaving immutable packages and evidence unchanged.

Implementation candidates: public source `40a8c599` adds metadata-only shell
loading and producer/consumer validation separation. Source `e87edfb2` adds shared
seek-reader/fit-log admission and uses it for transient native metadata reopen
and verification. Source `c3c9d1bd` adds bounded transient asset/dense-preserved
reads and exact seek-backed export through checked package visitors and the
existing no-clobber publisher. Bounded retained level access and native-owner
refinement remain unimplemented here; existing byte-image level sessions are
unchanged. The source-lifetime choice is still pending; these
source pointers do not record owner adoption or empirical release acceptance.
