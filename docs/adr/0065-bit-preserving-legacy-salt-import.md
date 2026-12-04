# ADR 0065 — Bit-preserving legacy SALT tensor import

Status: **PROPOSED** (implementation candidate, 2026-10-11)

- Decider: Brian Lam; no new law/group admission or empirical clearance.
- Implements accepted ADR0044 D2/D3/D7/D13 and plan0055 migration prerequisites.

## Why this is needed before legacy retirement

Actual `quantize_ladder::pack_group_fits` rounds every plane independently:
`f16(anchor_f32 / 3^plane)`, with divisions in f64. The typed tied-F16 ladder
stores one rounded anchor and reconstructs other scales from it. Those stored
scale bits are not generally identical. Both interpretations are intentional;
neither existing numerical profile nor old artifact may be silently rewritten.
Legacy TSLT rows can also carry arbitrary independent plane/block scales.

## Candidate shared interface

Add one format-owned `import_salt_rows(rows, layout, limits)` importer, reusing
the actual TQ2_0 decoder and AdditiveTensor constructor. It accepts decoded
legacy SaltRows from the existing TSLB/TSLJ/progressive readers, not unchecked
container bytes, caller-supplied hashes, fitted dense approximations or another
quantizer. Caller-supplied layout must bind the container's actual basis; rows
alone contain no rotation metadata. This function cannot establish that binding
or authorize a model identity or level provenance.

Require the already admitted Group/Free/F16 law, uniform allocation, D2/B3 raw
payloads and G32/G128. A legacy 256-trit block's exact stored FP16 scale is
replicated across its smaller output scale groups, never refitted, ratio-derived
or rounded from another scale. Copy each logical trit exactly; canonical zero
block padding is checked and discarded. All rows must have identical positive
width and positive plane count within the existing per-law limit. Variable or
fully pruned rows need later per-tile import, not invented uniform padding.

Admit exact aggregate source bytes, output trits, scale values and logical owned
payload bytes with explicit caps and checked arithmetic before heap output
allocation. Validate every block with the shared decoder, rejecting invalid
trits, nonfinite/negative/negative-zero scales, malformed plane lengths and
nonzero unused padding. Identity and divisible Hadamard basis metadata are
retained; legacy tail-only rotation and SignedRht are not silently reinterpreted.
Output allocation is fallible. These bounds are not complete process RSS,
container parsing/security, streaming, device memory or model load admission.

## Verification and migration

Test the actual importer with real pack/read/expand paths for dense, progressive
and joint-coded legacy bundles; all currently admitted plane counts, G32/G128,
ragged logical widths, exact per-plane scales, zero blocks and divisible rotation.
Compare every logical trit and stored scale bit; compare original-basis decode
and new D2/B3 payload roundtrips without duplicating codecs, fitters or transforms.
An actual CLI ladder regression must show independent FP16 rounding is preserved
and differs from the tied-anchor interpretation for a fitted case. Invalid shapes,
limits, padding, codes, scales, unadmitted laws/groups/bases and mixed row plane
counts reject. Preserve previous artifacts and numerical outputs unchanged.

This is the tensor import prerequisite, not `tritium migrate` completion. The
model importer still must verify old container/model identities, preserve dense
norms/assets, record old IDs, label levels Imported/ImportedPrefixOf, write .trit
and re-open/re-verify it, with all committed fixtures and both known campaigns.
Imported data is never labeled Direct without a new source fit. New plane/group
admission requires the accepted reference/conformance gates, not this importer.

The same importer is the seam for later legacy model packaging and parity
checks; no duplicate compatibility tensor representation is introduced. Existing
legacy writers/readers and CLI defaults remain until those gates pass. Rollback
removes only this additive interface; no immutable artifacts or evidence change.
Full P3–P7, Qwen hybrid/MTP and Python/HF, SOTA/refinement, GPU/out-of-core,
physical quality/runtime/bytes/reproduction, portable/browser training, serving,
packaging/zoo/security/community and independent/human release gates remain open.

## Implementation candidate checkpoint

The owned five-path candidate at9e0ba136 implements the format-owned importer
and actual reader/codec/fitter regressions above. Focused tests completed with
three actual format passes and one actual CLI fitter pass. Broad candidate1
executed501 passing tests/15 explicit ignores across35 targets and preserved all
prior conversion/generation/quantize outputs, then strict Clippy failed its
fixed-size chunks_exact loops. The complete failed source/log/exit/custody remains
in legacy-salt-import-wip-20261011; no failed gate is relabeled green.

Candidate2 changes only three such loops to as_chunks and preserves the exact
decoder and numerical policy. Five-path candidate2 source archive SHA256:
`b30be5edb66906c56ae4bc2b4d5dc45acff2ee81316dc8954e32fb458c06edd4`.
Corrected scoped invocation `e202098a60e541bb925facb0b274c5bc` is confirmed live;
strict lint, full repeated tests/custody, docs and final source guards remain
pending. No committed/pushed importer, completed model migration or empirical
qualification is claimed. All full-release obligations above remain binding.

## Committed candidate and retained verifier timeout

Corrected scoped2 finished0:501 passing tests/15 declared ignores across35
targets, strict all-target format/CLI lint and docs, fmt/projection checks and
all three prior/failed-run output comparisons. Actual/archive log/exit and
complete custody were compared; unchanged source guards passed. Scoped log SHA256:
`1169d7d3e1e0eaecb95390f6bd675ca9a6a84eb44b9c76e66e52907f1bfcec21`.
Ordinary hooks committed exactly five files as
`aef8e3d3ada341cc16f1473ba4cd491a73890269`. Full source archive SHA256:
`8beef315e8134aa91326690b5f1dfda4eb0fcb8ae2f69f70b535b74c6b41cc9b`.

The separate verifier's first run b7c0cd4de9244159b037205f483e4485 executed
1637 passing tests/74 declared ignores across199 targets and matched all saved
outputs, then ended124 while the first120-second evidence command was still
compiling the CLI. The verifier itself had not executed; eleven log checks,
strict docs and canonical gates were not completed. Controller3fa80bb6 stopped
without publication. Actual/archive log/exit, all output custody and clean exact
source were checked after both handles became terminal. Failed exact log SHA256:
`948da7efcaae58f88ef75c4f0a2e39accb2a76e53649a02d0f68bf0924744c3d`.

Unchanged-source verifier2 aca25b573bc647fea21f64c8e39c20d2 and guarded
continuation e4febe1aa51f49aaa1680d20e908b10f are live. It separates a900-second
CLI prebuild from the unchanged120-second actual log commands; all semantic,
numerical, source/custody and canonical checks remain required. No frozen quality
or performance threshold changed. No importer push/full exact PASS is claimed.
The checked verifier remains frozen; the terminally handed-over writer is reused
on a separate branch for private PTQ failure diagnostics. Source/campaign/model
meaning and all full release obligations remain unchanged.

## Separate exact2 software verification closure

Invocation aca25b573bc647fea21f64c8e39c20d2 is now terminal0/MainPID0:
1637 tests passed with74 explicit ignores across199 targets; all three saved
output directories matched; all eleven real CLI ancestry/fit logs verified;
strict docs and canonical prepush completed. Actual/archive log/exit and all
complete custody directories were compared, and the unchanged source guards
passed. Exact2 log SHA256:
`d155d9e7cd238266a15e51a53f54d3073d160240b1ebb900c0eaefde1c88ce8d`.

Canonical prepush explicitly skipped actionlint because the detached PATH
omitted its installed location. That skip remains in the original log, not
relabelled a lint pass. A separate actual actionlint1.7.7 plus ShellCheck0.11.0
check passed on clean8ed89edd after proving its committed workflows tree equals
aef8's; source guards and tool hashes/versions are recorded. This is local
static workflow coverage, not native hosted CI, physical hardware or release
qualification. Normal importer publisher9980ed6b7b7a42f2ae3bea2867ceabdc and
controller e4febe1aa51f49aaa1680d20e908b10f finished0. Actual/archive terminal
log/exit comparisons passed, the importer source remains unchanged, and fresh
remote readback equalsaef8e3d3ada341cc16f1473ba4cd491a73890269. Publisher log
SHA256 `0c7dce13234eda1f0c079ff822384fdd9b55d2a1080688777342fd28483bc2e9`.
Same-source docs38175822451 and CPU smoke38175822361 completed successfully;
CI38175822438, wheels38175822380 and CodeQL38175822475 are still running.
The original exact1 timeout and all remaining migration/full-release gates stay
binding. ADR0066 records the next actual per-tile/partition blockers; it is a
proposed design, not implemented capability or an accepted profile.
