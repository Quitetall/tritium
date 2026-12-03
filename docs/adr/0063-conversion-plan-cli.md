# ADR 0063 — Typed model conversion filesystem adapter

Status: **PROPOSED** (implementation candidate, 2026-10-11)

- Decider: Brian Lam; no profile freeze or empirical/release clearance.
- Implements ADR0044 D1/D11/D12 and ADR0062. Inspected source: da4e68c2.

## Decision candidate

Add explicit typed-plan modes to the existing `tritium convert` command:
`--plan` accepts the existing Rust QuantPlan JSON projection;
`--calibrated-plan` accepts the existing Rust CalibratedQuantPlan JSON projection.
They are mutually exclusive with one another and with legacy `--model` and all
legacy recipe flags. No CLI-owned wire request/schema or numerical pipeline.
Neither mode silently selects another plan class, metric or fitting fallback.

Both modes require an explicit `--conversion-run-id`, one or more
`--source-shard` paths and the existing `--out` directory. Repeated
`--asset NAME=PATH`, `--input-gram NAME=PATH`, and
`--calibration-cache NAME=PATH` bind actual filesystem inputs to logical names.
Names are not interpreted as filesystem paths. Duplicate names, missing/extra
assets, raw Grams or caches reject before publication. Existing seekable
SafeTensorsWeightSource handles all shard metadata/raw tensor reads; no second
HF/safetensors parser. Existing TritCalibrationSource verifies actual cache
bindings. Existing DirectoryTensorSink publishes model.trit + evidence.jsonl
without replacing existing data. All numerical fitting, original identities,
typed event validation, package validation and publication remain Engine-owned.

Read the typed plan with an explicit positive `--max-plan-bytes` limit (default
16MiB). Load original assets within the plan's aggregate asset limit. Plain
input Gram files are exact row-major little-endian f64 bits, with exact square
shape and the selected direct request's metric limit; the actual controller
checks their requested content identity. Raw Grams are read only on the actual
engine's input_gram request; the adapter does not retain all square Grams.
File reads require regular files,
admit metadata length before allocation and reject truncation/growth. These
are logical/file-byte checks, not complete retained-process RSS, frozen-source
security, immutable HF identity, bounded solver allocation or out-of-core work.

The mandatory conversion log is sealed by the actual engine using the explicit
conversion run id. Global `--evidence` controls the existing separate CLI command
summary; it cannot disable the package's fit log. The outer command summary and
conversion log are distinct runs/roots, not a combined provenance tree. A stable
conversion run id plus unchanged inputs/plan/threading makes the engine's existing
deterministic behavior accessible; no cross-backend determinism is claimed.
Stdout is a human JSON summary of actual published identities and warnings,
not a receipt, qualification verdict or replacement for the sealed log.

## Rollout and verification

This is a real source/cache/sink adapter and prerequisite to P3 migration, not
completion of model-aware legacy convert/quantize/Qwen/Python/HF migration.
Legacy command defaults and execution remain unchanged. In particular the
paired salience fold (projection/norm and down-input/up-output), original to
derived source provenance, tied head/gather, ragged basis/scale behavior,
singular-metric fallback and all recipe modes remain migration obligations.
Do not map those transformations onto KeepDense or fabricate original identity.

Test through the actual command binary on real local safetensors shards and
real .trit calibration caches; compare output package/log bytes with an actual
Engine invocation, replay with the CLI verifier and inspect dense/output identity.
Exercise both typed classes, F16/BF16/F32, mixed dense/fitted tensors, explicit
raw-Gram input, deterministic repeated runs, wrong plans/bindings/inventories,
duplicate/missing files, unknown JSON fields, resource limits and existing output.
Reject legacy flag mixing at parse time. Narrow tests, strict lint/drift and
exact committed canonical gates precede normal publication. No real-Qwen/GPU/
quality/performance clearance follows from toy software fixtures.

Rollback removes only the additive mode; immutable old/new artifacts and evidence
are not rewritten. Retire legacy producers only after all committed fixtures
and both known campaigns retain their numerical/artifact/receipt meaning.
All full v1.1 profile/projection, SOTA/refinement, full memory, GPU/out-of-core,
native/resident/hybrid/MTP, physical backend/browser/training/serving/security,
official Qwen quality/runtime/bytes/reproduction, release packaging/model-zoo/
community and independent/human activation gates remain required.

## Implementation checkpoint

Owned codex/conversion-plan-cli candidate at parentda4 implements the actual
command adapter, both existing typed requests, exact filesystem bindings,
lazy raw-Gram source, existing .trit cache/source/sink integration and actual
published identity/warning rendering. Cargo.lock adds only the CLI's schema
dependency; no shared wire type/projection/numerical implementation changed.
Legacy recipe mixing is rejected, including explicit default-valued overrides.

Initial compile failure (private identity fields), parser failure (plain plan
plus calibration cache), fixture verifier signature failure and strict
chunks_exact_to_as_chunks lint are preserved under
/home/brianklam/Projects/Tritium/archive/verification/conversion-plan-cli-wip-20261011.
Scoped4 passed the parser plus all4 actual command tests before its lint failure.
Both plan classes and all3 original precisions compare complete package/log
bytes with actual engine invocations. Repeated run IDs reproduce plain bytes;
raw-Gram swaps, foreign calibrated source, corrupt/missing cache, bad file/plan/
inventory/bounds and no-clobber cases reject without replacing/publishing data.
Command deadlines use portable standard-library child wait/kill, not GNU timeout.

Corrected scoped5 ad72aa5235764a28a303ac3fa6a7780f is terminal exit0: parser
and all4 command tests, strict all-target CLI Clippy and fmt pass. Complete
passing source/control/log/exit is archived. Candidate
5093e234f7c3146d4b9055f4dbf435a52c56e0df is committed with ordinary hooks;
the owned writer is clean. Its exact committed CLI/canonical verifier is terminal
in tritium-conversion-plan-cli-exact-20261011, invocation
3f0e015f326349c4a401803f3f239083, exit0: 69 CLI/command tests passed, one
declared ignore; canonical fmt/drift/bare-metal/default and check-only all-feature
Clippy/Windows GNU/actionlint passed. ShellCheck remains unavailable/warned.
Normal hook-enabled public push cbcd4017e974428b8a0ef2cd50ded897 is terminal
exit0 with exact remote5093 and clean source guards. Exact source/controls/
terminal log/exit are archived under conversion-plan-cli-5093e234-20261011.
Hosted CI38118636184 is terminal FAILURE: native Windows strict Clippy reported
large_enum_variant for inline flattened PlanArgs. Actual Windows GNU CLI Clippy
reproduced the same failure on clean5093. Docs/CPU smoke passed separately;
do not promote this source to hosted software green.

### Windows lint repair amendment

Box the flattened CLI PlanArgs to reduce platform-dependent Command layout,
without changing flags, parser rules or numerical/package semantics. Strengthen
the existing non-Unix canonical cross-check from cargo check to strict workspace
Windows GNU Clippy (same target, Python exclusion and explicit missing-tool skips).
This does not link/run Windows or replace native hosted CI; it catches the
actual Windows-layout lint that plain cross-check omitted. No lint allowance,
gate weakening or hidden skip is admitted. Narrow Linux CLI tests/lint and actual
Windows GNU lint precede exact-commit canonical checks and normal publication.
Candidate work is isolated in the existing owned calibration-core checkout;
paired-fold WIP/foreign main/research edits remain separate and preserved.

Repair scoped69c768d6286d4dd7888316d3a8b7092f is terminal exit0: all69 CLI/
command tests passed, one declared ignore, strict Linux and Windows GNU CLI
Clippy, fmt/shell syntax and final source/HEAD guards passed. Ordinary commit
b4d4ef282f17ec37127543552c8790ca35a0f2a7 is clean; exact CLI/canonical
verification ceffe0c7539c41fe9435c8aca80a12f6 is terminal exit0:69 tests,
one ignore and full canonical checks including actual Windows GNU workspace
Clippy passed; ShellCheck remains unavailable/warned. Exact source,
scoped terminal controls/log/exit and prepared push controls are archived under
cli-windows-size-b4d4ef28-20261011. Normal hooked push
7cbc390d15e64e6085ca92edab88982f is terminal exit0 with exact remoteb4d4ef28
and clean source guards. Push log/exit are archived/byte-compared; repair-native
hosted CI remains pending. No lint was suppressed, old failed CI stays failed.
No model-aware legacy conversion, other surface migration, complete RSS,
original-source lock/teacher-recipe truth or empirical gate is claimed.

### Native hosted parity diagnosis

Hosted b4d CI38120324242 is terminal failure: Linux/macOS/Windows strict
workspace Clippy all passed, including the repaired native Windows layout.
All three OS jobs then failed the same three actual conversion parity tests
at complete package-byte equality. Preserve this failure; the lint repair
does not establish an all-green hosted source.

Unchanged local690 source passes all4 command tests with a two-thread parent
pool (invocation8a294ba33ebc4720a2fed3472ba055a1, exit0). Changing only that
parent pool to three threads reproduces all3 failures. The CLI child was
hardcoded to two threads, while the reference fitting call uses the actual
parent pool. Both fit event classes intentionally bind actual rayon_threads,
so mismatched execution context must yield different log/package identities.

Candidate repair changes the test adapter only: use the actual reference
pool size for the child, including installed local pools. Preserve complete
package and JSONL equality, thread provenance and all production numerical
code. A new regression calls the actual plain/calibrated/raw-Gram fixtures
under both one- and three-thread pools. A first short post-change command
ended without a test result while contending for the shared build cache;
it is incomplete, not a passing check. Scoped source-guarded invocation
dfe96d5fdbf64908b3b0a107bfa76872 is terminal exit0 with the same existing cache,
three parent threads:all5 command tests, strict all-target CLI lint, formatting
and final diff/HEAD guards pass. Exact-commit/hosted checks and ordinary
publication remain required.

Original public hosted logs/results, unchanged local pass, three-thread
failure and diagnosis are retained in
`/home/brianklam/Projects/Tritium/archive/verification/cli-parity-20261011`.
This does not complete P3 migration, any phase, or any empirical release gate.

### Split Cargo build-directory test adapter amendment

The workstation's normal Cargo policy separates intermediate test executables
under /mnt/4tb/build/cargo/{workspace-path-hash} from finished project/target
binaries. The actual generated-directory dispatch tests guessed the CLI binary
by walking current_exe out of deps, and therefore failed immediately with OS
NotFound under that policy. The ladder/convert roundtrip helpers made the same
assumption. Use Cargo's CARGO_BIN_EXE_tritium in these three test adapters, as
the actual typed conversion command tests already do. This changes no production
command, model/numerical/wire contract, package comparison or test deadline.
Run the actual three integration targets under normal split build-dir, preserve
their explicit real-model ignores, then rerun exact committed combined/canonical
checks. Do not force checkouts to share intermediate directories or fabricate a
binary symlink to hide the layout bug. Native hosted/empirical gates remain separate.

The helper repair is ordinary committed201a0ab9fa53e0b434ff117f95f9c1e7b67ac93c
in a clean owned checkout. Invocationdf7c6e2ebf7a47a2af295b9337fd361f is terminal0:
the three actual targets passed5 tests with8 declared real-model ignores, strict
all-target CLI Clippy/fmt/diff and parent guards passed. Scoped logSHA256
7623def28723065e857b388e14e69eb7ce3b4fe9a3ef1c9b5d5d427978c00e47.
This repairs the executed path lookup failure, not any model/runtime qualification;
the combined exact committed canonical verification and ordinary push remain next.

## Next surface amendment — shared typed `quantize` receiver

Expose the existing plain, calibrated and original-captured model-plan receiver
through `tritium quantize` as the next P3 surface step. Flatten the same boxed
PlanArgs and call the same filesystem adapter/Engine/sink used by `convert`;
do not add a quantize-specific plan, inventory parser, numerical controller,
identity routine, manifest writer or fit recorder. The explicit typed flags and
their meaning stay identical, including `--conversion-run-id`, limits, actual
shards/assets/Grams/caches and mandatory stage/log/limits inputs. Typed `--output`
(alias `--out`) is a new directory holding model.trit and sealed evidence.jsonl,
not a legacy bundle file. Outer CLI lifecycle evidence names `quantize`; it does
not replace, merge with or disable the actual engine's mandatory conversion log.

Legacy `quantize --input`/`--model` retains the existing SALT geometric/ITF
defaults and behavior. A typed plan rejects every explicitly supplied legacy
recipe option, including default-valued overrides (`--format sidecar`,
`--sensitivity uniform`, `--ladder geometric`, planes/group/grid) and source
aliases. Plain/calibrated requests remain mutually exclusive; staged inputs
still require a calibrated request and reject raw sources/Grams/assets. Partial
typed bindings and mode-only flags outside the receiver reject at parse time.
The command must not reinterpret legacy output paths, silently create a plan,
infer an architecture or claim the legacy geometric/ITF fitter is bit-equivalent
to a different admitted direct-fit profile.

Keep the existing conversion fixtures and saved bytes unchanged. New actual
command tests share their real raw sources, caches, original-captured graph
fixture and common engine oracle; compare full C and fit-log bytes across both
commands and the library under actual distinct Rayon pools. Cover all original
precisions, explicit raw-Gram binding, native tokenizer/decode through the
already admitted C, parser mixing, missing/corrupt/foreign inventory and limits,
and no overwrite after failure. No copied fitting or graph formula in tests.
Keep all legacy ladder/convert/generate tests and their explicit model ignores.

This makes another real entrypoint use the deep production module, not full
legacy retirement or a completed P3 gate. Legacy recipe dual-writing/numerical
parity, Qwen hybrid/MTP and Python/HF migration, both historical campaign
migrations and every full v1.1 empirical/human release gate remain required.
Rollback removes this explicit receiver only, preserving all immutable artifacts
and old CLI behavior. No public profile freeze or release activation is implied.

### Shared typed quantize committed candidate

Scoped candidate3 executed117 passing tests,10 explicit ignores across15 CLI
targets, strict all-target Clippy/docs, fmt/projection drift, prior conversion/
generation input/output byte comparisons, three-way convert/quantize/Engine C
and sealed fit-log equality, and three canonical CLI log verifications. Actual
terminal/archive log/exit and all three complete custody directories were compared;
candidate source hashes and archive remain identical. Scoped log SHA256:
`d2d5fafa5cfd52979e959b69f68ad6b4ef89f9c77dc13af2f6235cd64c5f4959`.

An initial new fixture failed compilation because CalibrationCache is not Clone;
another failed an incorrect changed-source negative expectation. Actual narrow
reproduction and source inspection distinguish a plain plan's source interpretation
from a calibrated plan's frozen original_source. Corrected regressions prove
changed plain bytes produce distinct source/C/log identities and both commands
match the actual new engine output, while frozen calibrated source substitution
rejects and the old C stays unchanged. No production policy was relaxed. Both
failed sources/logs and the corrected focused pass are durably preserved.

Ordinary hooks committed exactly six owned files as
`9e0ba1360413a31061064a7e1826652c31076753`; the writer is clean.
Committed source archive SHA256:
`02af46d26b13cf037bef217a81a6e1269220ae947ee7cea62280ca151b653278`.
Guarded normal handover confirmed the preceding publisher/verifier stopped and
the expected remote b788, then fast-forwarded the clean separate verifier.
Exact invocation `ea67e7dda5e245579030b2f15df252b8` and guarded publication
invocation `b5be04d515fb4d5b9479bae86d592be0` are confirmed live; no exact PASS
or pushed status is yet claimed. Source/controls/logs/actual cold inputs are in
`~/Projects/Tritium/archive/verification/quantize-plan-cli-wip-20261011`.
Full legacy recipe/receipt parity, Qwen/Python/HF and both campaign migrations,
all P3/full v1.1 physical and independent/human gates remain required.

### Shared typed quantize exact and ordinary publication closure

Exact invocation `ea67e7dda5e245579030b2f15df252b8` finished0:1633 passing
tests,74 declared ignores across198 targets, eleven canonical ancestry/fit log
verifications, strict docs and full canonical prepush. Actual/archive terminal
log/exit and all three complete custody directories were compared against the
unchanged scoped3 results and exact outputs. Exact log SHA256:
`b93393c8615291d5e6945874e236fb3f92389c17630485ad11b937e228a9de3b`.
Normal hook-enabled publication `b5be04d515fb4d5b9479bae86d592be0` finished0;
actual/archive publisher log/exit and clean verifier/source hashes were checked,
and fresh remote readback equals9e0ba136. Publisher log SHA256:
`b007e5428f46adb405dafa5da8bd19a161a2b747ad4bfd11f28d3bc3be64c137`.

Same-source docs38171255278 passed. CI38171255304, wheels38171255332,
CPU smoke38171255290 and CodeQL38171255347 were still running at inspection.
No full P3 migration, actual Qwen model, physical GPU/backend, quality/runtime/
memory, security, independent empirical or public release clearance is inferred.
The owned writer has advanced to a separate branch for ADR0065's bit-preserving
legacy tensor import prerequisite; the committed predecessor remains immutable.

### Same-source hosted closure: public PTQ performance failure retained

At9e0ba136, CI38171255304, docs38171255278, CPU smoke38171255290 and
CodeQL38171255347 completed successfully. Wheels38171255332 failed its installed
wheel's actual `python -m unittest scripts.tests.test_ptq_parallelism -v` gate:
`AssertionError: 1.418898601087588 not greater than or equal to 1.5 : public convert speedup with four Rayon threads was only 1.42x`.
The serial and parallel actual fitted digests matched
`78154db0ec95e67aa646ffb4642c271462903c37de46977c3fa92182a91c1efb`.
Serial/parallel total wall times were1.582/1.115s, native wall times1.520/0.605s,
and outside-native wall times0.062/0.510s. These observations locate this failure's
largest extra wall interval outside the native fitter; they do not establish its
cause. Incomplete cgroup observations remain incomplete, not proof of capacity.

The exact failed-step log is durably retained in quantize-plan-cli-wip-20261011
as hosted-wheels-38171255332-failure.log, SHA256
`49f4e116fbd161a7418ca57b5ec064d074638a7f72bf11947f266d892bdc4e96`.
The actual same-source Linux wheel was recovered from artifact11713283539;
its bytes match the accompanying receipt SHA256
`e9b5f3f09f7b22ed9c348311599d80dd48b0935f6910adfb50ded2e91176abd9`.
The initial isolated local probe explicitly skipped because its venv could not
see Torch. It is retained as a skip, not a pass. After correcting only the owned
venv's system-site access, the same source/RECORD-checked installed-wheel test
completed exit0 with one actual pass (exec session23980):4.64x, same fitted
digest. It used Python3.14.7/Torch2.11.0+cu130 rather than hosted Python3.13.16/
Torch2.11.0+cpu. Local serial/parallel outside-native times1.989/0.085s and
observed host I/O pressure make this unsuitable as a stable qualification or
an explanation of the hosted failure. Local probe2 log SHA256:
`3ce986802187958902a779edf0c3addab27fa69ed412400ee9f2bc277812fb63`.
The exact remote symptom was not reproduced locally, so no causal hypothesis
or production repair is asserted. The1.5x gate is unchanged and no hosted rerun
was requested. Earlier failures and all full-release obligations remain.

### Failure-profiling diagnostic candidate checkpoint

The isolated writer at parentaef8 now has private benchmark diagnostics: only
an actual failed unprofiled speedup starts separate one-/four-thread cProfile
children on the same installed public convert path. Source/RECORD, algorithm,
native coverage, fitted trit/scale digest and MSE must match before bounded,
path-stripped diagnostic-only profiles are printed. Ambient profiling is removed
from the qualifying pair; neither diagnostic times nor errors replace its1.5x
verdict. Exceptions emit only an unknown marker and type, not private messages.

The expanded control suite passed25 cases in35.341s (session96396, exit0).
These are provenance/control tests, including actual cProfile formatting, not
native performance qualification. Two exact9e0-wheel attempts ended1 when a
child exceeded the unchanged90-second deadline; both empty outputs and complete
failure logs remain. The second actual handle41369 is terminal, and source
guards were checked afterward. No profiler/custody pass, hosted reproduction,
timeout cause or production repair is inferred. Second log SHA256:
`5e564fb79766938828007a303a6e437bdc90e587e061fad140796fef204c5a64`.
Three-file candidate archive SHA256:
`b9f0a7b8e797a57396492d4bb52ad9d123ffd028b9ee7405cce8dc5af73d2c21`.
Scoped checks are running; no diagnostic commit or push is yet claimed.
Source/controls/results are in ptq-failure-profiling-wip-20261011. Actual hosted
failure profiling, reproduction/minimization and repair remain next, alongside
all original P3/full-release obligations above. No frozen gate is weakened.

### Diagnostic software candidate saved

Scoped1 (exec73800) ended0:25 controls passed in55.638s, Python compilation,
fmt, diff and unchanged candidate guards passed. Log SHA256:
`7fd7e9866419d17a6f1d8c4a6672a5b76a55e0ae824537beb5722efc3fd255c1`.
Ordinary hooks committed exactly the three owned files as
`8ed89edd5d452180f96557803f2849f7e03a390a`; writer clean. Full source SHA256:
`f5f0a168ef13f178d89341097834b958322783c242b13a2eb3a647befea5c29e`.
The first guarded handover b7b5c35b12834e1b9a1c019fd537d3f2 finished1 after
the normal importer publication and clean fast-forward: tar diff compared
cross-checkout modification times, despite matching all three source hashes.
No diagnostic verifier started from that failed handover. Complete failure
log/exit/prepared controls remain; no source or timestamp was rewritten to hide it.
Corrected handover e70e99cf6a1c4facbda6ed3e98281e20 finished0 using exact archive
content comparisons, unchanged source/HEAD guards and the same committed code.
It also exposes the already installed actionlint/ShellCheck to the future
canonical checks. The original unstarted exact control remains archived.

Exact diagnostic invocationa2c66f6ee06d4d83ad01f8768beefb07 is terminal0:
25 controls, Python compilation, complete canonical prepush including actual
workflow lint, clean source guards and exact archive-content comparisons pass.
Actual/archive terminal logs and exits were compared. Exact log SHA256:
`e08bae8aa9e5f827f35b294e3d84d815e26fcda9b34c68b8f2786f226d6ce0af`.
Normal publisher8d1d00961fc94968b9c7b9cb3d9e768b and guarded continuation
ece167d2e59745afa4a1e2a9c8d3db8f finished0. Actual/archive terminal log/exit
comparisons and final clean source guards passed; fresh remote readback equals
8ed89edd5d452180f96557803f2849f7e03a390a. Publisher log SHA256:
`fdeeee1374a6e0e0f8e1a30944e0166a124582e21da9766da2debfc60c8382c6`.
Same-source docs38176230538 and CPU smoke38176230503 completed successfully;
CI38176230500, wheels38176230517 and CodeQL38176230578 are still running.
Actual wheel profiling and hosted reproduction remain
incomplete; all original failures and full-release obligations stay open.

The terminal owned venv/caches/interrupted toy conversion scratch were cleaned
after preserving source/logs and comparing an archive of the partial outputs.
That archive is not a runnable model; neither campaign nor the old cache set
was deleted. No heavy model/cloud run or public release activation occurred.
