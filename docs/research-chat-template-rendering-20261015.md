# Source-bound chat-template rendering for Tritium

Research snapshot: 2026-10-15. Recommendation, not an accepted contract or a
compatibility/security qualification. Product inspected read-only at
`c445128d659a55f07e6f46a692acfa583b792fe4`.

## Decision to make

Use the model's bound template bytes, not an architecture-name approximation.
MiniJinja is a good Rust implementation candidate, but its normal fuel/output
controls are not an aggregate heap bound. For arbitrary source-provided
templates, put parsing and rendering behind a real memory/work isolation
boundary. Do not advertise an in-process general-purpose sandbox until that
boundary is implemented and tested. A digest-approved template profile can be
an explicitly limited interim path; it is not universal HF compatibility.

## Current mismatch and exact source identity

The recovered tokenizer configuration is:

`/mnt/2tb/tritium-release-evidence/qwen36-provisional/qwen36-ptq-b3-r2-r3-565abdee/tokenizer_config.json`

Live SHA-256 checks distinguish the container from the template:

| Object | SHA-256 |
| --- | --- |
| Entire tokenizer configuration | `5186f0defcd7f232382c7f0aebcd2252d073bb921ab240e407b7ae8745d2b29b` |
| Exact decoded `chat_template` string, without added newline | `e84f32a23fdda27689f868aa4a1a5621f41133e51a48d7f3efcbea2839574259` |

Local source lines 147–154 append an assistant header and, with
`enable_thinking` absent, `<think>\n`. Explicit false instead emits
`<think>\n\n</think>\n\n`. Current `ChatTemplate::QwenIm` in
`crates/tritium-serve/src/router.rs:90` appends only the header. The source
template also validates roles/order, preserves selected assistant reasoning,
groups tool responses, and has vision branches. Adding a hard-coded thinking
suffix alone would not reproduce its full semantics. This is a local artifact
observation, not proof of official-source authenticity or model quality.

The template needs macros, namespace mutation, reverse slicing, adjacent loop
items, `startswith`, `endswith`, `split`, `rstrip`, `lstrip`, `items`, `trim`,
`string`, `safe`, `tojson`, and defined/undefined/type tests. String content is
data, not recursively evaluated template source.

## Version and implementation APIs

The latest release visible in the official repository is **MiniJinja 3.0.0**,
released October 9, at commit
`c1e7e23791d03965800ff1a9b1dbe0a5f2eda465`. Its crate and contrib MSRV are 1.70;
Tritium's current workspace declares 1.96. This is MSRV compatibility by declared
metadata, not a tested dependency resolution. Pin the exact renderer and feature
set in the lockfile. Version 3 changes APIs and value/serde behavior; do not copy
2.x examples blindly. [Release](https://github.com/mitsuhiko/minijinja/releases/tag/3.0.0),
[crate manifest](https://github.com/mitsuhiko/minijinja/blob/c1e7e23791d03965800ff1a9b1dbe0a5f2eda465/minijinja/Cargo.toml),
[contrib manifest](https://github.com/mitsuhiko/minijinja/blob/c1e7e23791d03965800ff1a9b1dbe0a5f2eda465/minijinja-contrib/Cargo.toml).

Useful 3.0 APIs are `Environment::empty()`, `set_fuel(Some(n))` (feature `fuel`),
`set_recursion_limit(n)`, `set_syntax(SyntaxConfig::builder()...)`, and
`set_unknown_method_callback`. The latter can install contrib's `pycompat`
callback, covering the Qwen string methods above. With an empty environment,
register required tests/filters/globals explicitly. Never register file/network
loaders or arbitrary host objects/functions. The normal recursion ceiling is
500 without `stacker`; use a lower product policy, not a promise that 500 is safe
on every stack. [Environment source](https://github.com/mitsuhiko/minijinja/blob/c1e7e23791d03965800ff1a9b1dbe0a5f2eda465/minijinja/src/environment.rs),
[Python-method compatibility](https://github.com/mitsuhiko/minijinja/blob/c1e7e23791d03965800ff1a9b1dbe0a5f2eda465/minijinja-contrib/src/pycompat.rs).

`Template::render_captured_to(context, writer)` accepts an `io::Write` in 3.0;
`render()` builds a String. Supply a checked writer which refuses a write
before exceeding the output cap and discards partial output on error. Neither
API alone limits intermediate values.
[Template source](https://github.com/mitsuhiko/minijinja/blob/c1e7e23791d03965800ff1a9b1dbe0a5f2eda465/minijinja/src/template.rs).

## HF compatibility contract

Use **Transformers 5.5.3**, commit
`c6c8503869367af938666810e01a71866ca4fe93`, as the immediate existing-reference
version, not a claim about today's newest Transformers. Its environment uses
`trim_blocks=true`, `lstrip_blocks=true`, loop controls, `raise_exception`, and
an assistant-generation extension. It replaces Jinja's HTML-safe `tojson` with
Python `json.dumps`, defaulting to `ensure_ascii=false`, `sort_keys=false`, and
normal spaced separators, with optional indent/separators. Faithfulness requires
an overriding Rust filter and insertion-order-preserving objects; MiniJinja's
built-in filter is not enough. Missing optional variables must preserve Jinja
undefined behavior; globally strict undefined would break this Qwen template.
Do not add `strftime_now` as a hidden nondeterministic dependency: inject a bound
time or explicitly reject templates needing it until supported.
[Pinned HF compiler](https://github.com/huggingface/transformers/blob/c6c8503869367af938666810e01a71866ca4fe93/src/transformers/utils/chat_template_utils.py#L418-L493).

MiniJinja's built-in `tojson` passes HTML-safe mode and supports a different
keyword set. That changes `<`, `>`, `&`, and apostrophes; test these and Unicode,
key ordering, spacing, and explicit filter options against the pinned Python
oracle. Do not silently sanitize or rewrite the stored Jinja to make it compile.
[Filter](https://github.com/mitsuhiko/minijinja/blob/c1e7e23791d03965800ff1a9b1dbe0a5f2eda465/minijinja/src/filters.rs#L1275-L1310),
[JSON escaping](https://github.com/mitsuhiko/minijinja/blob/c1e7e23791d03965800ff1a9b1dbe0a5f2eda465/minijinja/src/json.rs).

HF named-template selection is meaningful: explicit name first; without one,
`tool_use` when tools are provided, else `default`, else error. Do not pick the
first map entry. Bind selected name, exact bytes/hash, tokenizer identity and
render options to the loaded artifact. HF stores single templates as
`chat_template.jinja`, and named templates as a default plus
`chat_templates/*.jinja`; embedded JSON/list forms are legacy loading formats.
If supporting only an embedded field initially, say so and reject ambiguity.
[Pinned selection/storage implementation](https://github.com/huggingface/transformers/blob/c6c8503869367af938666810e01a71866ca4fe93/src/transformers/tokenization_utils_base.py#L3188-L3295),
[current first-party format guidance](https://huggingface.co/docs/transformers/main/chat_templating_writing).

Rendered chat text already contains control tokens. Tokenization must not add
BOS/EOS a second time; verify exact token IDs as well as exact UTF-8 output.
Distinguish generation prompt from continuation of an unfinished assistant
message. The latter and `{% generation %}` assistant masks need explicit
implementation/testing; a renderer that rejects them is not full training-chat
compatibility. [HF chat guide](https://huggingface.co/docs/transformers/main/chat_templating).

## Heap/work safety: the important gap

MiniJinja fuel charges VM instructions, mostly one per operation, with some
structural instructions free. It does not charge every copied byte or each
iteration inside a native filter. Parsing occurs before render fuel applies.
Therefore source-size and syntax-depth limits also matter.
[Fuel implementation](https://github.com/mitsuhiko/minijinja/blob/c1e7e23791d03965800ff1a9b1dbe0a5f2eda465/minijinja/src/vm/fuel.rs).

The pinned implementation permits string repetition up to **100,000,000 bytes**
and sequence repetition up to **100,000,000 elements** per operation. Its range
implementation caps **100,000 elements** (the nearby comment says 10,000; follow
code). These are not per-request aggregate limits. Repeated values can be
retained or expanded further. Do not execute large adversarial examples in the
serving process. [Repeat operations](https://github.com/mitsuhiko/minijinja/blob/c1e7e23791d03965800ff1a9b1dbe0a5f2eda465/minijinja/src/value/ops.rs#L7-L9),
[range](https://github.com/mitsuhiko/minijinja/blob/c1e7e23791d03965800ff1a9b1dbe0a5f2eda465/minijinja/src/functions.rs#L416-L465).

Macro/set captures allocate independent Strings before final emission.
`join` accumulates a String, `list` collects values, and JSON rendering builds an
intermediate serialized result. A tiny output limit can still encounter a huge
allocation in an expression or an unprinted `{% set ... %}`. Disabling range or
adding a bounded final writer does not close those paths.
[Capture buffers](https://github.com/mitsuhiko/minijinja/blob/c1e7e23791d03965800ff1a9b1dbe0a5f2eda465/minijinja/src/output.rs#L20-L90),
[join/list implementations](https://github.com/mitsuhiko/minijinja/blob/c1e7e23791d03965800ff1a9b1dbe0a5f2eda465/minijinja/src/filters.rs#L488-L562).

## Recommended delivery sequence

1. Separate immutable `ChatTemplateSource`/selection from a pure render request
   and result. Remove architecture heuristics from the production model path;
   preserve explicit legacy/raw-ID modes as compatibility modes, not fallback
   success after a source-template error.
2. Keep all inputs bounded before parse/serde conversion: source bytes, message
   count, UTF-8 bytes, JSON nodes/depth, tools/documents, template count. Apply
   checked arithmetic and bounds before every host-side allocation.
3. General renderer: a bounded isolated worker, or a prebuilt Wasm renderer with
   constrained linear memory, instruction budget and wall deadline. Compile
   templates inside that boundary. Native child workers need enforced memory
   and CPU limits, bounded framed IPC/stdout/stderr, concurrency admission,
   timeout/kill/reap, no inherited secrets, and no ambient file/network access.
   A thread timeout cannot kill a synchronous renderer safely.
4. A Wasm option must bound memory count and size (the limit is per memory),
   tables, stack, instances, output and host calls; Wasmtime's heap limit does
   not bound host runtime/compiler memory. Prefer a fixed precompiled renderer
   rather than compiling attacker-provided Wasm. This is a design candidate,
   not an already qualified Tritium dependency.
   [Wasmtime memory limits](https://docs.wasmtime.dev/api/wasmtime/struct.StoreLimitsBuilder.html),
   [fuel/epoch caveats](https://docs.wasmtime.dev/api/wasmtime/struct.Config.html#method.consume_fuel).
5. Differential fixtures: Qwen default/false/true thinking, system whitespace,
   Unicode, reasoning history, invalid role/order, grouped tool responses,
   named-template selection and JSON tool arguments; exact bytes and IDs.
   Additional fixtures must cover repeat/capture/join/list/JSON amplification,
   parse nesting, fuel exhaustion and cancellation, proving the parent remains
   alive and partial output is never dispatched to the model.
6. Only after template parity, rerun the same bounded Qwen probe. Template
   parity fixes one frontend defect; incoherent output may still require
   tokenizer, numerical, quantization, or source-custody diagnosis.

No renderer dependency was installed, no product source was edited, and no model
weights or GPU inference were loaded for this research. Full HF syntax coverage,
safe limits, throughput, child/Wasm packaging and portable isolation remain
unverified. Created only this note; no scratch, clone or build cache was created.
