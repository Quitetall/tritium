# ADR0104 — Source-bound chat rendering in a bounded guest

Status: PROPOSED implementation candidate, 2026-10-15. Under ADR0033;
no model-quality, security, performance or public-activation clearance.

The recovered Qwen tokenizer declares a template that emits a thinking prefix,
but serving currently substitutes an architecture-name approximation. Render
the exact template bound to the loaded tokenizer instead. Add an optional,
object-safe tokenizer rendering method; only absence of a source template may
use the existing explicit legacy selector. Declared invalid, ambiguous or
unsupported templates fail closed, never fall back after an error.

## Containment and compatibility

Compile a pinned Rust MiniJinja renderer to a fixed, reproducibly generated
`wasm32-unknown-unknown` payload packaged with the tokenizer crate. Execute it
through pinned Wasmi with no imports, one bounded linear memory, bounded tables,
stack and instruction fuel, bounded input/output and concurrency admission.
Parse and compile model-provided template text inside the guest, not in the
serving heap. Every render receives a fresh store. A trap discards all partial
output. No environment, filesystem, network, clock, Python, external executable
lookup or dynamically supplied Wasm is part of the interface.

Fuel alone does not bound native MiniJinja macro captures, repetition, joins or
JSON intermediates. A subprocess would also isolate these allocations, but
portable process limits and locating/packaging a trusted helper introduce more
deployment machinery. A fixed guest gives the same isolation mechanism to the
native and browser-facing ecosystem. Guest memory limits are not a hard bound
on the entire host process, Wasmi compilation, tokenizer memory or physical
RSS. Fuel is a deterministic work limit, not a guaranteed wall-clock deadline.

Initially select an embedded string template, or the named `default` template
from embedded map/list forms. Reject duplicate names, ambiguous selection and
unsupported shapes. Do not infer a different template from architecture names
or load an unbound sibling file. Preserve exact UTF-8 and special-token strings,
HF whitespace behavior, permissive undefined semantics and Python string
methods. Override HTML-safe `tojson` with HF-compatible Unicode, insertion order
and default spacing; explicitly reject unsupported options rather than silently
altering their meaning. Token encoding must not inject BOS/EOS again.

This first interface covers text-role messages and generation prompts. Tools,
documents, multimodal content, assistant continuation, generation masks and
explicit thinking controls require separately represented inputs and parity
tests; their absence is not general HF compatibility or a release-gate waiver.
The guest itself must remain usable for those future inputs without replacing
the containment design.

## Delivery and proof

1. Ship the fixed guest source, locked build, regeneration/drift check and
   tokenizer rendering seam. Verify real source-template bytes and token IDs
   against the pinned Transformers reference without loading model weights.
2. Route serving through that seam; preserve explicit legacy behavior only for
   tokenizers with no source template. Check errors before model dispatch.
3. Test allocation amplification, parsing/recursion, output overflow, fuel
   exhaustion, isolation between requests, and denied host access. Record host
   memory/work observations separately; do not label unit checks a security gate.
4. Verify package/wheel contents, supported platforms, clean regeneration and
   hosted gates. Then rerun bounded real-model chat and its numerical diagnosis.

Rollback removes the new optional method/adapter before public stabilization
and restores explicit legacy serving only with a visible compatibility warning;
it never rewrites tokenizer assets, campaign outputs, receipts or release gates.
Source identity and official-source authenticity remain separate obligations.

Research: [renderer compatibility and allocation analysis](../research-chat-template-rendering-20261015.md).
