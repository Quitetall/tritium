# ADR0106 — Explicit source-bound thinking controls

Status: PROPOSED implementation candidate, 2026-10-15. Extends ADR0104 under
ADR0033; no source-authenticity, quality, security, performance or release clearance.

The retained Qwen template supports `enable_thinking=false`, but the tokenizer
interface cannot supply it. A bounded two-turn diagnostic completed its greeting
and exhausted the follow-up's budget during thinking. Add typed **source chat
controls** at the existing tokenizer seam: explicit inputs to the model's own
template, not a promise about the model's reasoning or an architecture formatter.

Keep `render_chat_prompt(messages, max_output_bytes)` unchanged. Add object-safe
`render_chat_prompt_with_options(messages, ChatRenderOptions, max_output_bytes)`.
The default options omit `enable_thinking` entirely; existing adapters delegate
to their old method for that case and reject explicit controls they do not
support. `ChatRenderOptions` is a small, nonexhaustive value with an optional
boolean accessed through a builder/getter, not an unrestricted context map.

The HF adapter supplies `Some(true/false)` as the exact boolean template variable
inside the same fixed bounded guest. `None` stays undefined and preserves default
rendered bytes/token IDs. If no source template exists, explicit controls fail
instead of returning `None` and permitting a legacy formatter to ignore them.
A present template can ignore that variable: this interface supplies source
inputs, not an enforceable guarantee of no thinking or an admission of support
for arbitrary template-specific behavior. No template rewrite, hard-coded
marker insertion/removal, output filtering or sampler intervention is added.

The typed control cannot override messages, roles, generation-prompt policy,
special tokens, template selection, guest budgets or host capabilities. Tools,
documents, assistant continuation, generation masks and multimodal inputs remain
separate unfinished contracts. Default source prompts, old tokenizer adapters,
Wasm guest bytes and model/package identities remain unchanged.

## Verification and rollout

1. Exercise the public trait through old and HF adapters, including trait
   objects: default delegation, explicit true/false, absent-template refusal,
   exact Unicode/history rendering, output/serialized-input limits and no
   cross-request option leakage. Preserve existing guest containment tests.
2. On retained tokenizer assets only, compare exact rendered UTF-8 and encoded
   IDs for omitted/true/false controls and a follow-up against the existing
   pinned Transformers reference. Record source/config/template hashes and
   tool versions. No model weights or GPU are needed for this comparison.
3. Only then use a bounded no-thinking model diagnostic; retain the actual
   rendered prompt/options and EOS outcome. It is a different workload from
   the archived thinking-prefix control, not a speedup or quality qualification.
4. Wire explicit controls into serving only with its own request-contract
   admission; do not silently change current serving defaults. Rollback removes
   the candidate overload/options before stabilization, never edits artifacts,
   model assets, earlier observations or frozen qualification gates.
