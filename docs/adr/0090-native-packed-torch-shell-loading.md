# Native packed Torch shell loading

Status: **PROPOSED** implementation candidate, 2026-10-14. Continues candidates
0088/0089 and accepted ADR 0044's shared reader/runtime direction. No owner
freeze, empirical acceptance or public activation is inferred.

Load a native engine package and its sealed fit log into an isolated Torch/HF
shell. Use the existing typed model validator and retained source adapter,
the shared planned/logged upload with lifetime payload/workspace budgets and
the existing semantic backend matmul/gather. Do not narrow F32 fitted scales
through the old FP16 Torch reference storage, silently discard a basis/law,
copy a Python fitter/reader or retain a dense selected-weight shadow.

Move the NN loader's typed retained-stream adapter into runtime and consume it
from both NN and abi3. A readonly level session authenticates package/log binding
once, retains one admitted immutable byte image for the initial adapter, and
streams assets/tensors through the shared reader. Metadata and encoded/owned
payload bounds remain explicit; whole-image/source heap and physical RSS remain
separate obligations. CPU handles use DLPack activations/results, checked native
capability and the exact law/basis. Upload observations are sealed independently
from fit evidence and are not whole-model/physical qualification.

Validate the bounded Torch state catalog, exact owner/alias inventory, shapes,
dtypes, registered slots, module kinds/options and actual manifest disposition
before graph mutation. Restore preserved tensors/assets into a privately cloned
shell, share one uploaded handle per fitted owner, verify the complete source
again, then optionally commit the staged root with explicit inplace. Fresh shell
values need not equal the original dense source; topology must match. Malformed,
extra, missing, conflicting or unsupported state fails rather than falling back.

Executable state catalogs use adapter version 2, adding exact selected consumer
kind/options/module aliases and normalized HF model configuration. Version 1
remains an inspectable preservation package but cannot silently supply missing
execution contracts. New conversion emits version 2 under a new observed source
identity; immutable version-1 packages are neither rewritten nor relabeled.

The initial explicit CPU inference path supports exact Linear/Embedding consumers
of admitted semantic matrices. Device conversion, autograd, compiler/export,
arbitrary architecture/options and training state are not inferred from eager
inference. Broader backend/distributed/serving/Qwen quality and reproduction
remain full-release work. Prove real tiny tied-Llama logits/generation parity
against logical fitted-weight execution, restart/package reopen, source-shell
immutability, alias preservation, budgets/fault rollback, no persistent dense
selected storage, scale/basis fidelity and sealed upload replay. Rejected
alternatives are whole-weight Torch decoding, lossy scale casting and a second
package format. Rollback removes this additive adapter without rewriting evidence.

Root dtype conversion must preserve the native scale law and restore original
preserved-state alias groups after Torch's independent per-module conversions.
Descendant-only conversion does not carry a whole-model topology guarantee.
Check logical output and native scratch sizes before activation normalization
or dtype-copy allocation. Keep the Rust DLPack receiver strict; normalize Torch
singleton-axis views explicitly rather than relaxing row-major validation.
