# Select packed host QTEA explicitly in CLI generation and loopback serving

Status: **PROPOSED implementation candidate**, 2026-10-24. Continues ADR0164;
not public release acceptance, pretrained quality or official-source custody.

Add an opt-in `host-qtea` feature and `--qtea <load-json>` source to `tritium
generate` and `tritium-serve`. Keep this distinct from SALT `--typed` levels,
schema-v3 production bundles and legacy sources: QTEA contains affine/non-ternary
corrections and is not a pure additive-ternary model. Reuse one NN-owned
`QteaLoadConfig` and `LoadedModel::load_qtea`, not two independently interpreted
configuration contracts or a separate chat stack.

The strict at-most16KiB regular-file JSON has profile
`tritium.qtea-host-load.v1`, an explicit absolute model path, nonzero32-byte
`expected_source_model` assertion, positive source/manifest/directory,
tensor/asset/config/vector, encoded/validation, aggregate weight-payload and
per-call staging caps, and mandatory positive context/segment/host-cache limits.
Reject unknown/duplicate fields, unsupported profile and invalid capacities
before model loading. Open the actual regular model once with nonblocking Unix
open semantics, validate that same handle, and retain it through terminal source
verification. Path/declared-source agreement does not authenticate the original
checkpoint; the actual exact PackageId is observed, not guessed from a filename.

Reject unsupported build selection, any backend other than `cpu`, and incompatible
launch options before model/backend initialization. Neither command creates a GPU
backend or decodes packed matrices into a dense shadow. CLI generation reuses
exact-token/raw-text inputs, bounded generation, existing output grammar and an
explicit caller EOS policy. It is continuation generation, not implicit chat
templating. Serving is loopback-only, single-stream, non-production; reject raw
tokens, speculative/draft/paged-KV/batched selections and require an actual
source-bound chat template at startup. Reuse existing OpenAI HTTP/SSE, source
rendering/controls, admission, generator, diagnostics and cancellation. Do not
claim physical memory from logical caps, or native/device execution from the
scalar-host path. Readiness remains production_artifact=false with no production
startup receipt. Existing source selection and configuration precedence remain.

Verify strict/capped/nonregular configuration/source refusals, feature-off and
incompatible launch rejection, exact IDs through the real CLI, and real loopback
HTTP/SSE through both tied/untied source-bound tiny native-fit packages. Retain
command/source/artifact identities and compare to existing common-runner outputs.
These are software checks, not Qwen coherence, GPU speed, original-source
authentication or frozen Stage7/release qualification. Hybrid Qwen/MTP import,
real-model capture, security and independent/human activation gates remain open.
Rollback removes only the additive selector/config/feature; old selectors and
their bytes/semantics remain unchanged.
