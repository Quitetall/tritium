# Load QTEA text assets through the existing text-model interface

Status: **PROPOSED implementation candidate**, 2026-10-24. Continues ADR0163;
not original-source authentication, pretrained coherence or release acceptance.

Add `LoadedModel::load_qtea` behind `host-qtea,tokenizer`, returning the existing
common runner, real tokenizer, architecture and initial-load observation. Do not
add another chat runner, infer a tokenizer/template from the model family, reopen
asset paths, or pass QTEA through a fake backend upload. The explicit host entry
point takes the existing model/stream limits and recording context; it does not
accept GPU/native-upload policy or fabricate TensorUploaded events.

Reuse one retained `QteaModelReader` through metadata preparation, bounded reads
of both packaged `tokenizer.json` and `tokenizer_config.json`, actual existing
HfJsonTokenizer parsing, all tokenizer-ID versus embedding-vocabulary checks,
stream/cache admission, packed weight assembly and terminal source verification.
Tokenizer/config source-size ceilings apply before owned reads, separately from
parsed tokenizer/Wasm/metadata/weight/cache/RSS domains. Invalid/ambiguous declared
templates fail through the existing renderer; absence remains explicit absence,
not permission for this loader to invent a family-based template.

Extend the proposed non-exhaustive `LoadedSourceIdentity` with `Qtea` containing
the exact PackageId and explicitly `declared_source_model: [u8;32]`. Do not insert
a fabricated semantic ModelId or a SALT level. Existing V1 source/event bytes and
field meanings remain unchanged; older strict V1 decoders refuse the new tag.
Regenerate the owning schema projections and drift checks, not their output by
hand. This is an additive observation grammar extension, not relaxed receipt
admission or migration/reuse of earlier qualification evidence.

Check registered ModelLoaded context before source I/O; emit the event only after
successful tokenizer/complete graph/terminal-source construction. Recording or
verified replay is not independent loading, original checkpoint custody, full
memory, quality or release qualification. Backend label must state scalar host
QTEA execution rather than imply a SIMD/GPU/device-native path. Failed preparation
or assembly returns no loaded model and does not invent an event.

Verify source-bound rendering/token IDs, real packed prefill/decode/generation,
tied/untied models and observed identities; reject missing/malformed/ambiguous or
oversized assets, out-of-vocabulary IDs, source/weight failures and invalid recorder
contexts. Compare actual graph outputs against the existing decoded toy oracle,
and exercise registered replay plus strict nested-identity fields. These are
synthetic software checks, not a coherent pretrained Qwen model or full chat UI.
Hybrid/MTP import, source-bound official capture, public CLI/serving selection,
installed package/backend/browser, security and all frozen release gates remain.
Rollback removes the additive loader and observation tag; old formats stay intact.
