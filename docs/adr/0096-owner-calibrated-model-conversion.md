# Owner calibrated whole model conversion

Status: **PROPOSED** implementation candidate, 2026-10-14. Extends 0062 and
0093–0095 without changing old cache, fit, lifecycle or manifest meanings.

Owner-window fitting needs complete model ancestry before its artifacts can use
the existing loaders. Use a distinct typed lifecycle rather than widening the
meaning of old K-FAC records; share the conversion implementation so source
admission, publication and numerical behavior remain consistent across callers.

Add a separate `OwnerQuantPlan`, complete tensor actions and registered
`owner_model_started@1` / `owner_model_completed@1` lifecycle. Its ordered source,
asset and level inventories admit preservation, plain direct fits, legacy K-FAC
fits and scalar-window owner fits in one model. At least one owner fit is
required. Every calibrated cache must bind the same expected OriginalSourceId.
Logical captured-payload and per-input-package bounds are explicit.

Extend the existing borrowed model/action traversal and complete-stage validator,
not serialized v1 requests. Use the same source decoding, numerical fitters,
blob deduplication, model assembly, package encoder and no-clobber publication.
The engine independently derives original identity from actual consumed tensor
and asset bytes before successful model completion or publication. No second
raw-source pass or missing-cache/Identity fallback is allowed. Source locks and
independent proof of declared recipe execution remain separate requirements.

Inject an owner-cache source with actual in-memory and bounded .trit-file
adapters. Check exact requested owner inventory and each complete ordered cache
binding. Repeated window IDs repeat observations without requiring duplicate
owned numerical data. File adapters retain only the current tensor's distinct
decoded windows; they still retain whole packages during individual decode and
are not mmap/spooling/GPU/out-of-core or full-RSS qualification. Existing K-FAC
cache sources remain usable in mixed requests.

The new typed receipt shares complete source, dense preservation, fit-class,
output layout and ancestry validation with existing model lifecycles. It
requires every requested owner fit, rejects missing/extra/wrong fit classes and
checks the actual original source against preparation/cache expectations.
Package verification compares the real manifest/root and each actual stored
semantic output with its recorded fit. Generic Direct manifest ancestry is
assigned only by that verified completed stage; standalone fit records cannot
mint it. Old lifecycles continue rejecting owner-fit children.

The existing Python conversion receiver reopens this new lifecycle through the
same package verifier and native packed level loader. Producer-side CLI/Python/HF
requests are separate adapter work; reopening does not imply that these producers
already capture or fit owner models. Test observations declared by synthetic
fixtures are not qualified scalar-objective calibration.

Test mixed whole models through both cache adapters and raw F16/BF16/F32 sources,
actual shared NN execution, source/asset/cache/recipe/bounds/I/O failures,
sealed-log and output swaps, failed publication and destination no-clobber.
Preserve actual previous native package/log/numerical fixtures; generate new
schema projections and run exact gates. This integration does not substitute
for full HF producer migration, qualified probes, structured/lazy metrics,
immutable source/recipe custody, measured memory, GPU/out-of-core, full Qwen/MTP
quality/runtime/reproduction or the remaining independent public-release gates.

Rollback removes the additive producer interfaces and registrations. Previously
published old or owner logs/packages remain immutable; do not rewrite their
identities or downgrade unsupported owner requests to plain fitting.
