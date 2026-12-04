# Carry named residual-bearing QTEA models without a dense runtime shadow

Status: **PROPOSED implementation candidate**, 2026-10-24. Continues ADR0162;
not human acceptance, official-source custody, pretrained quality or release clearance.

Reuse the existing bounded, seek-backed `.trit` envelope, blob hashing, package
identity and spool writer. Add directory kind `QteaTensor` as `(3, null)`; never
label residual weights as an asset, dense tensor or additive SALT. Existing kind
encodings and all old package bytes remain unchanged. Older readers reject the
unknown kind; the ordinary typed SALT model reader must reject this separate
model profile. No reinterpretation of an existing `TensorStorage` is permitted.

The canonical primitive-key CBOR profile `tritium.qtea-model.v1` carries version1,
a declared source-model digest, the `config.json` blob ID, sorted additional-asset
bindings (excluding a second `config.json`), and a sorted map from
exact tensor-owner names to either `(QTEA blob, rows, columns)` or a preserved
floating-point vector `(blob, length, precision)`. Only F16/BF16/F32 vectors are
preserved in this profile; every matrix, including embeddings and untied heads,
is QTEA. Unknown/duplicate fields, invalid names/geometry, wrong kinds, missing or
unreferenced blobs, unsupported versions and receiver caps refuse. Config tying
defines the standard model's shared embedding/head owner: tied models contain no
separate head owner, and unknown/extra names cannot masquerade as aliases.

Metadata admission does not authenticate an original checkpoint or prove that
the named owner produced a tensor. Reading actual QTEA bytes additionally checks
wire geometry and embedded source-model agreement with the manifest and the
caller's expected source ID; these are content-bound assertions, not independent
custody. No invented semantic model ID, conversion receipt or lineage promotion.

Read through one retained `Read + Seek` handle. Outer source/manifest/directory,
tensor/asset count, config/asset, per-vector and per-QTEA caps remain explicit. Stage payloads
privately, verify actual blob digests, and recheck the entire source before a
successful model return. This is not an atomic snapshot against external writers.
Return the exact observed PackageId with loaded weights; the common runner
retains that byte identity. It is not a semantic model ID or an admitted receipt.
Use the existing standard-model plan for complete names, roles and exact geometry
before materializing weights. Do not add a second architecture inventory or infer
hybrid Qwen/MTP compatibility from a standard-transformer test.

Add packed scalar gather to the existing CPU QTEA module with caller staging and
unchanged-output refusal. `HostQteaLinear` exposes bounded convenience/caller-
staging gather; `TokenEmbedding` retains its Arc and uses that same storage for
tied unembedding. It is not `is_packed_salt`, an A8 path, or a backend tensor.
Keep all host model additions behind `host-qtea`, preserving default dependencies.

The loader bounds unique packed Vec capacities plus preserved-vector F32 capacities
under a declared logical weight-payload ceiling; deduplicate identical immutable
QTEA blobs across named uses without implying trainable aliases. Config/metadata,
Arc/allocator overhead, transient vector decode, staging, caches and total RSS are
separate. Model publication is transactional; caller output streams and individual
reader calls are not a qualified complete model. The common host runner may load
this standard profile with explicit stream/cache admission before weight
materialization, never a GPU/resident fallback.

Verify cold package/spool roundtrip, ordinary-reader refusal, wrong source/owner
coverage/geometry/kind, caps/mutation/I/O, packed gather and tied/untied full-model
prefill/decode/reset against decoded test-only oracles. Keep exact source/toolchain,
bytes and terminal failures. These checks do not qualify actual Qwen conversion,
tokenizer/chat integration, hybrid/MTP, GPU/browser, physical memory, quality,
performance, SALT baseline reproduction or public release. Those gates remain open.
Rollback removes this additive profile/kind and host loader; old formats stay intact.
