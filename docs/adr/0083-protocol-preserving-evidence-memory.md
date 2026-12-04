# ADR0083 — Remove evidence copies before changing the evidence protocol

Status: PROPOSED (2026-10-13 local). Extends ADR0082's memory follow-up; no
event/schema/version, JCS bytes, hash domain, registration or gate changes.

Typed folds deserialize directly from the immutable verified payload instead
of cloning its whole serde_json::Value tree. Sealing serializes the actual
recorded events, releases that tree, then performs the same canonical JSONL
verification and registration checks. This preserves v1 compatibility and
cold replay while removing avoidable simultaneous copies. Retain owned typed
observations and the verified log; borrowing is internal, not a lifetime/API
change. Do not remove wire parsing, chain/root or semantic checks to save memory.

Measure an explicitly synthetic count-array workload with separate process
receipts and identical event bytes/roots, comparing the old retained-tree/clone
flow with the candidate in the same binary. This is evidence-memory plumbing,
not model-quality/runtime/physical-byte or whole-Qwen peak-RSS qualification.
Actual Value-tree capacity, canonical strings, manifest/source metadata, parsed
receiving state and whole-import RSS/VRAM remain to be admitted before a large
recovered-model migration. A compact manifest-digest event remains a possible
next protocol change, not implemented or accepted by this decision.

## Developer checkpoint — 2026-10-13 local

Code74be030327846c56f508f607883897ddc32e6f42 is pushed with normal hooks.
389 scoped tests passed, none failed, five manual cases stayed ignored. The
labelled two-million-entry synthetic diagnostic observed VmHWM151156KiB for
the retained-tree reference and86204KiB for the candidate, with identical
canonical bytes/root in the same binary. This is not full-Qwen or independent
physical-memory qualification. [Checkpoint](../checkpoints/evidence-memory-20261013.md)
records terminal/source custody, scope and all ten remaining release tracks.
Status remains PROPOSED; no new event protocol or owner qualification implied.
