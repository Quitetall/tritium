# ADR 0036 — Decode endgame: the measured path from 33% to bandwidth-limit ternary decode

Status: **PROPOSED** (2026-08-08)

- **Deciders:** Brian Lam
- **Relates:** executes the decode half of [ADR 0026](./0026-sota-campaign.md)'s SOTA position;
  builds on the numerics stack ([ADR 0018](./0018-canonical-tree-reduction-order.md),
  [ADR 0022](./0022-twin-kernel-contract.md), [ADR 0023](./0023-relaxed-reduction-tier.md)),
  the resident decoder ([ADR 0013](./0013-v031-device-resident-forward.md)), the KV ladder
  ([ADR 0020](./0020-kv-cache-precision-ladder.md)), paged KV ([ADR 0025](./0025-paged-kv-batch.md)),
  and the spec-decode line ([ADR 0014](./0014-spec-decode-bastion.md),
  [ADR 0021](./0021-drafter-architecture.md) + Amendment 1,
  [ADR 0032](./0032-spec-decode-cost-model-and-next-levers.md) + Amendment 1); honors the
  [ADR 0019](./0019-persistent-megakernel-decode.md) deferral; consumes quality artifacts from
  the [ADR 0028](./0028-salt-v2-additive-ternarization.md)/[plan 0043](../plans/0043-salt-v2-sota-campaign.md)
  campaign and the [ADR 0034](./0034-next-gen-ternary-research.md)/[ADR 0035](./0035-frontier-methods-integration.md)
  intake.
- **User decisions bound into this ADR (2026-08-08):**
  1. Capstone pair = a SALT T=4 (~6.63 bpw, ≤1.01× fp ppl) conversion of a Qwen3-class ~4B
     fp16 model raced against **its own fp16 GGUF** on the same RTX 4090. The 27B
     fits-vs-cannot-fit contrast is a secondary exhibit, not the gate.
  2. Scope = decode **plus** the prefill leftovers (prefill explicitly lower priority —
     parity is already held).
  3. The numerics RFC is **authorized** as a gated deliverable (first entry in `docs/rfcs/`);
     the fused-attention lever is blocked until that RFC is accepted.

> **Claim boundary.** This ADR is an inventory and a preregistration. It marks no gate
> complete. Every number below carries its source (a `docs/BENCHMARKS.md` ledger entry, a
> `result(...)` commit sha, an ADR section, or `docs/OPTIMIZATION-LOG.md`); numbers measured
> on a contended box say so. Refuted levers are recorded as refuted with their evidence and
> are out of scope unless the stated re-measurement condition fires. Composition estimates
> (§ Sequencing) are forecasts, not results.

## Context: where the time goes, and what "winning" means

Single-stream decode is weight-bandwidth-bound: every token streams the resident weight
bytes once, so `tok/s ≈ effective_bandwidth / weight_bytes`. On the RTX 4090
(BW ≈ 1000 GB/s, L2 72 MB, roofline knee κ = 73.7 ops/byte —
`docs/research-optimal-hardware-utilization.md`), BitNet-2B4T at 1.71 GiB has a
weight-stream ceiling of **~848 tok/s** (ADR 0019's roofline figure). The current ledger
line is **~277 tok/s ≈ 474 GiB/s effective ≈ 33% of that ceiling** (BENCHMARKS.md
2026-07-30, contended box disclosed; quiet-box re-baseline 273–276 at b701c53).

Position: Tritium already leads ternary CUDA decode — 474 GiB/s effective vs llama.cpp's
day-one Q2_0 path at ~352 GiB/s (BENCHMARKS.md 2026-07-30) — and pp512 prefill is at
mainstream parity (12,275 vs 12,281 tok/s). ADR 0026 records "SOTA in ternary decode on
consumer CUDA is already true." This campaign's exit is stronger and customer-legible:

**A quality-parity ternary artifact must strictly dominate the identical fp16 model in
decode tok/s on the same hardware.** At the T=4 ladder point (6.633 bpw, 1.007× fp ppl —
[ADR 0028] campaign, memory-backed 2026-08-03) the byte ratio vs fp16 is ~2.4×; the gate
claims ≥1.8× of it end-to-end.

The last full decode GPU-time profile after the attention rewrite (OPTIMIZATION-LOG.md:339,
early/mid-July, node-level CUDA-graph profiling, M=1 BitNet-2B4T): **attention ~33% /
rmsnorm ~32% / lm_head ~12% / ternary GEMMs ~20%**. Two of those four are now known to be
misleading as targets: rmsnorm's cost is *structural* (round 21: launch + barriers +
elementwise passes, NOT sum-order — the relaxed-order variant measured +1.75% and was
deleted under the 3% bar), and the GEMMs are byte-bound only when their weights actually
stream from DRAM (334dc9b: L2-defeated/L2-resident ratio **1.7× at M=1**, ~1.04× at M=32,
~0.99× at M=256 — i.e. ~40% of decode time is DRAM-attributable). The log's own closing
verdict (round 21): **"spec decode ≫ everything else."** The lever list below is ordered
accordingly.

## Lever inventory

Each lever: implementation status (audited 2026-08-08, file:line), measured prior, expected
magnitude, and its gate. Levers marked **[RFC]** are blocked on the numerics RFC (§ RFC).

### L1 — Spec-decode completion (dominant; the only lever that beats the roofline)

The per-token bandwidth ceiling binds *tokens to weight-stream passes*. Verifying k drafted
tokens costs one pass plus ~10% (334dc9b: M=8 ≈ 1.1× M=1 kernel time) — speculative decode
is therefore the only route past ~848 tok/s, and the largest one below it.

Shipped: tree-verify + fixed-shape graph buckets (`tritium-cuda/src/cuda/tree.rs`), a real
second-runner drafter (`tritium-serve/src/main.rs:347-378`) with prompt-lookup fallback,
chained device-side k-step draft (**1.144×** vs plain, 0032:118-131), L2 host-sync collapse
(ms/verify 21.6–25.3 → ~15.5; spec **1.224×** vs the L1' baseline, 2026-08-01). Profiled
spec loop: the two LM heads are **60.7%** of spec GPU time (44.5% verifier + 16.2% drafter,
both bandwidth-bound on embedding-table reads — 0032:40-42); remaining verify wall is
**host-side ~6–8 ms vs ~2 ms GPU**.

Not built:
- **L1a — batch-slot spec (0032's L3):** `--draft-model` still forces `--batch-slots 1`
  (`tritium-serve/src/main.rs:215-219`). Spec and multi-slot serving are mutually exclusive
  today.
- **L1b — host V-wall collapse, phase 2:** drive the 6–8 ms host residue toward the ~2 ms
  GPU floor (graph-side commit/promote, pinned staging, fewer syncs).
- **L1c — drafter τ ladder:** τ = 4.23 (stage 3). The training run is a **BLUT project,
  external to this repo** (ADR 0021:49, 0026 Track D2; `docs/drafter-blut-handoff.md`),
  now with the theory-grounded objective from ADR 0021 Amendment 1: per-position forward KL
  weighted by measured target margins, tree width m chosen from the margin distribution
  (ADR 0032 Amendment 1), certificates per arXiv 2606.30265. L4-by-data-alone stays
  deprioritized (τ≥6 needs ~50–150M teacher tokens).

**Gate L1:** end-to-end spec ≥ **2.0×** vs non-spec decode on the frozen ledger workload,
with (V, d, k, τ) and the margin distribution recorded, and the cost inequality
`(V + k·d)/τ < P` shown satisfied from the same run's numbers.

### L2 — LM-head format change (target/verifier head)

`lm_head_warp_f16` reads 656 MB/token and sits at **~100% of its f16-read speed-of-light**
— "only a format change moves it" (OPTIMIZATION-LOG still-open list). It is ~12% of plain
decode and, critically, 44.5% of the spec verify loop — so L2 compounds with L1.

Status: fp16-by-measured-choice (ADR 0013:176-186; the f16 head is already the one
sanctioned bit-exactness exception, ~1e-5 rel — `decode.cu:3004-3014`). The untied
ternary-head *loader* path exists. **Constraint:** the *drafter*-head ternarization is
REFUTED (τ 4.23 → 3.23, −24%, ADR 0032:59-83 — a quality effect, with the explicit
instruction not to build the resident ternary-head GEMV for the drafter). This lever
therefore scopes to the **target/verifier** head only, where the currency is argmax/top-k
fidelity and end-task quality, not drafter acceptance.

Candidates, in evidence order: int8 head (2× bytes saved, smallest quality risk), a
SALT-planes head at high T (uses the ladder machinery; ~2.4× bytes at parity-grade
fidelity). Embeddings-side reads at decode are one row/token — not a lever.

**Gate L2:** head kernel time ≥ **1.6×** faster than `lm_head_warp_f16` at equal shapes;
greedy decode token-identical on the acceptance prompts OR (if not token-identical)
ppl within 1.001× and spec acceptance τ unchanged within noise; adopted only if end-to-end
decode gains ≥3% (ADR 0023 bar).

### L3 — Attention completion

(a) **k-row read coalescing** in the split-attention phases 1/3 (~74 µs/call, still-open
list) — policy-compatible, do first. (b) **[RFC] online-softmax fused attention**: absent
(only split-K flash-decoding exists — `decode.cu:4253/4266/4280`; scores are materialized
then reduced, `decode.cu:2001-2012`). An online-softmax rewrite changes summation order and
is blocked until the numerics RFC lands; it then ships as a twin kernel under the ADR 0022
contract with the exact kernel retained.

**Gate L3:** attention decode GPU-time share reduced by ≥25% relative at fixed shapes;
(b) additionally bit-gated against its exact twin per the RFC's tier rules.

### L4 — cp.async double-buffered decode weight stream

Genuinely un-attempted: zero `cp.async` in `decode.cu`/`tq2_0_add.cu` (it exists only in
the prefill IMMA codegen, `codegen.rs:180-185`). The M=1 GEMV stream is plain
`__ldg`/`__dp4a`. With ~40% of decode DRAM-attributable (334dc9b), overlapping the weight
stream against the latency-bound remainder is the direct attack on the 33%→higher
utilization gap.

**Gate L4:** ≥10% decode GEMV kernel-time reduction under the L2-defeated harness
(334dc9b's methodology — L2-resident wins don't count), bit-identical outputs
(`--fmad=false` discipline unchanged; cp.async moves bytes, not arithmetic).

### L5 — Small-stage fusion (norm → quant → GEMM-prologue)

ADR 0019's explicitly-left-open cheap door (0019:54-60): fuse 2–3 adjacent stages to buy
the boundary savings incrementally, without the megakernel rewrite. This is the correct
attack on rmsnorm's *structural* cost (round 21: launch+barriers+passes). Existing fusions
to extend: rmsnorm+quant (`decode.cu:179/533`), rope+kv (`decode.cu:939` etc.).

**Gate L5:** each fusion adopted only at ≥3% end-to-end decode (ADR 0023 bar — the
precedent that killed rmsnorm_fast at +1.75% applies with full force here); bit-exact
maintained (fusion reorders no sums).

### L6 — KV wiring gaps

f16 KV is an accepted speed rung (+33–40% at ctx≈4K, ADR 0020-kv) but is **not wired
through the fast paths**: the tree/spec graph route is gated to f32 KV (`tree.rs:152`;
spec profiling ran f32 KV), and **paged + non-f32 KV is unbuilt**. i8 KV stays a memory
rung (measured 72.5 vs f16's 103.2 tok/s — not a speed lever). fp8 KV: enum-only, absent —
intake if a measurement motivates it, not before.

**Gate L6:** tree-verify and batch-spec run on f16 KV with conformance green; long-ctx
(≥4K) spec decode shows the f16-KV gain surviving composition with L1; decode default
decided and recorded in the ledger environment line.

### L7 — Byte-side re-measurement under L2-defeat (TQ1_0 / fixed-rate packing)

TQ1_0 (1.6875 bpw) resident decode kernels exist and are bit-gated
(`tq2_0_add.cu:722-856`, tests:4395-4433); the host `mpgemm_device` hole remains
(backend.rs:6462-6468). The old negative — base-243 fixed-rate 1.19–1.37× *slower*, TB1
2.58× slower (round 10b) — was measured **L2-resident**, where byte savings are provably
off the clock; 334dc9b's 1.7× byte-sensitivity result obligates a re-run at model scale
(L2-defeated) before "fewer bpw ≠ faster decode" is closed. If TQ1_0 wins there, ~18%
fewer GEMM stream bytes is a ceiling raise; if it loses, the refutation is finally properly
grounded and recorded.

Entropy coding stays **at rest only**: the ~9.0% global-entropy win (48fff68; Huffman
−7.6% at T=4 parity with one global table, a26298a; the whole coder axis spans 0.6–3.5%,
4f0cda2) maps to ≤3.7% of decode time via the DRAM-attributable fraction — in-kernel
entropy decode remains refuted; the win ships in the interchange format per
`docs/ternary-formats.md` (compute formats decoupled from interchange).

The same re-measurement obligation covers **sparsity-as-format**: bitmap+signs packing is
1.578 bpw at BitNet's measured 42.2% element zeros (sparsity census, round 15) versus
TQ1_0's 1.688 stored — ~6% fewer streamed bytes with **no skip logic at all**, scaling
toward 1.25 bpw if training-side sparsity rises. This is the bits play the zero-skip
refutation does not touch (the refuted lever skipped *compute*; this one shrinks the
*stream*), and both prior format negatives (base-243, TB1) were measured L2-resident —
inadmissible under this ADR's rules.

**Gate L7:** the model-scale L2-defeated A/B (TQ2_0 vs TQ1_0 resident decode, plus a
bitmap+signs row, plus — per ADR 0040 D2 — a **folded 3^T-level code** row: ratio-3-tied
planes collapse to base-3 digits of one uniform code, trading +0.4–0.6 bpw of stream for
a single integer dot instead of a T-plane accumulate; external precedent arXiv
2608.08910) is run once, its verdict recorded either way; adoption only on ≥3%
end-to-end.

### L9 — Plane-prefix self-drafting (ternary-native spec decode, no second model)

`CompactV1` is a **successively refinable byte prefix by design** (ADR 0028 Amendment
2026-07-15: planes ordered by the complete prefix-loss tuple; exact offsets, prefix
lengths, and bounded decode work are part of the format). A T=4 artifact therefore
*contains* its own T=1/T=2 truncations at known offsets — a low-fidelity draft model
sharing the same layout and the same KV cache. Draft with the plane-1/2 prefix
(~1.7–3.4 bpw streamed → a draft token costs ~¼–½ of a verify token), verify with the
full stack on the shipped tree-verify/graph machinery. No second model, no vocab
matching, no separate KV — and **no BLUT dependency**: this sidesteps L1c's external
blocker entirely.

Open empirical question: acceptance. A truncated prefix's ppl (T=2 ≈ 1.4–2.0× fp on the
WikiText-2 basis) is not its top-1 agreement rate, which is what drafting prices; nobody
has measured the agreement of a truncated prefix against its own full stack. The
ternary-teacher negative (KL 1.16e-6 between teachers) does not apply — that measured a
*trained* T=1, not a truncation of the T=4 solution. Interaction to control: L10 changes
scale storage; run L9's τ measurement on a format where the prefix property is preserved.

**Gate L9:** measure τ (and the margin distribution) for plane-1 and plane-2 prefixes
against the full-stack target with the existing chained-draft machinery; adopt iff the
cost inequality `(V + k·d)/τ < P` clears with d ≈ prefix-byte-ratio × P. Record the
verdict either way — a negative here is a real result about prefix-truncation quality.

### L10 — Ladder-implied scale collapse (audited 2026-08-08)

The format stores **one f16 scale per group per plane** (`salt_v2_package.rs:4` — "every
plane has one zero-point-free f16 scale per 64"; per-plane `scale_group_size`). But the
fp-parity result (2026-08-03) requires plane scales to be a **fixed geometric 1/3
ladder** — plane k's scale is `s/3^(k-1)` from the group's anchor. Planes ≥2 scale
payloads are therefore derivable, i.e. redundant: at T=4/g64 up to ~0.75 bpw of the
6.633 bpw artifact (~11%), larger than the measured entropy-coding win, saved in both
serialized *and streamed* bytes, plus removed scale loads in the inner loop.
Ladder-aware storage must keep the L9 prefix property (anchor scales live in plane 1,
which every prefix includes) and version the package schema.

**Gate L10:** bit-exact round-trip (expand ladder-stored → legacy-stored, identical
tensors); bpw delta recorded per artifact; decode A/B under the L2-defeated harness;
adopted at ≥3% end-to-end or kept as a rest-format win only if streamed savings measure
smaller.

### L8 — Prefill leftovers (lower priority; parity already held)

pp512 profile is balanced at attention 45% / IMMA GEMM 43% (2026-07-18 nsys). Remaining,
per BENCHMARKS.md:154-156: cp.async smem swizzle on the IMMA GEMM, and deeper Q-blocking
or **[RFC]** a flash-prefill rewrite. Prefill work is authorized but never scheduled ahead
of an unfinished L1–L6 item.

**Gate L8:** pp512 ≥15% over the 12,275 baseline under the sustained-clock protocol, or the
result is recorded as a bounded negative.

## The numerics RFC (authorized deliverable)

`docs/rfcs/` is template-only today. This ADR authorizes **RFC 0001: a relaxed decode
numerics tier** — scope: which decode kernels may deviate from host-bit-exactness, under
what error bound, with mandatory twin-kernel containment (ADR 0022) and the canonical tier
remaining the conformance reference (ADR 0018/0023 frame; the f16 LM head's existing
sanctioned exception is the precedent). L3b and the flash-prefill rewrite are **blocked
until the RFC is accepted**; everything else in this ADR is policy-compatible and does not
wait.

## Anti-scope: measured refutations (do not rebuild)

| refuted lever | evidence |
|---|---|
| Block-skip / zero-skip sparsity at real density | 334dc9b: ~13% LOSS at BitNet's 2.441% dead 256-blocks; crossover needs 20–40%; 6:8 zeros never form skippable blocks by construction |
| In-kernel entropy decode | 334dc9b + 4f0cda2: ≤3.7% of decode time at best; coder choice is a decode-shape question already answered "at rest" |
| rmsnorm relaxed-order (`rmsnorm_quant_i8_fast`) | round 21: +1.75% < 3% bar, deleted; cost is structural, not sum-order |
| Persistent megakernel | ADR 0019 DEFERRED: boundaries already ~free under graphs; ~74 µs/token ≈ 3% projected. **Plan 0020 Track A's 2–4× claim is superseded by this measurement** and must not be revived without meeting 0019's exit conditions (ncu-shown inter-node bubbles) |
| Ternary **drafter** LM head | ADR 0032: τ −24%; explicit do-not-build for the drafter (L2 above is the *target* head, different currency) |
| i8 KV as a speed rung | ADR 0020-kv: 72.5 vs 103.2 tok/s — memory rung only |
| CUDA graphs as a further lever | fully shipped (M=1, batch, tree, draft-chain); ADR 0013: "gave no speedup" by itself — the residue is host-side (L1b) |

**Adjacent, deliberately out of this campaign's scope:** LUT-family CPU kernels
(T-MAC/TL-style: index 4–5 trits into precomputed activation partial-sum tables) — the
ternary-native CPU trick that bitnet.cpp ships and our conventional-dot-product CPU
backend lacks. Irrelevant on the 4090 (dp4a already serves), directly relevant to the
`tritium-mcu`/edge tier; parked there, not here. Likewise W1.58A4-class activation
co-design (TWLA, ADR 0034 Amendment 1 triage) is the flip condition for the
difference-of-binaries 1-bit-tensor-core route — intake before dismissal, but prefill-side
and not scheduled.

## Measurement discipline (frozen before any scored run)

- The ledger command (`tritium report compare … --prompt-len 512 --decode-steps 256
  --warmup 16 --reps 3 --runs 5 --format json`) and fixed shapes; JSON is the artifact.
- Quiet box: box-state capture (co-resident list, clocks) in every environment line; ±10%
  contention band; **ABBA order-alternation** for every head-to-head; sustained-clock
  protocol for prefill.
- Kernel adoption bar: ≥3% end-to-end (ADR 0023 precedent) — kernel-level medians are the
  authoritative deltas, e2e confirms.
- Byte-sensitive microbenches run **L2-defeated** (334dc9b's rotating-replica harness) —
  L2-resident byte results are inadmissible for decode claims.
- Anti-claim clauses: no table reports a decode number without box-state + ABBA; no
  compile-only or emulated number is described as a hardware result; refuted levers are
  cited as refuted, not silently retried.

## Capstone gate (the campaign's exit)

**G-CAP:** a SALT T=4 artifact (~6.63 bpw) of a Qwen3-class ~4B fp16 model, with measured
ppl ≤1.01× its fp16 origin on the held-out corpus, decodes at ≥**1.8×** the fp16 original's
tok/s on the same RTX 4090 — fp16 side measured on its best mainstream engine (llama.cpp,
current master, `-ngl 99`), ternary side on Tritium, same box state, ABBA, JSON ledger both
sides. Secondary exhibit (recorded, not gated): the 27B flagship at ~6.63 bpw (~22 GB) runs
on the 4090 where fp16 (~54 GB) cannot load.

With spec-decode active the same artifact reports both plain and spec rows; G-CAP binds on
the **plain** row (byte-ratio dominance must not depend on the drafter), spec is upside.

## Sequencing and forecast (forecast, not result)

```
First:      L9 τ measurement (hours, shipped machinery, kills the BLUT dependency if τ≥3)
            L10 audit is DONE (2026-08-08, redundancy confirmed) → schema work when scheduled
Now:        L3a (coalescing)  →  L4 (cp.async)  →  L5 (fusions)  →  L6 (KV wiring)
RFC:        RFC 0001 draft/accept  →  L3b (fused attention)  [∥ with the above]
Spec:       L1b (host V-wall)  →  L1a (batch-slot spec)  [∥]; L1c gated on BLUT — unless L9 clears
One-shots:  L7 A/B incl. bitmap+signs row (one run, verdict either way);  L2 head format
Later:      L8 prefill items, never ahead of open L1–L6
Capstone:   G-CAP artifact production (plan-0043 machinery) once Tier-1 kernels land
```

Composition forecast: L3–L6 plausibly lift plain decode from ~277 toward **450–500 tok/s**
(~55–60% of roofline); L2 adds up to ~10% plain and much more inside spec; L1 multiplies by
~2× effective. G-CAP's 1.8× needs roughly ≥55% roofline efficiency held at 4B shapes —
reachable on the forecast, and the gate stays honest if it is not.

## Consequences

- Follow-up execution plans (0055+) carry per-lever Work/Gate blocks in plan-0043 style;
  this ADR freezes the levers, bars, and measurement protocol they inherit.
- The BLUT dependency (L1c) is external and stays on ADR 0021's books; nothing else here
  waits on it.
- ROADMAP gains an `| ADR 0036 |` row with the numeric gates inline.

## Definition of done

- [ ] RFC 0001 drafted and decided (accepted or rejected — both close the item).
- [ ] L3a, L4, L5, L6 each measured against their gate; adopted or recorded as bounded
      negatives.
- [ ] L7 A/B run once under L2-defeat; verdict recorded.
- [ ] L2 head-format A/B with the quality gate; adopted or refuted.
- [ ] L9 τ measured for plane-1/plane-2 prefixes; verdict recorded either way; if
      adopted, the spec ≥2.0× gate may be met via self-drafting instead of L1c.
- [ ] L10 ladder-aware schema shipped behind a version bump with the bit-exact
      round-trip gate, or recorded as rest-format-only with the streamed-savings
      measurement attached.
- [ ] L1a + L1b shipped; spec ≥2.0× gate measured with (V,d,k,τ) recorded.
- [ ] G-CAP: the 4B parity artifact vs fp16 head-to-head in the ledger, ≥1.8× or the
      honest miss recorded with the gap attributed.
- [ ] Anti-scope table re-cited in every follow-up plan that touches an adjacent lever.
