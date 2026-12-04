# ADR 0043 — September-2026 frontier intake: levers and directions

Status: **ACCEPTED** (2026-09-23; proposed 2026-09-20)

- **Deciders:** Brian Lam
- **Research window:** 2026-08-20 → 2026-09-20 (extends [ADR 0040](./0040-august-frontier-intake.md)'s
  cutoff). Four items predate the window and are labeled as such.
- **Relates:** amends the competitive picture in [ADR 0040](./0040-august-frontier-intake.md)
  (closes D5, re-scopes D1/D3/D10, carries D7); re-words one premise of
  [ADR 0036](./0036-decode-endgame.md); feeds [ADR 0028](./0028-salt-v2-additive-ternarization.md) /
  plan 0043 Stage 7 and the paper revision memo (`docs/paper/REVISION-2026-08.md`).
- **Numbering note:** this is **ADR** 0043. *Plan* 0043 (the Qwen3.6 SALT campaign) is a different
  document in a different namespace. Where both appear below they are always written out.

> **Claim boundary.** Findings come from a 104-agent deep-research run (`wf_a4a7f31f-64f`,
> 2026-09-20): 5 search angles → 22 sources fetched → 105 claims extracted → 25 adversarially
> verified at 3 votes each → **17 confirmed, 8 refuted, 0 unverified**, 9 findings after merge.
> Every quantization number is author-reported from a non-peer-reviewed preprint, several under a
> month old, with zero independent reproductions unless stated. Two of the five angles returned **no
> surviving claims**; that is absence of retrieved evidence, not verified absence of prior art, and
> it is treated below as an open obligation rather than a clean bill. Nothing here reopens a frozen
> gate. Internal numbers quoted for comparison are this repo's own WikiText-2 measurements and carry
> the usual basis caveats (`TRITIUM_CORPUS`, W-ternary/A-fp unless stated).

## Context: one month, three shifts

1. **The scoop narrowed instead of widening.** The external ladder paper turns out to cover exactly
   the two-plane case. Everything that makes our result a result — general T, fp parity at T=4,
   prefix-decodable planes — is still unclaimed. The clock runs, but we now know what is left to
   claim and can say so precisely.
2. **The PTQ frontier moved toward our own September findings.** The strongest new sub-2-bpw method
   wins with two mechanisms we measured independently this month. That is corroboration and a
   baseline to beat at the same time.
3. **The runtime picture split in two.** Ternary shipped in llama.cpp mainline — on CPU. On GPU the
   ternary type has no mainline kernel at all, while the *binary-family* 2-bit type does. ADR 0040
   recorded only the second fact; the intake report conflated the two. Both are true and they bound
   the moat from different sides.

The rest of this ADR states each finding as a **lever** (something we can pull, with a gate and a
kill condition) or a **direction** (a standing orientation with no single experiment), then lists
the corrections to the record.

---

## Levers

Each lever: *what the field showed* → *what we pull* → *gate* → *kill condition* → *destination*.

### L-A. Claim the general ladder, scoped against the T=2 instance  *(paper; urgent)*

**Field.** Tied Trit-Planes (arXiv 2608.08910, Grella, 2026-08-09; two claims verified 3-0) ties
PTQTP's two per-plane scales to a fixed ratio of three. Scales `s` and `s/3` over `{-1,0,+1}` give
nine uniform levels: that is our 1/3 ladder at T=2, exactly. It folds the two planes losslessly into
one 4-bit code plane at 4.0625 bpw as a persistent format for disk-streamed MoE serving. It cites no
Tritium work and attributes the identity to balanced-ternary arithmetic. It contains no general
T-plane construction, no 3^T statement, no fp-parity result, and no prefix-decodable plane code. Its
own fidelity-parity headline carries an external qualification (unstable cells on a five-prompt
test).

**Pull.** Write the ladder section so that the contribution is exactly the unclaimed part:
(i) the ladder for general T as a 3^T-level uniform quantizer; (ii) fp parity PTQ-only at T=4
(1.007–1.013× fp at 6.633 bpw, WikiText-2); (iii) greedy/free scales waste roughly two thirds of the
9.54 dB/plane rate, so the ladder is not a convenience constraint but the rate-optimal spacing;
(iv) prefix-decodability — lower plane counts are a slice of the same artifact. Cite 2608.08910 as
concurrent work that reaches the T=2 instance from the serving side.

**Honesty constraints that travel with the claim.** The ladder *loses* to the free-scale fit 14.7×
at T=2 without rotation (rigid spacing needs the rotation), the int5 "domination" is retracted
(best-vs-best: ~4% fewer bytes for ~0.1–1.5% worse ppl), and the published numbers are
fp-activation numbers (the A8 runtime costs a further 2.76% at T=4/360M). A scoped claim that
survives review beats a broad one that gets retracted a third time.

**Gate.** Section lands in a `secN-*.md` with the concurrent-work citation and all three constraints
in the text, not in a footnote. **Blocked on R1** of the revision memo (retitle + rewrite C1 — the
whitepaper still claims curvature *allocation*, which this repo has since measured as a loss).

**Kill.** A citing paper generalizes ratio-3 tying to T≥3 with a parity claim before we post. The
run did not check citations of 2608.08910 — see D-5.

**Destination.** Paper (0042 orbit); supersedes the wording of ADR 0040 D1, keeps its urgency.

### L-B. Error-decayed GPTQ propagation  *(quantizer; cheap, high prior)*

**Field.** QTEA (arXiv 2609.00224, 2026-08-31, code public; three claims verified 3-0) observes that
GPTQ's error propagation is order-dependent: late columns have only a short suffix left to absorb
the accumulated error, so uniform propagation over-corrects them. It decays the propagated error.

**Why it maps.** We measured the same defect from the other side on 2026-09-17: plain sequential
GPTQ is *not* error absorption on the ternary grid, and the fix we identified needs the asymmetric
`W·C·Ĥ⁻¹` form. We also have the calibration sign-flip (GPTQ hurts shipped T=3 below ~8k calibration
tokens, +5.6% at 2k, −2.3% at 32k). A decay schedule is a plausible mechanism for *both*: it bounds
how much a rank-starved Gram can push into the tail.

**Pull.** Add a decay factor on the propagated error in the GPTQ arm, swept on the existing folded
harness. Two readouts: held-out ppl at 32k calibration tokens, and **whether the ~8k sign-flip
crossing moves left**.

**Gate.** Beats the current best folded arm (2.30× fp at 4.26 bpw T=2; 1.35× fp at 6.38 bpw T=3) by
more than the harness's run-to-run spread, on held-out text, at matched calibration tokens.

**Kill.** No movement in either readout at three decay values. Record and delete; PTQ here is
deterministic, so one clean sweep is decisive.

**Destination.** ADR 0028 / plan 0043 Stage 7 grid.

### L-C. Scale refit *inside* the GPTQ loop  *(quantizer; medium cost)*

**Field.** QTEA's second mechanism alternates per-column scale updates with ternary assignment
updates inside the GPTQ column loop, rather than fitting scales once up front.

**Why it maps.** Our best September arm is trit search **plus** a Δ refit (−0.64%); search alone
overfits. That is the same alternation, run as a post-pass. QTEA's evidence says the alternation
pays more when it sees the propagated error.

**Pull.** Move the Δ refit inside the propagation loop. The ladder constrains this: under a fixed
1/3 ladder only the *top* scale per group is free, so the refit is one scalar per group, which is
cheaper than QTEA's per-column version and cannot break the ladder.

**Gate.** Improves on post-pass refit at equal calibration tokens, and the ladder invariant
(`scale[p+1] == scale[p]/3` at the f16 epsilon) still holds in the round-trip gate.

**Implementation boundary.** The experiment is selectable with
`tritium convert --activation-aware --gptq-scale-refit in-loop`; the default remains `post-pass`
until the empirical gate is met. The conversion receipt records the selected refit mode so the two
arms cannot be confused. `in-loop` without `--activation-aware` is rejected.

**Kill.** Ties the post-pass within spread — then the post-pass stays, being simpler.

**Destination.** ADR 0028 / plan 0043 Stage 7 grid, after L-B (they share the loop; do not confound
them in one run).

### L-D. Calibration *composition*, separately from calibration *count*  *(quantizer; AYOT)*

**Field.** ScaleQ-1.58 = AYOT calibration + unchanged CAT-Q ternarization (arXiv 2608.01078, Intel
Labs China; two claims 3-0). Conventional calibration collapses math/coding ability in reasoning
models even under learned ternarization — a self-assessment by CAT-Q's own authors. Calibrating on
the fp model's *own generated reasoning traces and answers* fixes it. With 4M calibration tokens,
ternary Qwen3-1.7B reaches 90.52% of natively trained BitNet b1.58 2B4T (40.11 vs 44.30 average over
Math-500/GSM8K/HumanEval+/MBPP+, W1.58A16 on both sides).

**Why it maps.** Our finding is that Gram *tokens* are the limit, with no plateau at 32k. AYOT says
*which* tokens matters as a separate axis. These are two knobs, and we have only ever turned one.

**Pull.** A 2×2 on the folded harness: {WikiText-2 windows, self-generated traces} × {8k, 32k
tokens}. Report perplexity **and** a task-retention score, because the paper's effect is on task
ability and WikiText ppl can hide it completely.

**Gate.** Self-trace calibration improves task retention at matched token count without costing more
than the harness spread in ppl.

**Kill.** No task-retention difference at 32k tokens — then composition is a reasoning-model effect
that does not reach our base-model regime, and it is parked until plan 0043 Stage 8.

**Destination.** Plan 0043 Stage 7 (ADR 0040 D3 already raised its priority; this makes it a
specified experiment).

### L-E. QTEA as a reproduced baseline at ~1.7 bpw  *(evidence)*

**Field.** QTEA on Qwen3-14B: effective 1.7 bpw (1.6 bpw ternary + 1.25–5% FP8 salient columns with
1:4 semi-structured sparsity), 52.65% vs 45.11% average accuracy against PT²-LLM (+16.7% *relative*,
+7.54 points absolute), WikiText-2 11.78 vs 16.48, C4 26.14 vs 68.13, 256 WikiText-2 calibration
samples. Caveats verified alongside: the 1.7 bpw omits scale/metadata overhead, and some baseline
numbers are copied from the PT²-LLM paper rather than re-run.

**Pull.** Reproduce it from the public code on a model we already hold, and **re-price it in
resident bytes including scales**, the same way we price ourselves. Its residual is fp8 salient
columns, which is not multiply-free; ours is a second trit plane, which is. That is the honest
framing of the comparison: they buy quality with a small fp side-channel, we buy it with planes.

**Gate.** A row in the Stage-8 reproduced-baseline table with their number, our reproduction, and
the re-priced bpw.

**Kill.** Code does not reproduce within 10% of the reported ppl on a held model — then cite as
author-reported only and say so.

**Destination.** Plan 0043 Stage 8 baselines; ADR 0026 Track Q. PT²-LLM stays the named PTQ-ternary
baseline; QTEA joins it, it does not replace it.

### L-F. Ternary rows in the vLLM GGUF plugin  *(distribution; re-scopes ADR 0040 D10)*

**Field.** `vllm-project/vllm-gguf-plugin` is a shipped, org-owned, out-of-tree package (created
2026-04-12, v0.0.3–v0.0.5, last commit 2026-08-31, CUDA + ROCm, covers Qwen/Gemma/Phi/OLMoE
including MTP speculative decoding). In-tree GGUF is gone from vLLM HEAD. Its vendored kernels
(`csrc/gguf`: mmq, mmvq, moe, vecdotq, dequantize) cover Q2_K–Q8_1 and IQ1–IQ4. A grep of the whole
plugin and of vLLM core finds **zero** TQ1_0/TQ2_0/ternary matches. Both claims 3-0.

**Pull.** ADR 0040 D10 asked for a scoping ADR for "a Tritium-backed vLLM plugin". The cheaper
object now exists: contribute TQ2_0 (then TQ1_0) dequantize + MMVQ rows to *their* plugin, from
kernels we already have. That is a bounded PR against an org-owned repo, not a product.

**Gate.** Scoping note answers three questions: licence compatibility of upstreaming our kernels;
whether their kernel ABI accepts a bit-plane layout (TQ2_0 is not Q2_0's layout — see C-1); and
what model would exercise it (Maple 20B-A1B is the obvious public one).

**Kill.** Their kernel interface assumes the K-quant block shape in a way TQ types cannot satisfy
without forking `csrc/gguf`. Then park D10 explicitly.

**Destination.** Closes ADR 0040 D10's "write or park" by replacing the open-ended option with this
bounded one. Note the staleness finding: the plugin mostly predates 2026-08-20, so ADR 0040's "seam
open" wording was already out of date when written.

### L-G. Maple 20B-A1B as the public ternary interop target  *(artifact)*

**Field.** llama.cpp PR #27000 (merged 2026-09-14) adds DeepGrove's natively ternary MoE: 24 layers,
256 experts / 8 active, SWA-512 interleaved 3:1, on the existing TQ1_0/TQ2_0 kernels, **CPU-only**
(M4: ~216 tok/s prefill, ~88 tok/s generation). `deepgrove/maple-preview-GGUF` is live with ~19.5K
downloads. The PR's perplexity table shows TQ1_0 and TQ2_0 give identical ppl (79.76±0.81 @512,
61.14±0.65 @2048, f16 head), corroborated by the format author's design statement in PR #8151: they
are lossless packings of the same trits, so the choice between them is size versus speed
(1.6875 vs 2.0625 bpw), never quality. (The ppl-identity subclaim carried a 2-1 vote, rescued by the
format-origin guarantee.)

**Pull.** Load it. It is the first natively ternary MoE with a mainline loader and no GPU path
anywhere, which makes it the most legible possible demonstration of what ADR 0036 builds. It also
exercises the MoE + sliding-window paths that our dense SmolLM2/Qwen work does not.

**Gate.** Token-exact agreement with llama.cpp CPU on a fixed prompt set, then a GPU decode number on
the 4090 with the ADR 0036 harness.

**Kill.** Architecture support costs more than one focused pass (expert routing + interleaved SWA
are the unknowns). Then record the gap and keep the dense flagship as the capstone.

**Destination.** ADR 0038 (model coverage) owns the loader question; ADR 0036 consumes the number.

---

## Directions

Standing orientations. No single experiment closes them.

### D-1. Two moats, not one — and the ternary one has a fuse

Mainline llama.cpp has **no TQ2_0 CUDA path** as of 2026-09-20 (zero references under
`ggml/src/ggml-cuda`; claim 3-0). PR #28769 (TQ2_0 dequantize + MMVQ) closed unmerged on 2026-09-11,
and its own author labeled it "a correctness fix, not a fast path" — cuBLAS re-dequantizes the whole
tensor every forward. The full-kernel PR #11183 (~330 tok/s on a 3090/4090) has been open and
stalled since January 2025. A fork demonstrates 377 tok/s on a 4080 SUPER, with a scalar MMVQ
`vec_dot` that MoE cannot reach.

Separately, ADR 0040 recorded **Q2_0-g64** CUDA at ~58% of peak on its first day. Q2_0 is a
different type from TQ2_0. So the accurate statement is: *the binary-family 2-bit competitor is at
~58% of peak on GPU; the ternary competitor is at zero on GPU and shipped on CPU.* ADR 0036's Tier-1
kernel levers are moat maintenance against the first and moat *creation* against the second.

Orientation: treat the ternary-GPU gap as short-lived. #28769 is expected to reopen now that #27000
has merged, and the fork proves the speed is reachable. **Re-check mainline in four weeks**, and do
not let any external claim rest on "llama.cpp cannot do this" — only on measured tok/s.

### D-2. The competitive residual is a small fp side-channel; ours is a plane

QTEA spends its extra bits on fp8 salient columns. ExTernD spends them on expanded inner rank with
free real scales. Tied Trit-Planes and we spend them on trit planes under a fixed ladder. Only the
last family stays multiply-free end to end and prefix-decodable. Every comparison we publish should
name which family the other side is in, and price all of them in **resident bytes including scales
and metadata**, because that is where the families differ most and where author-reported bpw is
least comparable.

### D-3. Accuracy-per-byte claims are qualified by matched scale, always

The refutation that matters most this cycle is a framing one (see C-2): a 4B PTQ model beating a
~2.4B trained model is not "PTQ beats trained ternary". The same paper's near-matched row loses. We
have made the mirror-image error ourselves (shared hyperparameters, group-size confound, the
retracted domination). Standing rule, unchanged but now externally illustrated: **best-vs-best, at
matched scale and matched resident bytes, or the comparison does not go in the paper.**

### D-4. Fixed-T is a practical operating point, and ExTernD no longer threatens it

ExTernD (arXiv 2607.13511, predates the window; three claims 3-0) is triaged: **de-escalate, D5
closed.** The mechanism is real — `A ≈ B·diag(D)·C` with ternary `B`, `C` and a real scale vector at
expanded inner rank `k = μ·min(m,n)`, μ>1, with a correct greedy rank-1 deflation proof that the
Frobenius residual falls monotonically. But the knob is byte-expensive: Q4_K per-matrix parity costs
5.2–5.5 effective bpw (Q4_K is ~4.5), and Qwen3.5-4B at μ=3 gives 10.10 WikiText-2 ppl vs 9.78 bf16
(+3.2%) at ~5.7 effective bpw — slightly *worse* than plain Q4_K (10.015). Nothing below 4 bpw, no
plane or ladder mechanism. It buys int4-class quality at int5-class width with multiply-free
factors. Our own 2026-09-16 result points the same way (low-rank loses to a plane). No A/B owed.

### D-5. The two empty angles are obligations, not reassurance

- **Random-access entropy / joint-symbol coding of trits** (overlap with the TSLJ container and the
  8–10% repricing result): the sweep fetched six candidate sources and none produced a surviving
  claim. A frontier sweep is the wrong tool — prior art here is likely older and lives in the
  compression literature, not the LLM-quantization one. **Owed: a targeted literature search before
  TSLJ is described as novel anywhere.** Until then the paper says "we use", not "we introduce".
- **Ternary activations, multiply-free inference, ternary drafters:** nothing new surfaced. Our
  position is unchanged — ternary ×5 activations (7.92 bits) equal int8 in the runtime (+0.01%), so
  the value is the multiply-free representation, and ABC-Net is the prior art to cite.
- **Who cites 2608.08910:** not checked by this run. It is the kill condition for L-A, so it is
  checked at the start of the paper pass and again before posting.

### D-6. Bole stays owed

ADR 0040 D7 (Bole, arXiv 2608.01651, hybrid-attention tree verification) produced no surviving
claims this window. Whether it is dormant or simply missed is unknown. It remains a
read-before-27B-tree-verify item; it needs a dedicated one-paper read, not another sweep.

---

## Corrections to the record

| # | correction | effect |
|---|---|---|
| C-1 | The intake report said ADR 0036's "~58% of peak" picture "overstates mainline". It conflated **Q2_0** (ADR 0040's actual claim, CUDA merged 2026-07-30) with **TQ2_0** (no mainline CUDA). Both facts stand. | D-1 wording; no retraction of ADR 0040 §5 |
| C-2 | ScaleQ-1.58's +8.97% (ternary Qwen3-4B 53.27 vs BitNet 2B4T 44.30) is **arithmetically real** — ADR 0040's "no strawman" stands — but the generalization "PTQ ternary surpasses trained ternary" is refuted 0-3: 4B vs ~2.4B parameters; the near-matched Qwen3-1.7B row loses on all four tasks; the "1,000,000× fewer tokens" ignores ~36T tokens of inherited fp pretraining; and ternarization costs Qwen3-4B ~30 points against its own fp16 (83.04 → 53.27). | ADR 0040 §3 softeners were right; cite the number only with the scale qualifier |
| C-3 | ADR 0040's "vLLM seam open / RFC #39583 still open" was already stale: the org-owned plugin had shipped. | L-F replaces D10 |
| C-4 | An unverified lead: a Qwen3-8B reproduction attempt of ScaleQ-1.58 at arXiv 2609.09240, surfaced by a verifier but never itself verified. | read before L-D runs |

## Refuted this cycle (keep out of the record)

| claim | vote | why it must not be carried |
|---|---|---|
| PTQTP matches 1.58-bit QAT in ~1 hour vs 10–14 GPU-days | 0-3 | would have pressured every distillation budget we defend; not supported |
| TQ2_0 GPU decode is live in mainline llama.cpp (incl. Metal via #26980) | 0-3 | the opposite of D-1 |
| Mainline TQ2_0 CUDA is "broken, silently wrong" (Q2_0 layout in MMVQ) | 0-3 | it is *absent*, not broken; do not repeat the stronger story |
| vLLM is deprecating GGUF at 0.1% usage, pushing ternary further out | 0-3 | the seam moved out-of-tree and shipped |
| vLLM GGUF plugin "has not landed" / "RFC stalled, zero activity" | 0-3, 0-3 | contradicted by the org repo and its in-window commits |
| "PTQ ternary beats trained ternary at 4B scale" | 0-3 | see C-2 |
| Tequila: >4% over SOTA on ARC at 10B tokens, <1% from fp, 3.0× CPU | 1-2 | Tequila's *mechanism* (deadzone trapping → dynamic bias; QAT-side only, predates window) is confirmed and already ported to `tritium.torch.quantizers`; its headline numbers are not quotable |

## Decision summary

| # | decision | kind | destination |
|---|---|---|---|
| L-A | Claim the general ladder (general T, T=4 parity, rate argument, prefix-decodability); cite 2608.08910 as the concurrent T=2 instance; carry the three honesty constraints in-text | paper, **urgent** | 0042 orbit; blocked on revision-memo R1 |
| L-B | Error-decayed GPTQ propagation; read ppl and the ~8k sign-flip crossing | experiment | plan 0043 Stage 7 |
| L-C | Ladder-preserving scale refit inside the GPTQ loop (one scalar per group) | experiment | plan 0043 Stage 7, after L-B |
| L-D | Calibration composition × count 2×2, scored on task retention as well as ppl | experiment | plan 0043 Stage 7 |
| L-E | Reproduce QTEA; re-price in resident bytes incl. scales | baseline | plan 0043 Stage 8 / ADR 0026 Track Q |
| L-F | Scope a TQ2_0/TQ1_0 contribution to `vllm-gguf-plugin`; supersedes ADR 0040 D10 | distribution | scoping note, write-or-park |
| L-G | Load Maple 20B-A1B; token-exact vs llama.cpp CPU, then 4090 decode | artifact | ADR 0038 / ADR 0036 |
| D-1 | Two moats (Q2_0 at ~58% vs TQ2_0 at zero on GPU); re-check mainline in four weeks | standing | ADR 0036 premise |
| D-2 | Name the residual family; price everything in resident bytes | standing | paper discipline |
| D-3 | Matched scale + matched bytes, best-vs-best, or it stays out | standing | paper discipline |
| D-4 | ExTernD de-escalated; **ADR 0040 D5 closed**, no A/B owed | closure | record |
| D-5 | Targeted prior-art search for TSLJ; citation check on 2608.08910 | owed | paper pass |
| D-6 | Bole still owed a dedicated read; **ADR 0040 D7 carried** | owed | ADR 0036 L1 |

**Order of pull.** L-A is gated on R1 and is the only item with an external clock, so R1 goes first.
L-B is the cheapest experiment with the highest prior and shares a harness with L-C and L-D, so the
quantizer levers run B → C → D. L-E and L-G are independent and can run whenever the 4090 is free.
L-F is a note, not a build.

## Consequences

- ADR 0040's open items resolve to: D1 re-scoped (L-A), D3 specified (L-D), D5 closed (D-4),
  D7 carried (D-6), D10 replaced (L-F).
- ADR 0036's competitive premise is re-worded by D-1. No lever in ADR 0036 changes; the urgency of
  its kernel tier does, in both directions — the ternary-GPU field is emptier than recorded, and
  likelier to fill soon.
- Plan 0043 Stage 7 gains three specified arms (L-B, L-C, L-D) that must not share a run.
- No frozen gate changes.

## Definition of done

- [ ] L-A: ladder section in a `secN-*.md` with the concurrent-work citation and the three honesty
      constraints in the body text; citation check on 2608.08910 recorded with its date.
- [ ] L-B: decay sweep recorded (adopt or delete), including where the sign-flip crossing landed.
- [ ] L-C: in-loop refit vs post-pass recorded; ladder invariant verified in the round-trip gate.
- [ ] L-D: 2×2 recorded with task-retention scores; arXiv 2609.09240 read first (C-4).
- [ ] L-E: QTEA row in the reproduced-baseline table with re-priced bpw, or marked
      author-reported-only with the reason.
- [ ] L-F: scoping note written, or D10 explicitly parked.
- [ ] L-G: Maple token-exact result, or the architecture gap recorded.
- [ ] D-1: mainline `ggml-cuda` re-checked for TQ2_0 on or after 2026-10-18.
- [ ] D-5: TSLJ prior-art search recorded before any novelty wording ships.
- [ ] D-6: Bole read recorded (adopt/park), closing ADR 0040 D7.

## Verification ledger

Run `wf_a4a7f31f-64f`, 104 agents, 645 tool calls. Primary sources for the surviving findings:

- arXiv 2608.08910 (Tied Trit-Planes) · arXiv 2509.16989v3 (PTQTP, predates window)
- arXiv 2609.00224 (QTEA) + `github.com/Intelligent-Microsystems-Lab/QTEA`
- arXiv 2608.01078 (ScaleQ-1.58 / AYOT) · arXiv 2606.26650 (CAT-Q lineage)
- arXiv 2607.13511 (ExTernD, predates window) · arXiv 2509.23809 (Tequila, predates window)
- `ggml-org/llama.cpp` PRs #27000, #28769, #11183, #8151
- `vllm-project/vllm-gguf-plugin` · `vllm-project/vllm` issue #39583

Fetched but yielding no surviving claim (angles 4 and 5): arXiv 2606.15789, 2505.02380, 2606.24531,
2504.11651v3, 2604.03336, 2509.13765, 2606.13054, 2608.30252. One source (arXiv 2603.27914) was
rated unreliable and excluded. These are the starting list for the D-5 search, not evidence of
absence.

## Acceptance 2026-09-23

Accepted by the owner. Progress recorded at acceptance, so the checklist above reads against it:

- **L-B (error-decayed GPTQ): passed both readouts and shipped.** Folded, fold pinned at 32 windows,
  held-out perplexity vs plain fit: at 16k Gram tokens the best arm is T=2 52.706 (2.32× fp) and T=3
  30.659 (1.35× fp); at 2k tokens decay turns undecayed GPTQ's +4.6% (T=2) / +2.1% (T=3) loss into
  −7.4% / −2.6%. The best λ falls as tokens fall, so the shipped rule is a schedule
  (`salt_fit::auto_decay`, `tritium convert --gptq-decay auto`), gated through `ModelRunner` at the
  CLI default of 4,096 tokens: −0.54% vs plain GPTQ (T=3, g256, A8). Merged to main in `8ecece9a`.
- **L-A(iv) prefix-decodability: measured.** A ladder prefix is a real 3^(T−1)-level quantizer; a
  slice of one T=4 fit costs +9% one plane down and +28% three planes down (rotated or not) against
  a direct fit. The paper claim is "prefix-decodable at a measured cost", never unqualified. The same
  slice of SALT V2's free-scale joint fit costs +60% / +141%, which is part of why ADR 0044 moves
  levels to direct fits.
- L-C, L-D, L-E, L-F, L-G and D-1, D-5, D-6 remain open as written.
