# ADR 0040 — August-2026 frontier intake: the field converges on the ladder

> **CORRECTED 2026-09-16 — see [`CORRECTION-2026-09-allocation.md`](../paper/CORRECTION-2026-09-allocation.md).**
> The 12.4% / 12% pair cited in D1 below is wrong on three counts: it was measured on the
> **256-token basis this project disqualified on 2026-08-08**, it is the **flat-H**
> arm rather than the curvature arm it is attributed to, and re-measured on
> WikiText-2 the honest penalty is **~3.5%**, not 12%. The verdict -- allocation
> loses to uniform -- survives all three. Read the correction before quoting any
> number on this page.

Status: **PROPOSED** (2026-08-20)

- **Deciders:** Brian Lam
- **Research window:** 2026-07-30 → 2026-08-20 (extends [ADR 0034](./0034-next-gen-ternary-research.md)'s
  cutoff and its Amendment 1 delta check of 2026-08-08), plus three missed-baseline items
  that predate the window and are labeled as such.
- **Relates:** updates the competitive picture behind [ADR 0034](./0034-next-gen-ternary-research.md)
  and the campaigns it feeds ([ADR 0028](./0028-salt-v2-additive-ternarization.md)/plan 0043,
  [ADR 0035](./0035-frontier-methods-integration.md)/plan 0054); adds one candidate lever and
  one competitive re-pricing to [ADR 0036](./0036-decode-endgame.md); adds one cost-model
  option to [ADR 0032](./0032-spec-decode-cost-model-and-next-levers.md); creates paper
  urgency for the ladder result (2026-08-03, internal).

> **Claim boundary.** Findings come from a 102-agent deep-research run
> (`wf_caa84b70-3c5`, 2026-08-20): 5 search angles → 20 sources fetched → 60 claims
> extracted → top 25 adversarially verified at 3 votes each → **23 confirmed, 2 refuted,
> 0 unverified**. Every quality/performance number in the window is vendor- or
> author-reported with zero independent reproductions unless stated. A classifier outage
> during verification forced three arXiv abstracts (2608.08910, 2607.13511, 2608.01078) to
> be verified via multiple consistent search-index extractions rather than byte-level page
> reads — a byte-level re-check is owed before any of their exact numbers is cited
> externally (Definition of done). Nothing here reopens a frozen gate.

## Context: three weeks, one theme

The window's dominant signal is **independent convergence on Tritium's internal
structure**. The fixed geometric 1/3 scale ladder — our unpublished 2026-08-03 fp-parity
result — appears as the central constraint of an external paper submitted six days later.
A second paper attacks fixed-plane-count schemes as a class, from inside the same additive-
ternary family. Meanwhile the artifact and hardware axes were nearly silent, the mainstream
CUDA competitor closed most of the efficiency gap, and vLLM moved *away* from the only
container format that carries ternary.

## Findings and adoption verdicts

### 1. Tied Trit-Planes (arXiv 2608.08910, 2026-08-09) — external convergence on the ladder, plus a fold we did not have

Ties PTQTP's two free per-group scales to a **fixed ratio of 3** — exactly our ladder
constraint — and observes that ratio-3-tied trit planes collapse via the balanced-ternary
identity into a **single uniform 9-level quantizer**, folding losslessly into ONE 4-bit
code plane at 4.0625 bpw that serves as the persistent end-to-end representation (disk =
cache = kernel input, one integer dot pass) for disk-streamed MoE serving. Verified 3-0
(math independently checked: `(3a+b)·s/3` is a bijection onto 9 uniform levels). Single
author, no reproduction.

**Adoptions:**
- **A1a (paper urgency, immediate):** the ladder result is being independently discovered.
  Our 2026-08-03 finding predates the paper but is unpublished. Publish-or-be-scooped;
  cite 2608.08910 as concurrent work targeting a different operating point (their T=2/MoE
  streaming vs our T=4 fp-parity ladder).
- **A1b (candidate ADR 0036 L7 row, measured not assumed):** the folded-code idea trades
  RATE for COMPUTE. Our own arithmetic: ratio-3-tied T planes ≡ base-3 digits of a
  3^T-level uniform code; T=2 folds to 4 bits (~4.06 vs ~3.4 bpw unfolded — **+0.6 bpw**),
  T=4 folds to 7 bits (~7.06 vs 6.633 — **+0.43 bpw**), in exchange for a single integer
  dot instead of a T-plane accumulate. Under the L2-defeated byte-sensitivity result
  (1.7× at M=1), extra streamed bytes are a real cost — the fold may LOSE at M=1 despite
  fewer passes. Verdict: joins the L7 A/B as one more row under the frozen harness; no
  adoption without ≥3% end-to-end.

### 2. ExTernD (arXiv 2607.13511, 2026-07-15 — missed-baseline, not a window delta)

Two-sided post-training ternary factorization `A ≈ B·diag(D)·C` with inner rank expanded
beyond full rank so later components correct earlier error — additive scaled-ternary in
SALT's family, but row-and-column-factored rather than plane-stacked. Claims a proof that
the residual → 0 as rank grows (ternary approaches bf16 arbitrarily) and asserts no
fixed-plane-count scheme can do this. Author-reported quality: Q4_K parity at 5.2–5.5
effective bpw; Qwen3.5-4B at ~5.7 bpw reaches 10.10 WikiText-2 ppl vs 9.78 bf16 (+3.2%) —
the same accuracy-per-byte band as our ladder, on a different eval basis. **Their own
results concede fixed-plane PTQTP beats ExTernD by 1.8–2.6pp at ~3.4 bpw.**

**Adoptions:** one-read triage (the factorization is a genuinely different residual
family); the asymptotic jab is parameter-counting and changes nothing at practical byte
budgets — but the paper must frame fixed-T as a *practical operating point*, never an
asymptotic claim. Optional matched-bpw best-vs-best A/B (5–7 bpw, WikiText-2) only if the
triage read suggests their per-component scales buy something the ladder's fixed ratio
does not — note our 2026-08-18 best-vs-best discipline applies in full.

### 3. ScaleQ-1.58 (arXiv 2608.01078, 2026-08-02) — verification upgraded, priority raised

Deeper verification than Amendment 1: the headline (+8.97% absolute over BitNet b1.58 2B4T
from a PTQ-only ternary Qwen3-4B, 4M calibration tokens) decomposes into per-task numbers
that average to exactly +8.97, and the BitNet GSM8K baseline matches Microsoft's own tech
report — **no strawman**. Still author-reported, zero reproductions. Honest softeners: 2×
the parameter count, and Qwen3-4B's ~36T-token pretraining inheritance blunts the
"1,000,000× fewer tokens" framing.

**Adoptions (unchanged from 0034-A1, priority raised):** Stage-8 reproduced-baseline
candidate if artifacts ship; **AYOT self-trace calibration ablation moves up** the Stage-7
queue — it is the one method delta in the window with a verified no-strawman comparison.

### 4. Artifacts: Neutrino recharacterized, Bonsai vindicated-with-nuance, PrismML silent

- **Neutrino-8B is NOT pure ternary** (3-0, direct model-card fetch): every linear is
  **five-valued** sub-2-bpw in a proprietary TRTC v4 container ("252 packed trit linears"),
  i.e. trit-composed — structurally adjacent to SALT — despite the "ternary" tag. Corrects
  our baseline's characterization of the Fermion line. Vendor spec-decode numbers on
  realistic workloads (~1.07–1.12× prose/chat; the vendor's own site implies lower) are far
  below our 1.86× long-ctx result — **no competitive pressure on the spec axis**; their
  quality card *concedes* Bonsai-8B leads on 3 of 5 headline benchmarks.
- **First independent Bonsai-27B benchmark** (github.com/Astezelex, 2026-07-17,
  missed-baseline): the 1.71 bpw ternary artifact BEATS same-size Qwen3.6 UD-IQ2_XXS on
  AIME26/LiveCodeBench with an MMLU tie — and the previously recorded "tool-calling
  collapse" was the **1-bit build, not the ternary one**. Refines (does not reverse) ADR
  0034's vendor-table refutation.
- **The eval-methodology finding to adopt:** aggressive quantization damages **convergence
  efficiency, not knowledge** — the baseline quant thinks 15–22% longer and hits token-
  budget ceilings 1.5–3.7× more often (Fisher p ≤ 0.043), so a single accuracy number at an
  unstated budget can manufacture a collapse or a win from the same weights.
  **Adoption: score@budget (accuracy + cap-rate at a stated budget) becomes mandatory in
  our Stage-8 reasoning-eval reports** — this operationalizes 0034's §E2 with a verified
  mechanism.
- **PrismML shipped nothing new** in the window (3-0, HF API sweep).

### 5. Serving: the moat re-priced

- **llama.cpp Q2_0-g64 CUDA** (merged exactly 2026-07-30): PR-reported llama-bench decode
  of Bonsai-27B at ~504–508 GiB/s effective on L40S (~58% of peak) — **the same efficiency
  class as our ~474 GiB/s / ~50% on the 4090**, on its first day, with no post-merge perf
  work observed. 2-1 split on the perf leg (contributor-run figures). Consequence: ADR
  0036's Tier-1 kernels (L3–L6) are no longer margin-padding; they are moat maintenance.
- **vLLM ternary support remains ZERO and is receding**: GGUF (the only ternary-carrying
  container) was moved OUT of core to `vllm-gguf-plugin` (PR merged 2026-06-12; removal
  RFC #39583 still open). **Strategic option recorded, not committed: a Tritium-backed
  vLLM plugin** is now the plausible ternary path on vLLM — the plugin seam exists,
  nobody occupies it, and our conformance/receipt machinery is the differentiator. Needs
  its own scoping ADR before any work.

### 6. Speculative decoding: two intake items

- **Bole (arXiv 2608.01651, 2026-08-03):** tree verification for **hybrid-attention**
  targets (linear-attention recurrence rewritten to a tree-structured closed form; 3.4–7.7×
  kernel speedup author-reported; SGLang integration). Directly relevant because **our 0043
  flagship (Qwen3.6-27B) is hybrid-Mamba** — read before building 27B tree-verify. Its
  motivation premise ("all prior tree-spec systems materialize per-node recurrent state")
  was **refuted 0-3** (STree, NeurIPS 2025) — cite the kernels, not the framing.
- **TriSpec (arXiv 2601.23180, 2026-01-30, missed-baseline; keyword collision — "ternary"
  = three MODELS, zero quantization content):** proxy-verifier between drafter and target;
  up to 50% fewer target invocations, composable with EAGLE-class drafting (Qwen team).
  **Intake to the ADR 0032 cost model as an option that attacks V** in `(V + k·d)/τ < P` —
  orthogonal to our L1 levers; evaluate only after L1a/L1b land.

### 7. Theory: a disclaimer we must honor

The O-P product-distortion frame has **no new version**, and the paper itself warns its
high-rate analysis "may lead to erroneous conclusions" below R = 2 bits/entry, with every
analyzed format ≥4 bits. **Paper-discipline adoption: never apply the O-P frame to
single-plane ternary operating points (1.25–1.75 bpw); SALT aggregates at T≥3
(5.25–6.63 bpw) are above the threshold and fine.** Open: any post-window activity on the
Part II companion (weight-only + activation statistics) was not checked.

## Refuted this cycle (keep out of the record)

| refuted claim | vote | note |
|---|---|---|
| Litespark-Inference 18–97× CPU ternary speedups | 1-2 | vendor numbers vs a dense-fp strawman; never benchmarked against bitnet.cpp / llama.cpp TQ / T-MAC; pre-window |
| Bole's "all prior tree-spec systems materialize per-node recurrent state" | 0-3 | prior art exists (STree); use Bole's kernels, not its motivation |

## Decision summary

| # | decision | destination |
|---|---|---|
| D1 | Publish the ladder result; cite 2608.08910 as concurrent work | paper (0042 orbit), **urgent** |
| D2 | Folded-code (3^T-level) representation → one more L7 row under the L2-defeated harness | ADR 0036 L7 |
| D3 | AYOT calibration-source ablation priority raised | plan 0043 Stage 7 grid (already amended) |
| D4 | score@budget + cap-rate mandatory in reasoning-eval reports | plan 0043 Stage 8 schema |
| D5 | ExTernD one-read triage; optional matched-bpw A/B; fixed-T framed as practical operating point | paper + 0043 |
| D6 | Baseline correction: Neutrino = five-valued sub-2-bit, not pure ternary | competitive record |
| D7 | Bole read-before-27B-tree-verify (hybrid-Mamba flagship) | ADR 0036 L1 / 0043 Stage 8 |
| D8 | TriSpec proxy-verify intake as a V-reduction option | ADR 0032 cost model |
| D9 | O-P frame: no application below 2 bpw | paper discipline |
| D10 | Tritium-backed vLLM plugin: strategic option, needs its own scoping ADR | future ADR |

## Consequences

- ADR 0036's competitive premise tightens: llama.cpp's first-day CUDA efficiency (~58% of
  peak) means the Tier-1 kernel levers defend the lead rather than extend it.
- The paper gains three externally-sourced framing constraints (D1, D5, D9) and one
  urgency deadline (D1).
- No frozen gate changes; D2–D4 enter existing preregistered structures as rows/schema.

## Definition of done

- [x] Byte-level re-fetch of the three abstracts (done 2026-08-20 after the outage
      cleared): 2608.08910 all four claims verbatim; 2608.01078 all headline numbers
      verbatim; 2607.13511 core claims verbatim, with the PTQTP-concession relocated
      to body-sourced (noted in §2).
- [~] D1: ladder-paper section **specified** in `docs/paper/REVISION-2026-08.md` §A1, with the
      concurrent-work citation and the operating-point distinction (their T=2/MoE streaming vs our
      T=4 fp-parity). Prose not yet written into a `secN-*.md`.

      Drafting it surfaced a larger problem the DoD did not anticipate: **the whitepaper froze
      2026-07-30, three days before the ladder existed**, and several of its claims have since been
      measured against. Its title is *Sensitivity-**Allocated** Layered Ternarization* and C1 claims
      per-group plane allocation by measured curvature — a lever this repo measured on 2026-08-03 as
      better weight SSE and worse perplexity (**47–82% better weighted SSE and ~3.5% worse
      perplexity** once re-measured on WikiText-2; the 12.4%/12% recorded on the day is corrected
      above). The revision memo inventories 3
      retractions, 4 qualifications and 4 additions; D1's section cannot land coherently before R1
      (retitle + rewrite C1) does. Sequencing is in that memo's §4.
- [ ] D2: folded-code row added to the L7 A/B spec before that A/B runs.
- [x] D4: score@budget fields present in the Stage-8 report schema
      (`tritium.qwen36-task-retention.v2`; validator and tests landed).
- [ ] D5/D7: triage reads recorded (one paragraph each, adopt/park verdicts).
- [ ] D10: scoping ADR for the vLLM plugin written or the option explicitly parked.
