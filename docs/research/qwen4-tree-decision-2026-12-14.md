# Qwen4-35B-A3B on one RTX 4090: when to branch (2026-12-14)

**Decision: keep the native chain as the control.** Before building a tree,
record the runner-up at draft position 2 and time a four-row target verify.
If serial drafting dominates, test standalone DFlash2 first. Neither a tree
nor either external draft has been executed here; local speed and peak
memory for these alternatives are **unknown**.

## What could one more verification row buy?

Local evidence: `/mnt/4tb/artifacts/Tritium/keep/qwen4-radix-mtp-20261214-1907/`,
`README.md`, `target.jsonl` (SHA-256 prefix `0af36ba8ef00`), `draft3.json`
(`fa3d6284014a`), `depth-summary.json` (`c082779b4cb6`). This is the
[offline oracle][oracle] at `1f6eebc5` over the P2 + Q8 + T2 target, with the
**old** BF16 native draft (`849378c`), not the December 7 update. Counts
include stop decisions, not visible tokens. The 13 chats are a subset of
the 34 requests; the one counting request is separate.

| Draft shape | Max target rows incl. pending token | Chat rounds (256 decisions) | Count rounds (127 decisions) |
|---|---:|---:|---:|
| K=2, recorded | 3 | 115 | 45 |
| K=3, recorded | 4 | 107 | 45 |
| K=2 + perfect sibling at position 1 | 4 | 106 | 45 |
| K=2 + perfect sibling at position 2 | 4 | 97 | 43 |
| K=2 + perfect sibling at either position | 4 | 94 | 43 |

The last three rows are **optimistic lower bounds on rounds**, not observed
top-2 hits. Reproduction: join requests by ID as in `analyze.py`. For each
request use `x = tokens[prompt+1:]`, `n = len(x)`, `R[n] = 0`. Walk indices
`i` backwards; let `j` be the matching prefix length of `chains[i][:K]`
against `x[i:]`. Set `b = min(n,i+j+1)` and `R[i] = 1+R[b]`. If an actual
mismatch at draft position `j+1` allows the sibling and `b<n`, minimize
also against `1+R[b+1]`: an omniscient extra leaf can accept that correction
and supply one further target decision. Sum `R[0]` across requests. Without
siblings this reproduced the recorded rounds for K=1,2,3,4,8.

Even the perfect position-2 sibling must cost **less than 107/97 = 1.103×**
the mean K=3 round time to win on these chats. Position 1 permits only
`107/106 = 1.009×`. The saved chains contain no runner-up IDs or scores.
Recompute with actual ranked candidates from the chosen draft revision
before attributing a benefit to branching.

## Two distinct external checkpoints

These are upstream artifact identities, not verified local payloads. Both
reuse the target embedding and vocabulary head. Neither can be driven
solely by the native draft's final 8,192-wide pre-mixer residual.

* [RadixArk/Qwen4-35B-A3B-Dflash2 at 162f0a5][dfrev] **replaces** native
  MTP. The [config][dfcfg] uses target layers 19/23/27/31/35, mask 248077
  and five causal sliding layers. One anchor plus seven proposals. The
  [card][df] specifies 395,158,784 BF16 parameters and 5,120 KV bytes/token:
  790,317,568 bytes plus 10 MiB at 2,048 tokens. Its GB300, NVFP4,
  concurrency-64 acceptance results are not a 4090 throughput estimate.
* [Piggy12/Qwen4-35B-A3B-dmtp at dd7176f][dmrev] **retains** native MTP.
  [D-MTP][dm] conditions six parallel continuations on the pending token,
  native proposal and its projected representation. Its [config][dmcfg]
  uses post-next-HC mixes 0/10/20/30/39, mask 248280, a noncausal block,
  four sliding layers and one full layer. Add ~718 MB BF16 and 20 MiB KV
  (`5 × 2 K/V × 2 heads × 256 × 2 bytes × 2048`) **on top of** native
  weights and cache. [SGLang #55468][sg] reports different greedy GSM8K
  scores with and without speculation on B300; it does not establish parity.

Using [plan 0061][plan]'s sampled 16.92 GiB as a starting point gives
rough subtotals of 17.67 GiB (DFlash2) and 19.21 GiB (D-MTP, including
1,717,249,536 native weight bytes from `draft3.json`). Both merit a fit
check on 24 GiB, not a fit claim: add native KV where applicable, feature
buffers, graph pools, target rollback, workspace and other GPU users.

## Why not port BASTION directly?

[BASTION v4 §§3, F.4, G][bastion] ranks paths from parallel block scores
and prices verification on the device. Native MTP instead conditions each
next step on its own path. The paper's MoE target is full-attention
Qwen3-Coder-30B-A3B: increasing budget from 16 to 1,025 raised acceptance
length from 8.22 to 10.60 but **lowered** speedup from 2.07× to 1.37×.
Its cost model does not cover Qwen4's hybrid state.

For a local fork, verify siblings at the same position with ancestor-only
visibility and isolate [PLE, convolution, DeltaNet, KV and QSA state][oracle].
Commit only the target-selected path and rebuild draft carry from target
features. Compare equal-width paths, best native chain and off under
[0061][plan], charging draft, gather, verify, restore and synchronization.
Require exact greedy continuation and positive paired end-to-end gain on
the frozen mix before enabling anything.

[oracle]: https://github.com/Quitetall/tritium/blob/1f6eebc5c913d50b3d3f7cd648d25c2572570e1c/docs/research/qwen4-mtp-2026-12-14.md
[plan]: https://github.com/Quitetall/tritium/blob/f0947cb6b84435866e348816ccc96d2fc5660cf1/docs/plans/0061-qwen4-inference-optimization.md
[dfrev]: https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8
[dfcfg]: https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/config.json
[df]: https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
[dmrev]: https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp/tree/dd7176f19deec799bf259f077b2a98c19a77ccf7
[dm]: https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp
[dmcfg]: https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp/blob/dd7176f19deec799bf259f077b2a98c19a77ccf7/config.json
[sg]: https://github.com/sgl-project/sglang/pull/55468
[bastion]: https://arxiv.org/html/2605.29727v4
