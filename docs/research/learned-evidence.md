# Does accumulated evidence remember its parameter?

2026-12-31 UTC · Papers III and V · [Prior study](evidence-timescale.md)

**Restoring a residual to its original coordinate helped on both bases
when a slot returned.** A permutation control also improved over discarding
the residual. The best-supported claim is that the assignment carries
useful information in addition to whatever a shuffled distribution retains.
This study cannot show that the residual alone encodes a task.

## III · A comparison within 222 bytes

Use paired.svg. For the preselected comparison use both 33.5M frozen
bases (74 and 113), two new stream orders (186 and 187), 948 updates,
512 targets per batch and two slots. Both optimizers preserve state
on consecutive selection of an unchanged correction. Rank-24 EAT-O
uses layer RMS and four-bit inactive evidence. BF16 LoRA uses rank 6
and active AdamW moments. Rate 128 and .003 come from the previous
rank-24 versus rank-4 search. We carried them forward without retuning
rank 6 or selecting on the new streams.

| Base · order | EAT-O | LoRA 6 | EAT-O minus LoRA |
|---|---:|---:|---:|
| 74 · 186 | 4.5030 | 4.3957 | +.1073 |
| 74 · 187 | 4.1784 | 4.5440 | −.3656 |
| 113 · 186 | 4.5320 | 4.2125 | +.3194 |
| 113 · 187 | 4.1742 | 4.3414 | −.1671 |
| Mean | 4.3469 | 4.3734 | −.0265 |

Lower bits per byte (BPB) is better. Equal weights for eight domains
and four cells. The sign follows order. There are only two independent
orders, and the rank-4 LoRA control beat both primary methods on mean
centroid BPB. Do not claim general superiority. The controller uses the
[previous protocol](fair-reuse.md) and makes its own loss-dependent
decisions. Same batches and policy need not imply the same slots or cost.

### All twelve arms

| Method | Centroid | Predicted | Direct | Last visit | Deterioration | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| EAT-O | 4.4400 | 4.4263 | 4.4263 | 4.2857 | .1543 | 2,341,376 |
| Layer RMS | 4.4484 | 4.3678 | 4.3678 | 4.2252 | .2232 | 2,341,376 |
| Packed 4 alone | 4.3643 | 4.3452 | 4.3158 | 4.0986 | .2657 | 3,115,522 |
| RMS + 2 bits | 4.4273 | 4.3467 | 4.3467 | 4.2076 | .2197 | 2,728,450 |
| RMS + 3 bits | 4.3493 | 4.2686 | 4.2686 | 4.1076 | .2418 | 2,921,986 |
| RMS + 4 bits | 4.3469 | 4.2662 | 4.2662 | 4.1166 | .2303 | 3,115,522 |
| RMS + 4 shuffled | 4.4019 | 4.3212 | 4.3212 | 4.1698 | .2321 | 3,115,522 |
| Threshold, truncate | 4.7002 | 4.6266 | 4.6002 | 4.5018 | .1983 | 2,341,390 |
| Threshold, stochastic | 4.4189 | 4.4092 | 4.4092 | 4.2577 | .1611 | 2,346,446 |
| BF16 rank 4 | 4.3075 | 4.2457 | 4.1406 | 3.9018 | .4057 | 2,083,552 |
| BF16 rank 6 | 4.3734 | 4.2180 | 4.1678 | 3.9183 | .4551 | 3,115,744 |
| BF16 rank 4 persistent moments | 4.3332 | 4.3235 | 4.1310 | 3.9437 | .3895 | 3,115,968 |

The primary endpoint is the nearest-centroid read. Last visit scores each
domain immediately after its last stage, using that read. Deterioration
is final minus last. EAT-O learned less on the last visit and lost less
afterward than rank 6. Persistent AdamW keeps both moment buffers and
step counters per occupied slot until replacement. It reduced deterioration
relative to ordinary rank 4 but worsened centroid loss. The near-equal
budgets include a 2,048-byte predictor in all arms, directory allowance,
factors, active evidence or optimizer state and any archived state.
The stochastic variant also charges its extra RNG. These logical budgets
exclude temporary products, training graphs, logs and the frozen model.
Transitions are logical changes, not device traffic. See outcomes.csv
for counts, per-cell timings and probe costs.

### Rescaling and compression

Apply the previous layer gains and threshold schedule unchanged. Compare
truncation with stochastic rounding of residual × new threshold / old
threshold. Draw from a separate generator and round the signed quotient
up from its floor with probability equal to the fractional remainder.
The estimate is unbiased before projecting into the valid residual range.
Projection can introduce bias. Stochastic rescaling beat truncation in
all four cells, improving mean centroid BPB by .2813. Its advantage over
ordinary EAT-O was only .0211 and varied with order. This supports loss
from repeated truncation as one contributor.

The inactive buffer uses a sign and nearest magnitude, ties toward zero.
Use {0,15}, {0,3,15,63} and {0,1,3,7,15,31,63,127} for 2, 3 and 4 bits.
Keep active carry8. Replaced slots cannot recover prior state. Three bits
save 193,536 bytes versus four and scored .0024 BPB worse overall.
Only order 187 exercised the archive in these RMS arms. Two bits
lost .0804 BPB overall. The codebooks differ, so this is a comparison
of particular encodings.

## V · Evidence identity and loss-predictive retrieval

Use identity.svg. On order 186 neither base restored the RMS archive.
Discard, 2/3/4 bits and shuffled 4 bits therefore tie there. Order 187
restored four times per base. The shuffle condition uses a fixed seeded
within-layer permutation of decoded residuals before projection. It
preserves the decoded multiset at that step. Projection and later training
can change it. The gap between shuffled and intact was .1198 BPB on
base 74 and .1002 on 113. These effects compare complete trajectories.

**Controlled returns.** After observing uneven return counts, run a
separate diagnostic with supplied slot identity, seed 188, Bash and
Linux alternating for four 32-batch visits. Use the same RMS rate,
no retrieval predictor. First-visit scores and all 64 initial traces
matched within each base. Score each slot after its second visit.

| Base | Discard | 2 bits | 3 bits | 4 bits | 4 shuffled |
|---|---:|---:|---:|---:|---:|
| 74 | 5.3492 | 5.2613 | 5.0789 | 5.1135 | 5.3057 |
| 113 | 5.1232 | 5.0425 | 4.8962 | 4.9425 | 5.0713 |

Both returns had identical absolute decoded residual sums before
projection in the intact and shuffled arms. Intact improved by .1921
and .1288 respectively. Three bits had the best mean on each base
in this diagnostic. Only one forced order was used. Further controls
should separate sign, magnitude, factor side and projection identity.

**Predicting saved loss.** Use retrieval.svg. Each occupied slot has
256 FP32 coefficients initialized to zero. At existing training probes
take normalized byte counts h over the first 64 positions of eight rows.
Target y is frozen loss minus slot loss in nats, before training the
batch. Update w ← w + .25 (y − wᵀh) h / (hᵀh). Clear the row on slot
replacement. At evaluation select the largest estimated advantage
including zero for the frozen base. This reader takes no extra model
forward pass for selection. It does rely on the controller's training
probes. Direct selection instead measures actual context loss for
occupied slots and frozen base. Score all methods on the following
64 windows. Neither readout steers training.

| Arm | Learned agrees with direct | Centroid agrees | Always slot 1 agrees |
|---|---:|---:|---:|
| RMS + 4 bits | 32/32 | 30/32 | 30/32 |
| Packed 4 alone | 31/32 | 30/32 | 22/32 |
| BF16 rank 4 | 27/32 | 24/32 | 27/32 |
| BF16 rank 6 | 29/32 | 21/32 | 26/32 |
| BF16 persistent | 21/32 | 20/32 | 26/32 |

The slot-1 diagnostic was added after inspecting choices. The apparently
perfect primary agreement is dominated by one slot and repeated orders.
Direct context loss is a reference selector, not ground truth for future
tokens. With prediction, rank 6 leads primary EAT-O by .0482 BPB.
With direct reads that grows to .0984. A stronger test needs balanced
slot occupancy and independent query windows per domain.

## Reproduction and ledger

2026-12-31 UTC. Base 33ece6a1. Training d33dea43, initial verification
9c80d00b, forced returns 29e81d89, combined verification 58d41ab6.
Local A is /mnt/data/artifacts/Tritium/keep/learned-evidence-1231.
Use plan.md and stress.md to distinguish the initial and follow-up
studies. NAME.sh, NAME.cmd, NAME.log and NAME.exit record exact wrappers,
inputs, source hashes and outcomes. CPU PyTorch, i9-14900K. BLUT ran
18 successful batch jobs. Three additional launches exited 143 when
stopped to free build capacity for a LAMU chat fix. The two order-187
BF16 jobs retained their completed rank-4 results. The moments/eat
and order-186 two/rms/three launchers covered the remaining cells.
No duplicated scores or omitted conditions. No GPU performance claim.

New streams use Bash completions, Zsh functions, Linux and Qt headers,
Perl modules, Neovim help, desktop entries and LaTeX styles. Deduplicate
whole files by SHA-256 and split by digest before joining. Verify eight
manifests. Select 72 distinct nonoverlapping 65-byte windows per domain
with no exact match in any adaptation stream. First eight are context.
This excludes exact overlap, not substrings or pretraining exposure.
Use W for the pinned WikiText Arrow folder, L for mature.pt, ALT for
base113.pt, NEW for a fresh sibling of evidence-timescale-1230. Prepare
runs and switch directories first. Run each job under workstation slots.

```sh
python scripts/learned_data.py "$NEW/data"
for base in 74 113
do
    model="$L"
    if test "$base" = 113
    then
        model="$ALT"
    fi
    for seed in 186 187
    do
        python scripts/learned_memory.py "$W" "$model" "$NEW" "$base" "$seed" both bf6 eat bf4 moments packed rms shuffle two three truncate stochastic
    done
    python scripts/learned_switch.py "$W" "$model" "$NEW" "$base" rms both shuffle two three
done
python scripts/learned_results.py "$NEW" "$NEW/verified"
```

Verified inventory comprises 48 routed and 10 controlled cells. The
1,771-row all-runs.csv includes heterogeneous prior endpoints, never
one pooled sample. See outcomes.csv, domains.csv, agreement.csv,
means.csv and returns.csv. Local writing-kit.zip includes figures,
receipts, raw scored records and the figure generator. Reproduction
requires the prior ledger and original manifests. No production behavior
was changed by these research arms.
